"""Unified Blind Geometric Atlas v3 — Overcomplete, Adaptive-Rank (1D..6D), H_2 & Imposter-Hardened.

The single master runner combining all validated upgrades across both Vision and Language:
    1. **Overcomplete Dynamic SVD Rank-Pruning BSF (`G = 256 / 512 / 1024`, `max_rank = 4 or 6`):**
       Starts every block at `max_rank` dimensions and automatically prunes each block's
       rank to `{1D, 2D, ..., max_rank}` via SVD variance thresholding—so simple 1D linear
       features shrink to 1D, 2D rings/arcs/sheets shrink cleanly to 2D-3D, and dedicated
       4D-6D slots stay open for true higher-dimensional manifolds (`T^2`, `S^2`, `SO(3)`).
    2. **Unified Higher-Dim + Imposter-Hardened Scanner (`src/unified_scanner.py`):**
       Runs Ripser up to `H_2` (`maxdim = 2`, 2D hollow cavities + double loops) AND applies
       generalized `k`-ray linear-cone filtering (`k = 2..r`) to strip out 2-ray L-shapes
       and multi-ray sparse linear starbursts across all ranks.
    3. **Multicore & Crash-Safe:**
       Automatically uses multicore `ProcessPoolExecutor` on Linux/Colab Pro and writes
       per-layer JSON + checkpoints incrementally so long Colab runs resume seamlessly.

Examples:
    # Verify 8/8 synthetic calibration (including T^2, S^2, L-shape & 4-ray imposters):
    python run_unified_atlas.py --calibrate

    # Vision (Overcomplete 6D Adaptive-Rank on COCO val2017):
    python run_unified_atlas.py --modality vision --model dinov2 --dataset folder:/content/data/val2017 \\
        --layers 3 7 11 --n-images 5000 --n-groups 512 --max-rank 6 --l0 6 --tag v3_coco_g512_r6

    # Language (Overcomplete 6D Adaptive-Rank on FineWeb-Edu):
    python run_unified_atlas.py --modality language --model gpt2 --text-file outputs/cache/multidomain_stage3.txt \\
        --layers 3 7 11 --n-sequences 3200 --n-groups 512 --max-rank 6 --l0 6 --tag v3_fineweb_g512_r6
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer

from run_atlas import MODEL_SPECS, extract_multilayer_vision
from run_llm_atlas import LLM_SPECS, build_token_sequences, extract_multilayer_llm
from src.adaptive_bsf import encode_dynamic_adaptive, train_dynamic_adaptive_bsf
from src.natural_data import load_image_dataset
from src.unified_scanner import (
    TRUE_NONLINEAR_CLASSES,
    UNIFIED_CLASS_ORDER,
    scan_all_unified_blocks,
    scan_unified_block,
)


def run_unified_calibration() -> Dict[str, Any]:
    """8-shape synthetic calibration covering T^2, S^2, Curved 2D, S^1, L-shape, 4-ray starburst, 5D LRH, 4D Null."""
    print("\n=== UNIFIED SCANNER SYNTHETIC CALIBRATION (8 GROUND-TRUTH SHAPES) ===", flush=True)
    rng = np.random.default_rng(42)
    N = 1200

    a, b = rng.uniform(0, 2 * np.pi, N), rng.uniform(0, 2 * np.pi, N)
    t2 = np.column_stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)]) + rng.normal(0, 0.04, (N, 4))

    u = rng.normal(0, 1, (N, 3))
    s2 = u / np.linalg.norm(u, axis=1, keepdims=True) + rng.normal(0, 0.03, (N, 3))

    x, y = rng.uniform(-1, 1, N), rng.uniform(-1, 1, N)
    surf4d = np.column_stack([x, y, 1.4 * (x ** 2 - y ** 2), 1.4 * (2 * x * y)]) + rng.normal(0, 0.03, (N, 4))

    th = rng.uniform(0, 2 * np.pi, N)
    s1 = np.column_stack([np.cos(th), np.sin(th)]) + rng.normal(0, 0.04, (N, 2))

    # Fake 2-ray L-shape imposter
    c1, c2 = rng.exponential(1.0, N // 2) + 0.1, rng.exponential(1.0, N // 2) + 0.1
    l_shape = np.vstack([
        np.column_stack([c1, np.zeros_like(c1), np.zeros_like(c1)]),
        np.column_stack([np.zeros_like(c2), c2, np.zeros_like(c2)]),
    ]) + rng.normal(0, 0.05, (N, 3))

    # Fake 4-ray sparse linear starburst in 4D!
    m = N // 4
    star4 = np.vstack([
        np.eye(4)[k][None, :] * (rng.exponential(1.0, m)[:, None] + 0.1) for k in range(4)
    ]) + rng.normal(0, 0.05, (4 * m, 4))

    # 5D Packed Multi-Linear LRH (pairs of rays firing together)
    p_lrh = np.zeros((N, 5), dtype=np.float32)
    for i in range(N):
        k_on = rng.choice(5, size=2, replace=False)
        p_lrh[i, k_on] = rng.exponential(1.0, size=2)
    p_lrh += rng.normal(0, 0.05, (N, 5))

    g4 = rng.normal(0, 1, (N, 4))

    cases = [
        ("Flat 2-Torus T^2 (4D)", t2, "2-Torus (T2 = S1xS1)"),
        ("Hollow 2-Sphere S^2 (3D)", s2, "Hollow 2-Sphere (S2)"),
        ("Curved 2D Surface (4D)", surf4d, "Curved 2D Surface (in 3D-6D)"),
        ("Closed Ring S^1 (2D)", s1, "Closed Ring (S1)"),
        ("FAKE 2-Ray L-Shape (3D)", l_shape, "Packed Multi-Linear (LRH)"),
        ("FAKE 4-Ray Starburst (4D)", star4, "Packed Multi-Linear (LRH)"),
        ("5D Packed Linear LRH", p_lrh, "Packed Multi-Linear (LRH)"),
        ("4D Gaussian Null", g4, "Unstructured / Null-Matched"),
    ]

    n_pass = 0
    rows = []
    for name, pts, expected in cases:
        res = scan_unified_block(pts, active_rank=pts.shape[1], n_fps=120, n_null=6, seed=42)
        ok = res["geometry_class"] == expected
        n_pass += int(ok)
        rows.append({"name": name, "expected": expected, "got": res["geometry_class"], "ok": ok, "imposter": res["imposter_reason"]})
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {name:26s} -> {res['geometry_class']:28s} "
            f"(h1Z={res['h1_z']:5.1f}, h2Z={res['h2_z']:5.1f}, strZ={res['stretch_z']:5.1f}, imp='{res['imposter_reason']}')",
            flush=True,
        )
    print(f"Calibration Score: {n_pass}/{len(cases)} passed!", flush=True)
    return {"passed": n_pass, "total": len(cases), "cases": rows}


def _plot_unified_summary(report: Dict[str, Any], out_path: Path) -> None:
    """Plot per-layer rank survival + imposter-hardened true-nonlinearity vs. linear summary."""
    layers = sorted([int(k) for k in report["layers"].keys()])
    if not layers:
        return
    max_rank = int(report["config"]["max_rank"])
    xs = np.arange(len(layers))
    xlabels = [f"L{L}" for L in layers]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: True Nonlinear vs. Packed Multi-Linear vs. Unstructured
    nl_pct = [report["layers"][str(L)]["true_nonlinear_pct"] for L in layers]
    lin_pct = [report["layers"][str(L)]["linear_and_packed_pct"] for L in layers]
    null_pct = [report["layers"][str(L)]["unstructured_pct"] for L in layers]
    imp_cnt = [report["layers"][str(L)]["imposters_reclassified"] for L in layers]

    w = 0.27
    axes[0].bar(xs - w, lin_pct, width=w, color="#805ad5", label="Linear + Packed Multi-Linear (incl. filtered rays)")
    axes[0].bar(xs, nl_pct, width=w, color="#e53e3e", label="Hardened True Nonlinear (T2/S2/S1/Curved/Sheet)")
    axes[0].bar(xs + w, null_pct, width=w, color="#a0aec0", label="Unstructured / Null-Matched")
    for i in range(len(layers)):
        axes[0].text(xs[i], nl_pct[i] + 1.5, f"{nl_pct[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#c53030")
        if imp_cnt[i] > 0:
            axes[0].text(xs[i] - w, lin_pct[i] + 1.5, f"{lin_pct[i]:.0f}%\n({imp_cnt[i]} ray)", ha="center", fontsize=7)
    axes[0].set_title(
        f"A. Imposter-Hardened Geometry ({report['model'].upper()}, G={report['config']['n_groups']}, b_max={max_rank})",
        fontsize=10, fontweight="bold",
    )
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(xlabels)
    axes[0].set_ylabel("% of Active Blocks")
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=7.8, loc="upper right")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Stacked Rank Survival (1D..max_rank) per layer
    bottom = np.zeros(len(layers), dtype=np.float64)
    colors = ["#319795", "#3182ce", "#805ad5", "#dd6b20", "#e53e3e", "#2d3748"]
    for r in range(1, max_rank + 1):
        vals = np.array([report["layers"][str(L)]["rank_histogram"].get(f"{r}D", 0) for L in layers], dtype=np.float64)
        axes[1].bar(xs, vals, bottom=bottom, width=0.55, color=colors[(r - 1) % len(colors)], label=f"{r}D")
        bottom += vals
    axes[1].set_title("B. Dynamic SVD Rank Survival Across Depth (1D..max_rank)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(xlabels)
    axes[1].set_ylabel("Number of Blocks")
    axes[1].legend(title="Pruned Rank", fontsize=8, ncol=3, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"Unified Blind Geometric Atlas v3 — {report['model'].upper()} ({report['modality']}, tag={report['tag']})",
        fontsize=11.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_unified_atlas(args: argparse.Namespace) -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / f"unified_{args.model}_{args.tag}"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"unified_{args.model}_census.json"

    # Load or initialize crash-safe report
    if json_path.exists() and not args.force:
        report = json.loads(json_path.read_text(encoding="utf-8"))
        print(f"[UnifiedAtlas] Resuming existing report from {json_path} ({len(report['layers'])} layers done)", flush=True)
    else:
        report = {
            "modality": args.modality,
            "model": args.model,
            "tag": args.tag,
            "config": {
                "n_groups": args.n_groups,
                "max_rank": args.max_rank,
                "l0": args.l0,
                "var_thresh": args.var_thresh,
                "epochs": args.epochs,
                "n_fps": args.n_fps,
                "n_null": args.n_null,
                "max_samples": args.max_samples,
                "strip_registers": bool(args.strip_registers),
                "max_norm_ratio": float(args.max_norm_ratio),
            },
            "layers": {},
        }

    # Extract / load cached activations for Vision or Language
    if args.modality == "vision":
        data = load_image_dataset(args.dataset, cache_dir=cache_dir, n_images=args.n_images, seed=args.seed)
        bundles = extract_multilayer_vision(
            model_key=args.model,
            image_paths=data["image_paths"],
            cache_dir=cache_dir,
            layers=args.layers,
            dataset_tag=data["dataset_tag"],
            all_patches=args.all_patches,
        )
        n_sel = len(bundles[args.layers[0]]["patch_indices"])
        entity_ids_full = np.repeat(np.arange(len(data["image_paths"]), dtype=np.int32), n_sel)
    else:
        text_path = Path(args.text_file) if args.text_file else (cache_dir / "wikitext2_raw.txt")
        spec = LLM_SPECS[args.model]
        tok = AutoTokenizer.from_pretrained(spec["hf_id"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        token_seqs = build_token_sequences(text_path, tok, n_sequences=args.n_sequences, seq_len=128, seed=args.seed)
        bundles = extract_multilayer_llm(
            model_key=args.model,
            token_seqs=token_seqs,
            cache_dir=cache_dir,
            layers=args.layers,
            skip_prefix=8,
        )
        entity_ids_full = np.repeat(np.arange(len(token_seqs), dtype=np.int32), 120)

    rng = np.random.default_rng(args.seed)

    for L in args.layers:
        if str(L) in report["layers"] and not args.force:
            print(f"[UnifiedAtlas] Skipping already-completed Layer {L} (use --force to recompute)", flush=True)
            continue

        tL = time.time()
        print(f"\n--- {args.model.upper()} Layer {L}: DynamicAdaptiveBSF(G={args.n_groups}, b_max={args.max_rank}, k={args.l0}) ---", flush=True)
        arr = np.load(bundles[L]["norm_path"]).astype(np.float32)
        reg_meta = {"stripped": False, "n_stripped": 0, "pct_stripped": 0.0, "p99_over_median": 1.0}
        if args.modality == "vision" and args.strip_registers:
            raw = arr * np.float32(bundles[L]["global_rms"]) + bundles[L]["mu_pos"][None, :, :]
            raw_flat = raw.reshape(-1, raw.shape[-1])
            norms = np.linalg.norm(raw_flat, axis=-1)
            med_norm = float(np.median(norms))
            p99_ratio = float(np.percentile(norms, 99) / max(med_norm, 1e-8))
            keep_mask = norms <= (args.max_norm_ratio * med_norm)
            n_stripped = int((~keep_mask).sum())
            pct_stripped = 100.0 * n_stripped / max(1, len(norms))
            keep_2d = keep_mask.reshape(arr.shape[0], arr.shape[1])
            mu_clean = np.zeros_like(bundles[L]["mu_pos"], dtype=np.float32)
            for p_i in range(arr.shape[1]):
                m_p = keep_2d[:, p_i]
                mu_clean[p_i] = (
                    raw[m_p, p_i].mean(axis=0, dtype=np.float64).astype(np.float32)
                    if m_p.any()
                    else bundles[L]["mu_pos"][p_i]
                )
            centered = (raw - mu_clean[None, :, :])[keep_2d]
            rms_clean = math.sqrt(float(np.mean(np.sum(centered * centered, axis=-1, dtype=np.float64)))) / math.sqrt(
                float(centered.shape[-1])
            )
            flat = np.ascontiguousarray(centered / np.float32(max(rms_clean, 1e-8)), dtype=np.float32)
            ent_ids_layer = entity_ids_full[keep_mask]
            reg_meta = {
                "stripped": True,
                "n_stripped": n_stripped,
                "pct_stripped": round(pct_stripped, 3),
                "p99_over_median": round(p99_ratio, 3),
                "clean_global_rms": round(rms_clean, 4),
            }
            print(
                f"  [RegisterFilter L{L}] raw p99/med={p99_ratio:.2f}x | stripped {n_stripped} ({pct_stripped:.2f}%) "
                f"patches > {args.max_norm_ratio:.1f}x median | clean_rms={rms_clean:.4f}",
                flush=True,
            )
            del raw, raw_flat, centered
        else:
            flat = arr.reshape(-1, arr.shape[-1])
            ent_ids_layer = entity_ids_full
        del arr

        if args.max_samples > 0 and len(flat) > args.max_samples:
            sub_idx = rng.choice(len(flat), size=args.max_samples, replace=False)
            flat = np.ascontiguousarray(flat[sub_idx], dtype=np.float32)
            ent_ids = ent_ids_layer[sub_idx]
        else:
            flat = np.ascontiguousarray(flat, dtype=np.float32)
            ent_ids = ent_ids_layer

        model, bsf_m = train_dynamic_adaptive_bsf(
            flat,
            n_groups=args.n_groups,
            max_rank=args.max_rank,
            l0=args.l0,
            var_thresh=args.var_thresh,
            epochs=args.epochs,
            batch_size=2048,
            lr=3e-3,
            seed=args.seed + L,
            verbose=False,
        )
        ranks = model.active_ranks()
        rank_hist = {f"{r}D": int((ranks == r).sum()) for r in range(1, args.max_rank + 1)}

        # Save adaptive checkpoint so downstream chart compiler / visualizer can load any 1D..6D block
        ckpt_path = ckpt_dir / f"adaptive_bsf_{args.model}_l{L}_g{args.n_groups}_r{args.max_rank}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "d_in": flat.shape[-1],
                "n_groups": args.n_groups,
                "max_rank": args.max_rank,
                "l0": args.l0,
                "active_ranks": ranks,
                "r2": bsf_m["r2"],
            },
            ckpt_path,
        )

        z_codes, active_mask = encode_dynamic_adaptive(model, flat, batch_size=4096)
        dead_cnt = int((active_mask.sum(axis=0) == 0).sum())
        del model, flat
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        scanned = scan_all_unified_blocks(
            z_codes=z_codes,
            active_mask=active_mask,
            active_ranks=ranks,
            min_active=150,
            entity_ids=ent_ids,
            min_entities=25,
            n_fps=args.n_fps,
            n_null=args.n_null,
            seed=args.seed + L * 101,
            n_workers=args.workers,
        )
        del z_codes, active_mask

        counts = {c: 0 for c in UNIFIED_CLASS_ORDER}
        imp_cnt = 0
        for s in scanned:
            counts[s["geometry_class"]] = counts.get(s["geometry_class"], 0) + 1
            if s["imposter_flagged"]:
                imp_cnt += 1

        n_elig = max(1, len(scanned))
        nl_cnt = sum(counts[c] for c in TRUE_NONLINEAR_CLASSES)
        lin_cnt = counts["1D Linear Slider"] + counts["Packed Multi-Linear (LRH)"] + counts["Discrete Clusters"]
        null_cnt = counts["Unstructured / Null-Matched"]

        top_hd = sorted(
            [s for s in scanned if s["geometry_class"] in TRUE_NONLINEAR_CLASSES],
            key=lambda x: (x["h2_z"] + x["h1_z"] + x["stretch_z"]),
            reverse=True,
        )[:12]

        report["layers"][str(L)] = {
            "layer": L,
            "register_filter": reg_meta,
            "bsf_r2": bsf_m["r2"],
            "dead_blocks": dead_cnt,
            "n_eligible": len(scanned),
            "rank_histogram": rank_hist,
            "class_counts": counts,
            "imposters_reclassified": imp_cnt,
            "true_nonlinear_pct": round(100.0 * nl_cnt / n_elig, 2),
            "linear_and_packed_pct": round(100.0 * lin_cnt / n_elig, 2),
            "unstructured_pct": round(100.0 * null_cnt / n_elig, 2),
            "top_manifolds": top_hd,
            "blocks": scanned,
            "checkpoint": ckpt_path.name,
            "elapsed_s": round(time.time() - tL, 1),
        }

        # Crash-safe incremental save after EVERY layer!
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"  [L{L:2d}] R^2={bsf_m['r2']:.4f} | Dead={dead_cnt} | Ranks={rank_hist} | "
            f"True NL={report['layers'][str(L)]['true_nonlinear_pct']:.1f}% "
            f"(T2={counts['2-Torus (T2 = S1xS1)']}, S2={counts['Hollow 2-Sphere (S2)']}, "
            f"S1={counts['Closed Ring (S1)']}, Curv2D={counts['Curved 2D Surface (in 3D-6D)']}, "
            f"Curv3D+={counts['Curved 3D+ Manifold']}, Arc={counts['1D Curved Arc / Helix']}, "
            f"Sheet={counts['Flat 2D Sheet / Disk']}) | Imposters caught={imp_cnt} ({time.time() - tL:.1f}s)",
            flush=True,
        )

    plot_path = out_dir / f"unified_{args.model}_summary.png"
    _plot_unified_summary(report, plot_path)
    print(f"\n=== UNIFIED ATLAS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Unified Blind Geometric Atlas v3 (Overcomplete + Adaptive 1D..6D + H2 + Imposter Filter)")
    p.add_argument("--calibrate", action="store_true", help="Run 8-shape synthetic calibration (T^2, S^2, L-shape, 4-ray starburst)")
    p.add_argument("--modality", choices=["vision", "language"], default="vision")
    p.add_argument("--model", type=str, default="dinov2")
    p.add_argument("--dataset", type=str, default="imagenette", help="'imagenette' or 'folder:/path/to/images'")
    p.add_argument("--text-file", type=str, default="", help="Text corpus path for language modality")
    p.add_argument("--layers", type=int, nargs="+", default=[3, 7, 11])
    p.add_argument("--n-images", type=int, default=3000)
    p.add_argument("--n-sequences", type=int, default=1600)
    p.add_argument("--all-patches", action="store_true")
    p.add_argument("--n-groups", type=int, default=512, help="Number of adaptive blocks (512-1024 = overcomplete!)")
    p.add_argument("--max-rank", type=int, default=6, help="Starting rank before dynamic SVD pruning (4 or 6)")
    p.add_argument("--l0", type=int, default=6, help="Active blocks per token/patch")
    p.add_argument("--var-thresh", type=float, default=0.06, help="SVD variance cutoff for rank pruning")
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--max-samples", type=int, default=64000, help="Max activations per layer (0 = use all)")
    p.add_argument("--n-fps", type=int, default=120)
    p.add_argument("--n-null", type=int, default=6)
    p.add_argument("--workers", type=int, default=None, help="CPU workers for H_2 scanner (auto on Linux, 1 on Windows)")
    p.add_argument("--strip-registers", action="store_true", help="Vision only: strip extreme high-norm Darcet register patches (> max_norm_ratio * median) and re-normalize")
    p.add_argument("--max-norm-ratio", type=float, default=3.0, help="Raw patch norm cutoff multiplier vs. layer median when --strip-registers is enabled")
    p.add_argument("--tag", type=str, default="v3_adaptive6d")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.calibrate:
        run_unified_calibration()
        return

    run_unified_atlas(args)


if __name__ == "__main__":
    main()
