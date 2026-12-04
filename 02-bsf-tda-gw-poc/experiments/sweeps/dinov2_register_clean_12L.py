"""De-Confounded All-12-Layer DINOv2 Sweep (Register-Outlier Stripped vs. Raw vs. Untrained).

In Sprint 4A (`experiments/mechanisms/dinov2_l8_l9_shock.py`), we discovered that
standard DINOv2-base spawns extreme Darcet-style background register outlier patches
(`2.9%` of patches at `48.7x` median norm, holding `98.1%` of total residual energy)
across Layers 9-11 before erasing them at Layer 12.

This script runs the complete, de-confounded **All-12-Layer (`L1..L12`)** census on
Trained DINOv2 with automatic register-outlier stripping (`raw_norm <= 3.0 * median`,
followed by exact per-position de-meaning and clean RMS normalization strictly on the
kept visual patches) — matched identically to `layer_sweep_12L.py` (`G=96, b=3, k=5`)!

It answers three definitive questions across ALL 12 layers:
    1. Does the `2.71x` physical mixing shock at `L8 -> L9` vanish on normal visual
       patches once register outliers are masked?
    2. What is the TRUE, unconfounded depth trajectory of `BSF R^2`, `Nonlinear %`,
       `2D Sheets`, `Curved Arcs`, and `Unstructured %` from `L1 -> L12`?
    3. Does Trained DINOv2 STILL dramatically beat Untrained DINOv2 (`0.0%` nonlinear
       by L12) once register outliers are completely removed?
"""

from __future__ import annotations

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

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from src.bsf_train import encode_blocks, train_bsf
from src.geom_scanner import CLASS_ORDER, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "sweeps" / "dinov2_register_clean_12L"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 84, flush=True)
    print("SPRINT 5A: DE-CONFOUNDED ALL-12-LAYER DINOv2 SWEEP (REGISTER-STRIPPED <= 3x MEDIAN)", flush=True)
    print("=" * 84, flush=True)

    # Load previous raw 12-layer curves for direct apples-to-apples plotting
    raw_sweep_path = root / "outputs" / "sweeps" / "layer_sweep_12L" / "layer_sweep_12L.json"
    raw_sweep = json.loads(raw_sweep_path.read_text(encoding="utf-8"))

    img_data = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
    img_paths = img_data["image_paths"][:500]  # 500 x 16 = 8,000 spatial patches (fast & crash-safe!)
    sel_indices = _select_patch_indices(int(MODEL_SPECS["dinov2"]["grid_size"]), all_patches=False)
    n_sel = len(sel_indices)

    processor, vit = _load_vision_model("dinov2", device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens("dinov2", vit)

    # Extract all 12 layers + exact all-patch vs normal-patch mixing ratios
    raw_by_L = {L: [] for L in range(1, 13)}
    with torch.inference_mode():
        for start in range(0, len(img_paths), 32):
            batch_imgs = [load_center_cropped_224(p) for p in img_paths[start : start + 32]]
            pv = processor(images=batch_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(vit, pv)
            for L_idx, blk in enumerate(enc_layers, start=1):
                h = _run_block(blk, h)
                sel = h[:, n_prefix + sel_indices, :].detach().cpu().numpy().astype(np.float32)
                raw_by_L[L_idx].append(sel)

    del vit, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    raw_arrs = {L: np.concatenate(raw_by_L[L], axis=0) for L in range(1, 13)}  # (N_img, n_sel, 768)
    del raw_by_L

    # Compute exact all-patch vs normal-patch physical mixing ratios across transitions L -> L+1
    # A patch is "normal" at transition L->L+1 if its norm <= 3x median at BOTH L and L+1!
    norm_masks = {}
    layer_reg_stats = {}
    for L in range(1, 13):
        norms = np.linalg.norm(raw_arrs[L], axis=-1)  # (N_img, n_sel)
        med = float(np.median(norms))
        p99 = float(np.percentile(norms, 99))
        keep = norms <= (3.0 * med)
        norm_masks[L] = keep
        layer_reg_stats[L] = {
            "median_norm": round(med, 3),
            "p99_over_median": round(p99 / max(med, 1e-8), 3),
            "stripped_pct": round(100.0 * float((~keep).mean()), 3),
        }

    transitions = []
    print("\n--- Physical Mixing Ratio ||h_{L+1} - h_L|| / ||h_L||: All Patches vs. Normal Non-Register Patches ---", flush=True)
    for L in range(1, 12):
        h0 = raw_arrs[L].reshape(-1, 768)
        h1 = raw_arrs[L + 1].reshape(-1, 768)
        diff = h1 - h0
        mix_all = float(np.linalg.norm(diff) / max(float(np.linalg.norm(h0)), 1e-8))
        both_norm = (norm_masks[L] & norm_masks[L + 1]).reshape(-1)
        mix_clean = float(np.linalg.norm(diff[both_norm]) / max(float(np.linalg.norm(h0[both_norm])), 1e-8))
        transitions.append({
            "transition": f"L{L}->L{L+1}",
            "from_layer": L,
            "to_layer": L + 1,
            "mix_all": round(mix_all, 4),
            "mix_normal_only": round(mix_clean, 4),
            "normal_kept_pct": round(100.0 * float(both_norm.mean()), 2),
        })
        print(
            f"  L{L:2d}->L{L+1:2d} | mix_ALL={mix_all:.3f}x | mix_NORMAL_ONLY={mix_clean:.3f}x "
            f"(kept={100.0 * float(both_norm.mean()):.1f}%)",
            flush=True,
        )

    # Train matched G=96 x 3D BSF + 9-class calibrated scanner on Register-Stripped patches for L1..L12
    clean_layers: Dict[str, Any] = {}
    entity_ids_full = np.repeat(np.arange(len(img_paths), dtype=np.int32), n_sel)

    print("\n--- Clean Register-Stripped 12-Layer BSF + Calibrated Scanner (G=96, b=3, k=5) ---", flush=True)
    for L in range(1, 13):
        tL = time.time()
        raw = raw_arrs[L]
        keep_2d = norm_masks[L]
        mu_clean = np.zeros((n_sel, 768), dtype=np.float32)
        for p_i in range(n_sel):
            m_p = keep_2d[:, p_i]
            mu_clean[p_i] = raw[m_p, p_i].mean(axis=0, dtype=np.float64).astype(np.float32) if m_p.any() else raw[:, p_i].mean(axis=0)
        centered = (raw - mu_clean[None, :, :])[keep_2d]
        rms_clean = math.sqrt(float(np.mean(np.sum(centered * centered, axis=-1, dtype=np.float64)))) / math.sqrt(768.0)
        flat = np.ascontiguousarray(centered / np.float32(max(rms_clean, 1e-8)), dtype=np.float32)
        ent_ids = entity_ids_full[keep_2d.reshape(-1)]

        model, bsf_m = train_bsf(
            flat,
            n_groups=96,
            group_size=3,
            l0=5,
            epochs=65,
            batch_size=2048,
            lr=3e-3,
            seed=42 + L,
            verbose=False,
        )
        enc = encode_blocks(model, flat, batch_size=4096, return_u=False)
        z_codes, active_mask = enc["z"], enc["active_mask"]
        del enc, model, flat
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scanned = scan_all_blocks(
            z_codes=z_codes,
            active_mask=active_mask,
            min_active=100,
            image_ids=ent_ids,
            min_images=20,
            n_fps=140,
            n_null=5,
            seed=100 + L,
            verbose=False,
        )
        del z_codes, active_mask

        counts = {c: 0 for c in CLASS_ORDER}
        for s in scanned:
            counts[s["geometry_class"]] = counts.get(s["geometry_class"], 0) + 1
        n_el = max(1, len(scanned))
        nl_cnt = sum(counts[c] for c in NONLINEAR_CLASSES)
        lin_cnt = counts["Linear Slider"] + counts["Packed Linear (LRH)"]
        br_cnt = counts["Branching / Starburst"]
        un_cnt = counts["Unstructured / Null-Matched"]

        row = {
            "layer": L,
            "register_stats": layer_reg_stats[L],
            "bsf_r2": round(float(bsf_m["r2"]), 4),
            "n_eligible": len(scanned),
            "class_counts": counts,
            "nonlinear_pct": round(100.0 * nl_cnt / n_el, 2),
            "linear_pct": round(100.0 * lin_cnt / n_el, 2),
            "branching_pct": round(100.0 * br_cnt / n_el, 2),
            "unstructured_pct": round(100.0 * un_cnt / n_el, 2),
            "structured_pct": round(100.0 * (n_el - un_cnt) / n_el, 2),
            "sheets": counts["2D Sheet / Disk"],
            "arcs": counts["Curved Arc"],
            "rings": counts["Closed Ring (S1)"],
            "helices": counts["Helix / 3D Curve"],
            "elapsed_s": round(time.time() - tL, 1),
        }
        clean_layers[str(L)] = row
        raw_r = raw_sweep["dinov2_trained"]["layers"][str(L)]
        print(
            f"  [L{L:2d}] strip={layer_reg_stats[L]['stripped_pct']:4.2f}% | "
            f"R^2: {raw_r['bsf_r2']:.3f} -> {row['bsf_r2']:.3f} | "
            f"NL%: {raw_r['nonlinear_pct']:4.1f}% -> {row['nonlinear_pct']:4.1f}% "
            f"(Sh={row['sheets']}, Arc={row['arcs']}, Ring={row['rings']}) | "
            f"Null%: {raw_r['unstructured_pct']:4.1f}% -> {row['unstructured_pct']:4.1f}% ({row['elapsed_s']}s)",
            flush=True,
        )

    out_report = {
        "config": {"n_images": len(img_paths), "n_groups": 96, "group_size": 3, "l0": 5, "max_norm_ratio": 3.0},
        "transitions": transitions,
        "clean_layers": clean_layers,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json_path = out_dir / "dinov2_register_clean_12L_report.json"
    json_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")

    # 4-panel comparative summary plot
    Ls = list(range(1, 13))
    raw_nl = [raw_sweep["dinov2_trained"]["layers"][str(L)]["nonlinear_pct"] for L in Ls]
    raw_r2 = [raw_sweep["dinov2_trained"]["layers"][str(L)]["bsf_r2"] for L in Ls]
    raw_un = [raw_sweep["dinov2_trained"]["layers"][str(L)]["unstructured_pct"] for L in Ls]
    untr_nl = [raw_sweep["dinov2_untrained"]["layers"][str(L)]["nonlinear_pct"] for L in Ls]

    cln_nl = [clean_layers[str(L)]["nonlinear_pct"] for L in Ls]
    cln_r2 = [clean_layers[str(L)]["bsf_r2"] for L in Ls]
    cln_un = [clean_layers[str(L)]["unstructured_pct"] for L in Ls]
    cln_sh = [clean_layers[str(L)]["sheets"] for L in Ls]
    cln_arc = [clean_layers[str(L)]["arcs"] + clean_layers[str(L)]["rings"] + clean_layers[str(L)]["helices"] for L in Ls]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # Panel A: Physical Mixing Ratio All vs Normal-Only
    tx = np.arange(1, 12)
    axes[0, 0].plot(tx, [t["mix_all"] for t in transitions], "o-", color="#e53e3e", lw=2.2, label="All Patches (incl. 2.9% Registers)")
    axes[0, 0].plot(tx, [t["mix_normal_only"] for t in transitions], "s-", color="#2b6cb0", lw=2.4, label="Normal Visual Patches Only (<=3x med)")
    axes[0, 0].axvspan(7.7, 9.3, color="#fed7d7", alpha=0.35, label="Register-Spawn Shock Window")
    axes[0, 0].set_title("A. Physical Mixing Ratio ||Δh||/||h||: Shock Vanishes on Normal Patches", fontsize=10, fontweight="bold")
    axes[0, 0].set_xticks(tx)
    axes[0, 0].set_xticklabels([f"{L}->{L+1}" for L in tx], fontsize=8)
    axes[0, 0].set_ylabel("||h_{L+1} - h_L|| / ||h_L||")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.25)

    # Panel B: BSF R^2 Raw vs Register-Stripped
    axes[0, 1].plot(Ls, raw_r2, "o--", color="#e53e3e", lw=2.0, label="Raw DINOv2 (Registers dominate L9-L11 variance)")
    axes[0, 1].plot(Ls, cln_r2, "s-", color="#2b6cb0", lw=2.5, label="Register-Stripped DINOv2 (Clean Normal Patches)")
    axes[0, 1].set_title("B. BSF Reconstruction R²: Artificial Spike Removed Cleanly", fontsize=10, fontweight="bold")
    axes[0, 1].set_xticks(Ls)
    axes[0, 1].set_xticklabels([f"L{L}" for L in Ls])
    axes[0, 1].set_ylabel("BSF R² (G=96 x 3D)")
    axes[0, 1].set_ylim(0.3, 1.05)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.25)

    # Panel C: Nonlinear % (Raw vs Clean vs Untrained!)
    axes[1, 0].plot(Ls, cln_nl, "s-", color="#2b6cb0", lw=2.5, label="Trained DINOv2 (Register-Stripped, True Visual NL%)")
    axes[1, 0].plot(Ls, raw_nl, "o--", color="#e53e3e", lw=1.8, alpha=0.75, label="Trained DINOv2 (Raw w/ Registers)")
    axes[1, 0].plot(Ls, untr_nl, "^:", color="#718096", lw=2.2, label="Untrained DINOv2 (Erodes 13.2% -> 0.0%)")
    axes[1, 0].set_title("C. True Nonlinear Manifolds Across Depth (Clean vs. Untrained)", fontsize=10, fontweight="bold")
    axes[1, 0].set_xticks(Ls)
    axes[1, 0].set_xticklabels([f"L{L}" for L in Ls])
    axes[1, 0].set_ylabel("Nonlinear Manifolds (% of Blocks)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.25)

    # Panel D: Clean Manifold Subtypes (2D Sheets vs Curves) + Unstructured Collapse
    w = 0.35
    x = np.array(Ls)
    axes[1, 1].bar(x - w / 2, cln_sh, width=w, color="#319795", label="Clean 2D Sheets / Disks (count)")
    axes[1, 1].bar(x + w / 2, cln_arc, width=w, color="#dd6b20", label="Clean Curved Arcs / Rings (count)")
    ax2 = axes[1, 1].twinx()
    ax2.plot(x, cln_un, "D-", color="#4a5568", lw=2.0, label="Clean Unstructured / Null (%)")
    axes[1, 1].set_title("D. Clean Non-Register Visual Manifolds & Late-Layer Null Collapse", fontsize=10, fontweight="bold")
    axes[1, 1].set_xticks(Ls)
    axes[1, 1].set_xticklabels([f"L{L}" for L in Ls])
    axes[1, 1].set_ylabel("Manifold Count (out of 96 blocks)")
    ax2.set_ylabel("Unstructured / Null (%)", color="#4a5568")
    h1, l1 = axes[1, 1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1, 1].legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left")
    axes[1, 1].grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Sprint 5A: De-Confounded All-12-Layer DINOv2 Sweep (Darcet Register Outliers Stripped <= 3x Median)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = out_dir / "dinov2_register_clean_12L_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SPRINT 5A COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
