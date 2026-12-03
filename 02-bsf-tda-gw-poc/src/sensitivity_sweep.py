"""Overcompleteness, Block-Size, & Multi-Seed Sensitivity Sweep (Cached DINOv2).

Closes Reviewer Objection #1 ("Complete Bottleneck Confound: G=256 x 3D = 768"):
    Uses our already-cached DINOv2-base activations (`N=3,000` photos, zero ViT
    re-extraction!) to test whether the U-shaped depth curve and the ~60-75% LRH
    vs. ~15-40% nonlinear manifold split hold robustly under:

    1. **2x Overcomplete Dictionary (`G=512, b=3, l0=6` = 1,536 dims in R^768)**
       across Layers 3, 7, and 11.
    2. **Block-Size Sweep (`b=2` with `G=384`, `b=3` with `G=256`, `b=4` with `G=192`,
       all matched to 768 total dictionary dims)** at Layer 7 and Layer 11.
    3. **Multi-Seed Stability (`seed = 42, 101, 202`)** at Layer 7 (`G=256, b=3`),
       reporting exact mean +/- std across independent random initializations.

Saves incremental crash-safe progress after every configuration to
`outputs/sensitivity_sweep_report.json` and plots `outputs/sensitivity_sweep_plot.png`.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.bsf_train import encode_blocks, train_bsf
from src.geom_scanner import CLASS_ORDER, compute_subspace_affinity_matrix, scan_all_blocks


NL_CLASSES = [
    "Closed Ring (S1)",
    "Helix / 3D Curve",
    "Curved Arc",
    "Branching / Starburst",
    "2D Sheet / Disk",
    "Discrete Clusters",
]
LIN_CLASSES = ["Linear Slider", "Packed Linear (LRH)"]


def _run_one_config(
    tag: str,
    layer: int,
    n_groups: int,
    group_size: int,
    l0: int,
    epochs: int,
    seed: int,
    cache_dir: Path,
    n_null: int = 12,
) -> Dict[str, Any]:
    t0 = time.time()
    stats = np.load(cache_dir / f"atlas_dinov2_l{layer}_n3000_stats.npz")
    n_sel = len(stats["patch_indices"])
    patch_img_ids = np.repeat(np.arange(3000, dtype=np.int32), n_sel)

    norm_arr = np.load(cache_dir / f"atlas_dinov2_l{layer}_n3000_norm.npy")
    flat_acts = norm_arr.reshape(-1, norm_arr.shape[-1])
    del norm_arr

    print(
        f"\n[Sweep] {tag}: DINOv2 L{layer} | G={n_groups} x {group_size}D (total={n_groups*group_size}) | l0={l0} | seed={seed}",
        flush=True,
    )
    ckpt_path = cache_dir / f"sweep_dinov2_l{layer}_g{n_groups}_b{group_size}_k{l0}_ep{epochs}_s{seed}.pt"
    model_bsf, bsf_metrics = train_bsf(
        activations=flat_acts,
        n_groups=n_groups,
        group_size=group_size,
        l0=l0,
        epochs=epochs,
        batch_size=2048,
        lr=3e-3,
        resample_dead=True,
        checkpoint_path=ckpt_path,
        seed=seed,
        verbose=False,
    )

    decoder_np = model_bsf.decoder.detach().cpu().numpy()
    omega = compute_subspace_affinity_matrix(decoder_np)
    off_diag = omega[~np.eye(n_groups, dtype=bool)]
    high_overlap = int(np.sum(off_diag > 0.5) // 2)

    enc = encode_blocks(model_bsf, flat_acts, batch_size=4096, return_u=False)
    del flat_acts, model_bsf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scanned = scan_all_blocks(
        z_codes=enc["z"],
        active_mask=enc["active_mask"],
        min_active=200,
        image_ids=patch_img_ids,
        min_images=40,
        n_fps=200,
        n_null=n_null,
        seed=seed + layer,
        verbose=True,
    )
    del enc
    gc.collect()

    counts = {c: 0 for c in CLASS_ORDER}
    for r in scanned:
        counts[r["geometry_class"]] = counts.get(r["geometry_class"], 0) + 1

    n_elig = max(len(scanned), 1)
    nl_pct = 100.0 * sum(counts[c] for c in NL_CLASSES) / n_elig
    lin_pct = 100.0 * sum(counts[c] for c in LIN_CLASSES) / n_elig
    null_pct = 100.0 * counts["Unstructured / Null-Matched"] / n_elig

    res = {
        "tag": tag,
        "layer": layer,
        "n_groups": n_groups,
        "group_size": group_size,
        "total_dict_dims": n_groups * group_size,
        "l0": l0,
        "seed": seed,
        "bsf_r2": round(float(bsf_metrics["r2"]), 4),
        "dead_blocks": int(bsf_metrics["dead_blocks"]),
        "n_eligible": len(scanned),
        "high_overlap_pairs_gt_0.5": high_overlap,
        "nonlinear_pct": round(nl_pct, 2),
        "linear_plus_lrh_pct": round(lin_pct, 2),
        "unstructured_null_pct": round(null_pct, 2),
        "class_counts": counts,
        "runtime_sec": round(time.time() - t0, 1),
    }
    print(
        f"  >>> {tag}: R^2={res['bsf_r2']:.3f} | elig={res['n_eligible']}/{n_groups} | "
        f"NL={nl_pct:.1f}% | Lin+LRH={lin_pct:.1f}% | Null={null_pct:.1f}% ({res['runtime_sec']}s)",
        flush=True,
    )
    return res


def plot_sensitivity_sweep(report: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    layers = [3, 7, 11]

    # Panel 1: 1x Complete (G=256) vs 2x Overcomplete (G=512) U-shaped depth curve!
    base = report["baseline_g256_b3"]
    oc = report["overcomplete_g512_b3"]
    axes[0].plot(layers, [base[str(L)]["nonlinear_pct"] for L in layers], "o-", lw=2.3, color="#2b6cb0", label="G=256 (1x) Nonlinear%")
    axes[0].plot(layers, [oc[str(L)]["nonlinear_pct"] for L in layers], "s--", lw=2.3, color="#e53e3e", label="G=512 (2x) Nonlinear%")
    axes[0].plot(layers, [base[str(L)]["linear_plus_lrh_pct"] for L in layers], "o:", lw=2.0, color="#805ad5", label="G=256 (1x) Lin+LRH%")
    axes[0].plot(layers, [oc[str(L)]["linear_plus_lrh_pct"] for L in layers], "s:", lw=2.0, color="#dd6b20", label="G=512 (2x) Lin+LRH%")
    axes[0].set_xticks(layers)
    axes[0].set_xlabel("DINOv2 Layer")
    axes[0].set_ylabel("% of Active Blocks")
    axes[0].set_title("Overcompleteness Check (G=256 vs. G=512)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel 2: Block Size (b=2 vs b=3 vs b=4) at L7 and L11
    bs_vals = [2, 3, 4]
    x = np.arange(len(bs_vals))
    w = 0.25
    for idx_L, (L, col_nl, col_lin) in enumerate([(7, "#dd6b20", "#805ad5"), (11, "#2b6cb0", "#319795")]):
        nl_v = [report["block_size_sweep"][f"L{L}_b{b}"]["nonlinear_pct"] for b in bs_vals]
        lin_v = [report["block_size_sweep"][f"L{L}_b{b}"]["linear_plus_lrh_pct"] for b in bs_vals]
        axes[1].plot(bs_vals, nl_v, "o-", lw=2.2, color=col_nl, label=f"L{L} Nonlinear%")
        axes[1].plot(bs_vals, lin_v, "s--", lw=2.0, color=col_lin, label=f"L{L} Lin+LRH%")
    axes[1].set_xticks(bs_vals)
    axes[1].set_xticklabels(["b=2\n(G=384)", "b=3\n(G=256)", "b=4\n(G=192)"])
    axes[1].set_ylabel("% of Active Blocks")
    axes[1].set_title("Block Size Sensitivity (Matched 768 Dict Dims)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Multi-Seed Stability at DINOv2 L7 (G=256, b=3)
    seeds = report["multiseed_l7"]
    s_keys = [str(s["seed"]) for s in seeds]
    xs = np.arange(len(s_keys))
    axes[2].bar(xs - 0.25, [s["nonlinear_pct"] for s in seeds], width=0.25, color="#dd6b20", label="Nonlinear%")
    axes[2].bar(xs, [s["linear_plus_lrh_pct"] for s in seeds], width=0.25, color="#805ad5", label="Lin+LRH%")
    axes[2].bar(xs + 0.25, [s["unstructured_null_pct"] for s in seeds], width=0.25, color="#a0aec0", label="Null%")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([f"seed={k}\n(R2={s['bsf_r2']:.3f})" for k, s in zip(s_keys, seeds)], fontsize=8.5)
    axes[2].set_ylabel("% of Active Blocks")
    axes[2].set_title("Multi-Seed Stability (DINOv2 L7, G=256 x 3D)")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Sensitivity Sweep: Overcompleteness, Block Size, & Multi-Seed Robustness (DINOv2)", fontsize=12.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_sensitivity_sweep() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"
    json_path = outputs_dir / "sensitivity_sweep_report.json"

    # Pull existing baseline G=256, b=3, seed=42 from DINOv2 v2 census
    dino_census = json.load(open(outputs_dir / "atlas_dinov2_v2_g256" / "atlas_dinov2_census.json", encoding="utf-8"))
    baseline: Dict[str, Any] = {}
    for L in (3, 7, 11):
        ld = dino_census["layers"][str(L)]
        cc = ld["class_counts"]
        n_el = max(int(ld["n_eligible"]), 1)
        baseline[str(L)] = {
            "layer": L,
            "n_groups": 256,
            "group_size": 3,
            "seed": 42,
            "bsf_r2": round(float(ld["bsf_metrics"]["r2"]), 4),
            "n_eligible": int(ld["n_eligible"]),
            "high_overlap_pairs_gt_0.5": int(ld["high_overlap_pairs_gt_0.5"]),
            "nonlinear_pct": round(100.0 * sum(cc.get(c, 0) for c in NL_CLASSES) / n_el, 2),
            "linear_plus_lrh_pct": round(100.0 * sum(cc.get(c, 0) for c in LIN_CLASSES) / n_el, 2),
            "unstructured_null_pct": round(100.0 * cc.get("Unstructured / Null-Matched", 0) / n_el, 2),
            "class_counts": cc,
        }

    if json_path.exists():
        report = json.load(open(json_path, encoding="utf-8"))
    else:
        report = {
            "baseline_g256_b3": baseline,
            "overcomplete_g512_b3": {},
            "block_size_sweep": {
                "L7_b3": baseline["7"],
                "L11_b3": baseline["11"],
            },
            "multiseed_l7": [baseline["7"]],
        }

    def _save():
        report["runtime_sec"] = round(time.time() - t0, 1)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    # 1. 2x Overcomplete (G=512, b=3, l0=6) across L3, L7, L11
    for L in (3, 7, 11):
        if str(L) not in report["overcomplete_g512_b3"]:
            report["overcomplete_g512_b3"][str(L)] = _run_one_config(
                tag=f"overcomplete_L{L}_g512_b3",
                layer=L,
                n_groups=512,
                group_size=3,
                l0=6,
                epochs=100,
                seed=42,
                cache_dir=cache_dir,
                n_null=10,
            )
            _save()

    # 2. Block-Size Sweep (b=2 with G=384, b=4 with G=192) at L7 and L11
    for L in (7, 11):
        for b_sz, g_n, k_l0 in [(2, 384, 9), (4, 192, 5)]:
            key = f"L{L}_b{b_sz}"
            if key not in report["block_size_sweep"]:
                report["block_size_sweep"][key] = _run_one_config(
                    tag=f"blocksize_{key}_g{g_n}",
                    layer=L,
                    n_groups=g_n,
                    group_size=b_sz,
                    l0=k_l0,
                    epochs=100,
                    seed=42,
                    cache_dir=cache_dir,
                    n_null=10,
                )
                _save()

    # 3. Multi-Seed Stability at L7 (seeds 101 and 202 alongside baseline seed 42)
    existing_seeds = {int(s["seed"]) for s in report["multiseed_l7"]}
    for s_val in (101, 202):
        if s_val not in existing_seeds:
            res_s = _run_one_config(
                tag=f"multiseed_L7_s{s_val}",
                layer=7,
                n_groups=256,
                group_size=3,
                l0=6,
                epochs=100,
                seed=s_val,
                cache_dir=cache_dir,
                n_null=12,
            )
            report["multiseed_l7"].append(res_s)
            _save()

    # Compute mean +/- std across the 3 seeds
    ms = report["multiseed_l7"]
    report["multiseed_l7_summary"] = {
        "n_seeds": len(ms),
        "r2_mean_std": [round(float(np.mean([x["bsf_r2"] for x in ms])), 4), round(float(np.std([x["bsf_r2"] for x in ms])), 4)],
        "nonlinear_pct_mean_std": [round(float(np.mean([x["nonlinear_pct"] for x in ms])), 2), round(float(np.std([x["nonlinear_pct"] for x in ms])), 2)],
        "linear_lrh_pct_mean_std": [round(float(np.mean([x["linear_plus_lrh_pct"] for x in ms])), 2), round(float(np.std([x["linear_plus_lrh_pct"] for x in ms])), 2)],
        "null_pct_mean_std": [round(float(np.mean([x["unstructured_null_pct"] for x in ms])), 2), round(float(np.std([x["unstructured_null_pct"] for x in ms])), 2)],
    }
    _save()

    plot_path = outputs_dir / "sensitivity_sweep_plot.png"
    plot_sensitivity_sweep(report, plot_path)
    print(f"\n=== SENSITIVITY SWEEP COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON : {json_path}", flush=True)
    print(f"Saved Plot : {plot_path}", flush=True)


if __name__ == "__main__":
    run_sensitivity_sweep()
