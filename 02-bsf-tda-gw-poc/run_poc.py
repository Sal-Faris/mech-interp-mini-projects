"""End-to-end Phase 1 Proof-of-Concept runner (BSF + PH + GW).

Runs:
    1. Phase 1A (Gate 1A): Pure-math sanity check on 6 superposed 3D manifolds.
       Stops immediately if Gate 1A fails.
    2. Phase 1B: Frozen `facebook/dinov2-base` layer 8 synthetic vision PoC:
       - Generates 1,000 synthetic vision stimuli + foreground patch masks
       - Extracts & caches DINOv2-base layer 8 activations
       - Trains 3D GrassmannianBSF (d=768, n_groups=192, group_size=3, l0=6)
       - Runs Ripser PH + covariance-matched radial-shell null across blocks
       - Runs unpaired multi-start Euclidean & geodesic Gromov-Wasserstein
       - Saves JSON metrics and PNG diagnostic plots to `outputs/`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bsf_train import encode_blocks, train_bsf
from src.extract_acts import extract_or_load_dinov2_activations
from src.gw_eval import compare_clouds_gw
from src.synth_data import SHAPE_NAMES, generate_synthetic_vision_dataset
from src.tda_filter import score_all_blocks
from src.toy_check import run_phase1a


def _dominant_factor_for_block(entry: Dict[str, Any]) -> Tuple[str, float]:
    """Label a block by its highest validation probe score (for plot coloring only)."""
    scores = {
        "orientation": entry.get("orient_r2", -1.0),
        "hue": entry.get("hue_r2", -1.0),
        "frequency": entry.get("freq_r2", -1.0),
        # Convert 4-class accuracy (chance=0.25) to [0, 1] scale comparable to R^2
        "shape": (entry.get("shape_acc", 0.25) - 0.25) / 0.75,
    }
    best_name = max(scores, key=lambda k: scores[k] if np.isfinite(scores[k]) else -999.0)
    return best_name, float(scores[best_name])


def _align_to_pca_for_viewing(pts: np.ndarray) -> np.ndarray:
    """Rotate a 3D cloud into its principal axes (PC1, PC2, PC3) for clear face-on plots.

    This is an orthogonal rotation (rigid motion) applied ONLY for visualization
    so 2D loops/arcs sit cleanly in the (PC1, PC2) plane instead of edge-on.
    """
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return centered @ vh.T


def plot_top_dinov2_blocks(
    top_entries: List[Dict[str, Any]],
    fg_labels: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot 3D scatter clouds of the top 6 PH blocks colored by dominant factor."""
    n_show = min(6, len(top_entries))
    fig = plt.figure(figsize=(15, 9))

    for i in range(n_show):
        entry = top_entries[i]
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        pts = _align_to_pca_for_viewing(entry["pts_norm"])
        ds_idx = entry["dataset_indices"]

        dom_name, _ = _dominant_factor_for_block(entry)
        if dom_name == "orientation":
            colors = fg_labels["orientation"][ds_idx]
            cmap = "hsv"
            metric_str = f"ori R2={entry['orient_r2']:.2f}"
        elif dom_name == "hue":
            colors = fg_labels["hue"][ds_idx]
            cmap = "hsv"
            metric_str = f"hue R2={entry['hue_r2']:.2f}"
        elif dom_name == "frequency":
            colors = fg_labels["frequency"][ds_idx]
            cmap = "viridis"
            metric_str = f"freq R2={entry['freq_r2']:.2f}"
        else:
            colors = fg_labels["shape"][ds_idx]
            cmap = "tab10"
            metric_str = f"shp acc={entry['shape_acc']:.2f}"

        sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, cmap=cmap, s=16, alpha=0.85)
        ax.set_title(
            f"#{i + 1} Block {entry['block_id']} ({dom_name}: {metric_str})\n"
            f"Z_H1={entry['h1_z']:.2f} | L1={entry['h1_l1']:.3f} | SR={entry['stable_rank']:.2f}",
            fontsize=9.5,
        )
        ax.set_xlabel("PC1", fontsize=8)
        ax.set_ylabel("PC2", fontsize=8)
        ax.set_zlabel("PC3", fontsize=8)
        ax.view_init(elev=55, azim=-60)
        fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.08)

    fig.suptitle("Phase 1B (DINOv2 Layer 8): Top 6 Blocks Ranked by Null-Calibrated Z_H1", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_gw_results(
    gw_pairs: Dict[str, Dict[str, Any]],
    ori_hue_gw: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot (left) GW distance comparison vs controls and (right) recovered circular alignment."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: Grouped bar chart of Euclidean & Geodesic GW distances
    pair_names = list(gw_pairs.keys())
    euc_vals = [gw_pairs[k]["euc_gw_dist"] for k in pair_names]
    geo_vals = [gw_pairs[k]["geo_gw_dist"] for k in pair_names]

    x = np.arange(len(pair_names))
    w = 0.36
    axes[0].bar(x - w / 2, euc_vals, width=w, label="Euclidean GW", color="#2b6cb0")
    axes[0].bar(x + w / 2, geo_vals, width=w, label="Geodesic GW", color="#dd6b20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pair_names, rotation=22, ha="right", fontsize=9)
    axes[0].set_ylabel("Multi-start GW discrepancy (lower = closer)")
    axes[0].set_title("Unpaired GW: Cyclic Pair vs Non-Cyclic Controls")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Right panel: Recovered circular order alignment (2*theta vs aligned mapped phi)
    circ_key = (
        "circular_geo"
        if ori_hue_gw["circular_geo"]["circular_coherence"]
        >= ori_hue_gw["circular_euc"]["circular_coherence"]
        else "circular_euc"
    )
    circ = ori_hue_gw[circ_key]
    src_deg = np.rad2deg(circ["source_angles"])
    aligned_deg = np.rad2deg(circ["mapped_angles_aligned"])

    axes[1].scatter(src_deg, aligned_deg, c=src_deg, cmap="hsv", s=22, alpha=0.85)
    axes[1].plot([0, 360], [0, 360], "k--", alpha=0.45, linewidth=1.2, label="Ideal 1:1")
    axes[1].set_xlim(0, 360)
    axes[1].set_ylim(0, 360)
    axes[1].set_xlabel("Orientation angle 2*theta (deg)")
    axes[1].set_ylabel("Aligned GW-transported Hue phi (deg)")
    mode_label = "Geodesic" if circ_key == "circular_geo" else "Euclidean"
    axes[1].set_title(
        f"Unpaired Circular Alignment ({mode_label} GW)\n"
        f"R_circ={circ['circular_coherence']:.3f} | circ_corr={circ['circular_corr']:.3f} | "
        f"flip={circ['optimal_sign']:+d}"
    )
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_stimuli(
    dataset: Dict[str, Any],
    out_path: Path,
    n_show: int = 8,
) -> None:
    """Save a quick grid of sample synthetic images so the stimuli can be inspected."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        if i >= n_show:
            ax.axis("off")
            continue
        ax.imshow(dataset["images"][i])
        theta_deg = np.rad2deg(dataset["orientation"][i])
        hue_deg = np.rad2deg(dataset["hue"][i])
        freq = dataset["frequency"][i]
        shp = SHAPE_NAMES[int(dataset["shape"][i])]
        n_fg = int(dataset["fg_masks"][i].sum())
        ax.set_title(
            f"{shp} | ori={theta_deg:.0f}° | hue={hue_deg:.0f}°\n"
            f"freq={freq:.1f} | fg_patches={n_fg}/256",
            fontsize=8.5,
        )
        ax.axis("off")
    fig.suptitle("Phase 1B Sample Synthetic Vision Stimuli (224x224)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_phase1b(
    output_dir: Path,
    epochs: int = 160,
    train_all_patches: bool = False,
    extract_only: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute Phase 1B end-to-end on frozen DINOv2-base layer 8."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"

    print("\n" + "=" * 72)
    print("PHASE 1B: FROZEN DINOV2-BASE LAYER 8 PROOF-OF-CONCEPT")
    print("=" * 72)

    # Step 1: Synthetic vision stimuli (1,000 RGB images, 224x224)
    print("\n[Step 1] Generating 1,000 synthetic vision stimuli...")
    dataset = generate_synthetic_vision_dataset(n_images=1000, seed=seed)
    fg_masks = dataset["fg_masks"]  # (1000, 256)
    plot_sample_stimuli(dataset, output_dir / "phase1b_sample_stimuli.png")
    print(
        f"  Generated {len(dataset['images'])} images | "
        f"foreground patches: {int(fg_masks.sum())} / {fg_masks.size} "
        f"({100.0 * fg_masks.mean():.1f}%)"
    )

    # Step 2: Frozen DINOv2-base layer 8 activation extraction + dataset normalization
    print("\n[Step 2] Extracting / loading DINOv2-base layer 8 activations...")
    acts_bundle = extract_or_load_dinov2_activations(
        images=dataset["images"],
        fg_masks=fg_masks,
        cache_dir=cache_dir,
        layer_idx=8,
        batch_size=8,
        return_all_patches=train_all_patches,
    )
    if extract_only:
        print(f"  [--extract-only] Cached DINOv2 activations cleanly in {acts_bundle['cache_dir']}.")
        return {"cache_dir": str(acts_bundle["cache_dir"])}

    # Release PIL images immediately to keep peak RAM minimal during BSF training
    del dataset["images"]

    fg_acts = acts_bundle["fg_norm_acts"]  # (N_fg, 768)
    n_imgs, n_patches = fg_masks.shape
    d_model = fg_acts.shape[-1]
    fg_flat_mask = fg_masks.reshape(-1)

    # Step 3: Train 3D GrassmannianBSF on cached patch activations
    # By default we train on foreground patches so all 192 blocks focus on the
    # visual stimuli rather than spending ~75% of capacity on blank background.
    if train_all_patches and acts_bundle["all_norm_acts"] is not None:
        train_acts = acts_bundle["all_norm_acts"].reshape(n_imgs * n_patches, d_model)
    else:
        train_acts = fg_acts
    subset_label = "all patches" if train_all_patches else "foreground patches"
    ckpt_name = f"bsf_dinov2_l8_g192_{'all' if train_all_patches else 'fg'}_ep{epochs}.pt"
    print(
        f"\n[Step 3] Training GrassmannianBSF (d={d_model}, G=192, b=3, l0=6, "
        f"epochs={epochs}, N={len(train_acts)} {subset_label})..."
    )
    model, bsf_metrics = train_bsf(
        activations=train_acts,
        n_groups=192,
        group_size=3,
        l0=6,
        epochs=epochs,
        batch_size=2048,
        lr=3e-3,
        resample_dead=True,
        checkpoint_path=cache_dir / ckpt_name,
        seed=seed,
        verbose=True,
    )
    print(
        f"  BSF done: R^2={bsf_metrics['r2']:.4f} | "
        f"dead={bsf_metrics['dead_blocks']}/192 | "
        f"max_ortho_err={bsf_metrics['max_ortho_error']:.2e}"
    )

    patch_img_ids = np.repeat(np.arange(n_imgs, dtype=np.int32), n_patches)[fg_flat_mask]
    fg_labels = {
        "orientation": np.repeat(dataset["orientation"], n_patches)[fg_flat_mask],
        "hue": np.repeat(dataset["hue"], n_patches)[fg_flat_mask],
        "frequency": np.repeat(dataset["frequency"], n_patches)[fg_flat_mask],
        "shape": np.repeat(dataset["shape"], n_patches)[fg_flat_mask],
    }

    print(f"\n[Step 4] Encoding {len(fg_acts)} foreground patches & running TDA filter...")
    enc_fg = encode_blocks(model, fg_acts, batch_size=2048)

    tda_results = score_all_blocks(
        z_codes=enc_fg["z"],
        active_mask=enc_fg["active_mask"],
        min_active=150,
        image_ids=patch_img_ids,
        min_images=30,
        vision_labels=fg_labels,
        n_fps=200,
        n_null=15,
        seed=seed,
        verbose=True,
    )

    # Build top-15 leaderboard JSON
    def _clean_row(rank: int, r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "rank": rank,
            "block_id": int(r["block_id"]),
            "n_active": int(r["n_active"]),
            "n_images": int(r["n_images"]),
            "orient_r2": round(float(r["orient_r2"]), 4),
            "hue_r2": round(float(r["hue_r2"]), 4),
            "freq_r2": round(float(r["freq_r2"]), 4),
            "shape_acc": round(float(r["shape_acc"]), 4),
            "stable_rank": round(float(r["stable_rank"]), 3),
            "h1_l1": round(float(r["h1_l1"]), 4),
            "h1_l2": round(float(r["h1_l2"]), 4),
            "null_h1_mean": round(float(r["null_h1_mean"]), 4),
            "null_h1_std": round(float(r["null_h1_std"]), 4),
            "h1_z": round(float(r["h1_z"]), 3),
            "d1/b1": round(float(r["d1_over_b1"]), 3),
            "h2_l1": round(float(r["h2_l1"]), 4),
        }

    leaderboard_top15 = [_clean_row(i + 1, r) for i, r in enumerate(tda_results[:15])]
    all_scored_summary = [_clean_row(i + 1, r) for i, r in enumerate(tda_results)]

    print("\nPhase 1B Top-15 Blocks Ranked by Null-Calibrated Z_H1:")
    print(
        f"{'Rk':>3} {'Blk':>4} {'N_fg':>6} {'OriR2':>6} {'HueR2':>6} "
        f"{'FrqR2':>6} {'ShpAc':>6} {'SRank':>5} {'H1_L1':>6} {'Null':>6} {'Z_H1':>6} {'d1/b1':>6}"
    )
    for row in leaderboard_top15:
        print(
            f"{row['rank']:3d} {row['block_id']:4d} {row['n_active']:6d} "
            f"{row['orient_r2']:6.3f} {row['hue_r2']:6.3f} {row['freq_r2']:6.3f} "
            f"{row['shape_acc']:6.3f} {row['stable_rank']:5.2f} "
            f"{row['h1_l1']:6.3f} {row['null_h1_mean']:6.3f} "
            f"{row['h1_z']:6.2f} {row['d1/b1']:6.2f}"
        )

    # Identify best orientation, hue, frequency, and shape blocks among scored blocks
    best_ori = max(tda_results, key=lambda r: r["orient_r2"] if np.isfinite(r["orient_r2"]) else -999.0)
    best_hue = max(tda_results, key=lambda r: r["hue_r2"] if np.isfinite(r["hue_r2"]) else -999.0)
    best_freq = max(tda_results, key=lambda r: r["freq_r2"] if np.isfinite(r["freq_r2"]) else -999.0)
    best_shape = max(tda_results, key=lambda r: r["shape_acc"] if np.isfinite(r["shape_acc"]) else -999.0)

    # Ensure best_ori and best_hue are distinct if possible (pick 2nd best hue if collided)
    if best_hue["block_id"] == best_ori["block_id"] and len(tda_results) > 1:
        others = [r for r in tda_results if r["block_id"] != best_ori["block_id"]]
        best_hue = max(others, key=lambda r: r["hue_r2"] if np.isfinite(r["hue_r2"]) else -999.0)

    print("\nBest Diagnostic Blocks Found:")
    print(f"  Orientation : block {best_ori['block_id']} (orient_r2={best_ori['orient_r2']:.3f}, Z_H1={best_ori['h1_z']:.2f})")
    print(f"  Hue         : block {best_hue['block_id']} (hue_r2={best_hue['hue_r2']:.3f}, Z_H1={best_hue['h1_z']:.2f})")
    print(f"  Frequency   : block {best_freq['block_id']} (freq_r2={best_freq['freq_r2']:.3f}, Z_H1={best_freq['h1_z']:.2f})")
    print(f"  Shape       : block {best_shape['block_id']} (shape_acc={best_shape['shape_acc']:.3f}, Z_H1={best_shape['h1_z']:.2f})")

    # Save leaderboard JSON and top-6 3D plot
    leaderboard_payload = {
        "bsf_metrics": bsf_metrics,
        "n_eligible_blocks": len(tda_results),
        "best_factor_blocks": {
            "orientation": _clean_row(tda_results.index(best_ori) + 1, best_ori),
            "hue": _clean_row(tda_results.index(best_hue) + 1, best_hue),
            "frequency": _clean_row(tda_results.index(best_freq) + 1, best_freq),
            "shape": _clean_row(tda_results.index(best_shape) + 1, best_shape),
        },
        "top_15_by_h1_z": leaderboard_top15,
        "all_scored_blocks": all_scored_summary,
    }
    lb_path = output_dir / "gate1b_dinov2_leaderboard.json"
    with open(lb_path, "w", encoding="utf-8") as f:
        json.dump(leaderboard_payload, f, indent=2)

    top6_plot_path = output_dir / "gate1b_top_blocks_3d.png"
    plot_top_dinov2_blocks(tda_results[:6], fg_labels, top6_plot_path)

    # Step 5: Unpaired Multi-Start Gromov-Wasserstein
    print("\n[Step 5] Running Unpaired Multi-Start Gromov-Wasserstein (10 restarts)...")
    ori_pts = best_ori["pts_norm"]
    hue_pts = best_hue["pts_norm"]
    freq_pts = best_freq["pts_norm"]
    shape_pts = best_shape["pts_norm"]
    null_pts = best_ori["sample_null_cloud"]

    # Ground-truth periodic angles on [0, 2*pi) for post-hoc evaluation only
    ori_angles = 2.0 * fg_labels["orientation"][best_ori["dataset_indices"]]
    hue_angles = fg_labels["hue"][best_hue["dataset_indices"]]

    ori_vs_hue = compare_clouds_gw(
        ori_pts,
        hue_pts,
        n_restarts=10,
        knn_k=10,
        seed=seed + 101,
        angles1=ori_angles,
        angles2=hue_angles,
    )
    ori_vs_freq = compare_clouds_gw(ori_pts, freq_pts, n_restarts=10, knn_k=10, seed=seed + 102)
    ori_vs_shape = compare_clouds_gw(ori_pts, shape_pts, n_restarts=10, knn_k=10, seed=seed + 103)
    ori_vs_null = compare_clouds_gw(ori_pts, null_pts, n_restarts=10, knn_k=10, seed=seed + 104)
    hue_vs_freq = compare_clouds_gw(hue_pts, freq_pts, n_restarts=10, knn_k=10, seed=seed + 105)
    hue_vs_shape = compare_clouds_gw(hue_pts, shape_pts, n_restarts=10, knn_k=10, seed=seed + 106)
    hue_vs_null = compare_clouds_gw(hue_pts, best_hue["sample_null_cloud"], n_restarts=10, knn_k=10, seed=seed + 107)

    gw_pairs: Dict[str, Dict[str, Any]] = {
        "Orient vs Hue (S1-S1)": {
            "euc_gw_dist": round(ori_vs_hue["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(ori_vs_hue["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(ori_vs_hue["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(ori_vs_hue["geo_gw_sqrt"], 5),
            "circular_coherence_euc": round(ori_vs_hue["circular_euc"]["circular_coherence"], 4),
            "circular_corr_euc": round(ori_vs_hue["circular_euc"]["circular_corr"], 4),
            "circular_coherence_geo": round(ori_vs_hue["circular_geo"]["circular_coherence"], 4),
            "circular_corr_geo": round(ori_vs_hue["circular_geo"]["circular_corr"], 4),
        },
        "Orient vs Freq": {
            "euc_gw_dist": round(ori_vs_freq["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(ori_vs_freq["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(ori_vs_freq["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(ori_vs_freq["geo_gw_sqrt"], 5),
        },
        "Orient vs Shape": {
            "euc_gw_dist": round(ori_vs_shape["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(ori_vs_shape["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(ori_vs_shape["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(ori_vs_shape["geo_gw_sqrt"], 5),
        },
        "Orient vs Null": {
            "euc_gw_dist": round(ori_vs_null["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(ori_vs_null["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(ori_vs_null["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(ori_vs_null["geo_gw_sqrt"], 5),
        },
        "Hue vs Freq": {
            "euc_gw_dist": round(hue_vs_freq["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(hue_vs_freq["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(hue_vs_freq["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(hue_vs_freq["geo_gw_sqrt"], 5),
        },
        "Hue vs Shape": {
            "euc_gw_dist": round(hue_vs_shape["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(hue_vs_shape["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(hue_vs_shape["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(hue_vs_shape["geo_gw_sqrt"], 5),
        },
        "Hue vs Null": {
            "euc_gw_dist": round(hue_vs_null["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(hue_vs_null["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(hue_vs_null["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(hue_vs_null["geo_gw_sqrt"], 5),
        },
    }

    for label, vals in gw_pairs.items():
        extra = ""
        if "circular_coherence_euc" in vals:
            extra = (
                f" | R_circ(euc)={vals['circular_coherence_euc']:.3f}, "
                f"R_circ(geo)={vals['circular_coherence_geo']:.3f}"
            )
        print(
            f"  {label:<22} | Euc GW={vals['euc_gw_dist']:.5f} | "
            f"Geo GW={vals['geo_gw_dist']:.5f}{extra}"
        )

    # Check Phase 1B PoC criteria transparently (never fudge thresholds)
    top5 = tda_results[:5]
    top5_has_strong_cyclic = any(
        (r["orient_r2"] > 0.6 or r["hue_r2"] > 0.6) and r["h1_z"] > 3.0
        for r in top5
    )
    ori_hue_euc = gw_pairs["Orient vs Hue (S1-S1)"]["euc_gw_dist"]
    ori_hue_geo = gw_pairs["Orient vs Hue (S1-S1)"]["geo_gw_dist"]
    ctrl_keys = [k for k in gw_pairs if k != "Orient vs Hue (S1-S1)"]
    min_ctrl_euc = min(gw_pairs[k]["euc_gw_dist"] for k in ctrl_keys)
    min_ctrl_geo = min(gw_pairs[k]["geo_gw_dist"] for k in ctrl_keys)

    best_circ_r = max(
        ori_vs_hue["circular_euc"]["circular_coherence"],
        ori_vs_hue["circular_geo"]["circular_coherence"],
    )

    gate1b_checks = {
        "cyclic_block_r2_gt_0.6_in_top5_with_z_gt_3": bool(top5_has_strong_cyclic),
        "orient_block_r2_gt_0.6": bool(best_ori["orient_r2"] > 0.6),
        "hue_block_r2_gt_0.6": bool(best_hue["hue_r2"] > 0.6),
        "gw_cyclic_lower_than_all_controls_euc": bool(ori_hue_euc < min_ctrl_euc),
        "gw_cyclic_lower_than_all_controls_geo": bool(ori_hue_geo < min_ctrl_geo),
        "circular_coherence_gt_0.5": bool(best_circ_r > 0.5),
    }

    gw_payload = {
        "blocks_used": {
            "orientation_block": int(best_ori["block_id"]),
            "hue_block": int(best_hue["block_id"]),
            "frequency_block": int(best_freq["block_id"]),
            "shape_block": int(best_shape["block_id"]),
        },
        "gw_comparisons": gw_pairs,
        "gate1b_checks": gate1b_checks,
        "gate1b_passed": bool(
            gate1b_checks["cyclic_block_r2_gt_0.6_in_top5_with_z_gt_3"]
            and (
                gate1b_checks["gw_cyclic_lower_than_all_controls_euc"]
                or gate1b_checks["gw_cyclic_lower_than_all_controls_geo"]
            )
            and gate1b_checks["circular_coherence_gt_0.5"]
        ),
    }

    gw_json_path = output_dir / "gate1b_gw_matrix.json"
    with open(gw_json_path, "w", encoding="utf-8") as f:
        json.dump(gw_payload, f, indent=2)

    gw_plot_path = output_dir / "gate1b_gw_coupling.png"
    plot_gw_results(gw_pairs, ori_vs_hue, gw_plot_path)

    status = "PASSED" if gw_payload["gate1b_passed"] else "NEEDS INSPECTION"
    print(f"\n>>> PHASE 1B STATUS: {status} <<<")
    for k, v in gate1b_checks.items():
        print(f"    - {k}: {v}")
    print(f"Saved: {lb_path}")
    print(f"Saved: {top6_plot_path}")
    print(f"Saved: {gw_json_path}")
    print(f"Saved: {gw_plot_path}")
    return gw_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 BSF + PH + GW Proof-of-Concept.")
    parser.add_argument("--phase1a-only", action="store_true", help="Run only Phase 1A toy check.")
    parser.add_argument("--skip-1a", action="store_true", help="Skip Phase 1A (only after Gate 1A passed).")
    parser.add_argument("--epochs-1a", type=int, default=80, help="BSF training epochs for Phase 1A.")
    parser.add_argument("--epochs-1b", type=int, default=160, help="BSF training epochs for Phase 1B.")
    parser.add_argument(
        "--train-all-patches",
        action="store_true",
        help="Train BSF on all 256k patches instead of foreground patches only.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract and cache DINOv2 layer 8 activations, then exit.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    args = parser.parse_args()

    t0 = time.time()
    output_dir = Path(__file__).resolve().parent / "outputs"

    if not args.skip_1a:
        report_1a = run_phase1a(output_dir=output_dir, seed=args.seed, epochs=args.epochs_1a)
        if not report_1a["gate_1a_passed"]:
            print("\nStopping: Gate 1A did not pass. Inspect outputs/gate1a_toy_report.json.")
            return
        if args.phase1a_only:
            print(f"\nFinished Phase 1A in {time.time() - t0:.1f}s.")
            return

    run_phase1b(
        output_dir=output_dir,
        epochs=args.epochs_1b,
        train_all_patches=args.train_all_patches,
        extract_only=args.extract_only,
        seed=args.seed,
    )
    print(f"\nTotal Phase 1 runtime: {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
