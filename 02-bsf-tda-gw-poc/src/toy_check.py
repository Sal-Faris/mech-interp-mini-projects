"""Phase 1A: 30-second pure-math sanity check on superposed 3D manifolds.

Verifies the full BSF -> TDA (with radial-shell null) -> Multi-Start GW pipeline
on 15,000 synthetic vectors in R^64 generated as 2-sparse sums of 6 known 3D
manifolds embedded via random orthonormal frames:

    1. circle_sym  : unit circle S^1 in R^3
    2. circle_warp : mildly elliptical / warped S^1 in R^3
    3. arc_open    : open 210-degree curved arc (tests closed vs open curve)
    4. line_1d     : bounded 1D line segment
    5. blobs_4     : 4 well-separated discrete Gaussian clusters
    6. disk_2d     : filled 2D Gaussian disk (tests radial-shell null vs Top-K hole)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bsf_train import encode_blocks, train_bsf
from src.gw_eval import compare_clouds_gw
from src.tda_filter import score_all_blocks


MANIFOLD_NAMES = [
    "circle_sym",
    "circle_warp",
    "arc_open",
    "line_1d",
    "blobs_4",
    "disk_2d",
]


def sample_manifold_3d(
    name: str,
    n: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `n` points in R^3 from a named ground-truth manifold.

    Returns:
        pts: (n, 3) float32 points with RMS norm close to 1.0.
        param: (n,) latent parameter (angle, position, cluster id, or radius)
               used purely for coloring plots and post-hoc verification.
    """
    noise = rng.normal(0.0, 0.03, size=(n, 3))

    if name == "circle_sym":
        t = rng.uniform(0.0, 2.0 * np.pi, size=n)
        pts = np.column_stack([np.cos(t), np.sin(t), np.zeros(n)]) + noise
        param = t

    elif name == "circle_warp":
        t = rng.uniform(0.0, 2.0 * np.pi, size=n)
        pts = np.column_stack([
            1.20 * np.cos(t),
            0.82 * np.sin(t),
            0.18 * np.sin(2.0 * t),
        ])
        pts = pts / np.sqrt(np.mean(np.sum(pts ** 2, axis=1))) + noise
        param = t

    elif name == "arc_open":
        # Open 210-degree curved arc on the unit circle (150-degree open gap)
        t = rng.uniform(0.0, np.deg2rad(210.0), size=n)
        pts = np.column_stack([np.cos(t), np.sin(t), np.zeros(n)]) + noise
        param = t

    elif name == "line_1d":
        t = rng.uniform(-1.0, 1.0, size=n)
        # Scale so RMS norm = 1.0 (std of Uniform[-1, 1] is 1/sqrt(3))
        pts = np.column_stack([t * np.sqrt(3.0), np.zeros(n), np.zeros(n)]) + noise
        param = t

    elif name == "blobs_4":
        # Regular tetrahedron vertices at unit radius
        centers = np.array([
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ], dtype=np.float64) / np.sqrt(3.0)
        labels = rng.integers(0, 4, size=n)
        pts = centers[labels] + rng.normal(0.0, 0.09, size=(n, 3))
        param = labels.astype(np.float64)

    elif name == "disk_2d":
        # Filled 2D Gaussian disk with RMS norm = 1.0 (Top-K can punch a center hole)
        xy = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n, 2))
        pts = np.column_stack([xy, rng.normal(0.0, 0.03, size=n)])
        param = np.linalg.norm(xy, axis=1)

    else:
        raise ValueError(f"Unknown manifold: {name}")

    return pts.astype(np.float32), param.astype(np.float32)


def generate_superposed_toy_dataset(
    n_samples: int = 15000,
    d_ambient: int = 64,
    n_active_per_sample: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate sparse superpositions of 6 random-frame 3D manifolds in R^64."""
    rng = np.random.default_rng(seed)
    n_manifolds = len(MANIFOLD_NAMES)

    # Create 6 independent random orthonormal frames U_k in R^(3 x 64)
    frames = np.zeros((n_manifolds, 3, d_ambient), dtype=np.float32)
    for k in range(n_manifolds):
        mat = rng.normal(0.0, 1.0, size=(d_ambient, 3))
        q, _ = np.linalg.qr(mat)
        frames[k] = q.T.astype(np.float32)

    x_total = rng.normal(0.0, 0.015, size=(n_samples, d_ambient)).astype(np.float32)
    factor_active = np.zeros((n_samples, n_manifolds), dtype=bool)
    factor_params = np.zeros((n_samples, n_manifolds), dtype=np.float32)
    factor_ambient_samples: Dict[str, np.ndarray] = {}

    # Choose exactly 2 distinct manifolds per sample
    for i in range(n_samples):
        chosen = rng.choice(n_manifolds, size=n_active_per_sample, replace=False)
        factor_active[i, chosen] = True

    for k, name in enumerate(MANIFOLD_NAMES):
        active_idx = np.flatnonzero(factor_active[:, k])
        pts_3d, param = sample_manifold_3d(name, len(active_idx), rng)
        embedded = pts_3d @ frames[k]  # (n_k, 64)
        x_total[active_idx] += embedded
        factor_params[active_idx, k] = param
        # Keep a clean sample of embedded vectors to measure exact subspace capture
        factor_ambient_samples[name] = embedded[:1000]

    # Center the dataset (mean zero, matching BSF assumptions)
    x_total = x_total - x_total.mean(axis=0, keepdims=True)

    return {
        "x": x_total,
        "frames": frames,
        "factor_active": factor_active,
        "factor_params": factor_params,
        "factor_ambient_samples": factor_ambient_samples,
    }


def match_blocks_to_manifolds(
    decoder_np: np.ndarray,
    factor_ambient_samples: Dict[str, np.ndarray],
    eligible_blocks: List[int] | None = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, int]]:
    """Identify which ground-truth manifold each learned block captured.

    Uses the fraction of manifold variance captured by projection onto block D_g:
        capture(g, k) = E[||X_k @ D_g^T||^2] / E[||X_k||^2]  in [0, 1].
    Works uniformly for 1D, 2D, and 3D manifolds.
    """
    n_groups = decoder_np.shape[0]
    capture_matrix = np.zeros((n_groups, len(MANIFOLD_NAMES)), dtype=np.float64)

    for k, name in enumerate(MANIFOLD_NAMES):
        xk = factor_ambient_samples[name]  # (M, d)
        total_energy = float(np.mean(np.sum(xk ** 2, axis=1)))
        for g in range(n_groups):
            proj = xk @ decoder_np[g].T  # (M, 3)
            proj_energy = float(np.mean(np.sum(proj ** 2, axis=1)))
            capture_matrix[g, k] = proj_energy / max(total_energy, 1e-12)

    block_matches: Dict[int, Dict[str, Any]] = {}
    for g in range(n_groups):
        best_k = int(np.argmax(capture_matrix[g]))
        best_cap = float(capture_matrix[g, best_k])
        block_matches[g] = {
            "matched_manifold": MANIFOLD_NAMES[best_k] if best_cap >= 0.45 else "noise/unmatched",
            "capture_score": best_cap,
            "all_captures": {
                MANIFOLD_NAMES[k]: round(float(capture_matrix[g, k]), 4)
                for k in range(len(MANIFOLD_NAMES))
            },
        }

    # Best active/eligible block per ground-truth manifold
    candidates = eligible_blocks if eligible_blocks else list(range(n_groups))
    best_block_for_manifold: Dict[str, int] = {}
    for k, name in enumerate(MANIFOLD_NAMES):
        best_block_for_manifold[name] = max(candidates, key=lambda g: capture_matrix[g, k])

    return block_matches, best_block_for_manifold


def plot_toy_clouds(
    tda_by_block: Dict[int, Dict[str, Any]],
    best_block_for_manifold: Dict[str, int],
    factor_params: np.ndarray,
    out_path: Path,
) -> None:
    """Save 3D scatter plots of the 6 recovered ground-truth manifold blocks."""
    fig = plt.figure(figsize=(15, 9))
    for idx, name in enumerate(MANIFOLD_NAMES):
        ax = fig.add_subplot(2, 3, idx + 1, projection="3d")
        g = best_block_for_manifold[name]
        entry = tda_by_block.get(g)
        if entry is None:
            ax.set_title(f"{name} (block {g}: inactive)")
            continue

        pts = entry["pts_norm"]
        ds_idx = entry["dataset_indices"]
        colors = factor_params[ds_idx, idx]
        cmap = "hsv" if "circle" in name else ("tab10" if name == "blobs_4" else "viridis")

        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, cmap=cmap, s=16, alpha=0.85)
        ax.set_title(
            f"{name} (block {g})\n"
            f"Z_H1={entry['h1_z']:.2f} | L1={entry['h1_l1']:.3f} | null={entry['null_h1_mean']:.3f}",
            fontsize=10,
        )
        ax.set_xlabel("u1", fontsize=8)
        ax.set_ylabel("u2", fontsize=8)
        ax.set_zlabel("u3", fontsize=8)

    fig.suptitle("Phase 1A: Recovered 3D BSF Subspaces & Null-Calibrated H1 Scores", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_phase1a(
    output_dir: Path,
    seed: int = 42,
    epochs: int = 80,
) -> Dict[str, Any]:
    """Execute Phase 1A end-to-end, save outputs, and return Gate 1A verdict."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 72)
    print("PHASE 1A: PURE MATH SANITY CHECK (6 SUPERPOSED 3D MANIFOLDS IN R^64)")
    print("=" * 72)

    # 1. Generate synthetic superposed vectors
    data = generate_superposed_toy_dataset(n_samples=15000, d_ambient=64, seed=seed)
    print(f"Generated dataset: x shape={data['x'].shape}, 2 active factors/sample.")

    # 2. Train 3D GrassmannianBSF (n_groups=16, group_size=3, l0=2)
    model, bsf_metrics = train_bsf(
        data["x"],
        n_groups=16,
        group_size=3,
        l0=2,
        epochs=epochs,
        batch_size=512,
        lr=5e-3,
        seed=seed,
        verbose=True,
    )
    print(
        f"BSF summary: R^2={bsf_metrics['r2']:.4f}, "
        f"dead={bsf_metrics['dead_blocks']}/16, "
        f"ortho_err={bsf_metrics['max_ortho_error']:.2e}"
    )

    # 3. Encode and score active blocks with TDA + radial-shell null
    enc = encode_blocks(model, data["x"])
    tda_results = score_all_blocks(
        z_codes=enc["z"],
        active_mask=enc["active_mask"],
        min_active=150,
        n_fps=200,
        n_null=15,
        seed=seed,
        verbose=True,
    )

    decoder_np = model.decoder.detach().cpu().numpy()
    eligible_ids = [r["block_id"] for r in tda_results]
    block_matches, best_block_for_manifold = match_blocks_to_manifolds(
        decoder_np, data["factor_ambient_samples"], eligible_blocks=eligible_ids
    )
    tda_by_block = {r["block_id"]: r for r in tda_results}

    # Build clean leaderboard table
    leaderboard: List[Dict[str, Any]] = []
    for rank, r in enumerate(tda_results, start=1):
        g = r["block_id"]
        match = block_matches[g]
        leaderboard.append({
            "rank": rank,
            "block_id": g,
            "matched_manifold": match["matched_manifold"],
            "capture_score": round(match["capture_score"], 4),
            "n_active": r["n_active"],
            "stable_rank": round(r["stable_rank"], 3),
            "h1_l1": round(r["h1_l1"], 4),
            "null_h1_mean": round(r["null_h1_mean"], 4),
            "null_h1_std": round(r["null_h1_std"], 4),
            "h1_z": round(r["h1_z"], 3),
            "d1_over_b1": round(r["d1_over_b1"], 3),
            "h2_l1": round(r["h2_l1"], 4),
        })

    print("\nPhase 1A TDA Leaderboard (ranked by null-calibrated Z_H1):")
    print(
        f"{'Rank':>4} {'Blk':>4} {'Manifold':<16} {'Cap':>6} "
        f"{'SRank':>6} {'H1_L1':>7} {'Null':>7} {'Z_H1':>7} {'d1/b1':>7}"
    )
    for row in leaderboard[:10]:
        print(
            f"{row['rank']:4d} {row['block_id']:4d} {row['matched_manifold']:<16} "
            f"{row['capture_score']:6.3f} {row['stable_rank']:6.2f} "
            f"{row['h1_l1']:7.4f} {row['null_h1_mean']:7.4f} "
            f"{row['h1_z']:7.2f} {row['d1_over_b1']:7.2f}"
        )

    # 4. Multi-start GW comparison between recovered circle_sym and all others
    ref_block = best_block_for_manifold["circle_sym"]
    ref_entry = tda_by_block[ref_block]
    ref_angles = data["factor_params"][ref_entry["dataset_indices"], 0]

    gw_summary: Dict[str, Any] = {}
    print("\nPhase 1A Multi-Start GW Distances vs recovered circle_sym:")
    for target_name in ["circle_warp", "arc_open", "line_1d", "blobs_4", "disk_2d"]:
        tgt_block = best_block_for_manifold[target_name]
        tgt_entry = tda_by_block.get(tgt_block)
        if tgt_entry is None:
            continue

        tgt_angles = None
        if target_name == "circle_warp":
            tgt_angles = data["factor_params"][tgt_entry["dataset_indices"], 1]

        gw = compare_clouds_gw(
            ref_entry["pts_norm"],
            tgt_entry["pts_norm"],
            n_restarts=10,
            knn_k=10,
            seed=seed + tgt_block,
            angles1=ref_angles if tgt_angles is not None else None,
            angles2=tgt_angles,
        )
        entry_summary: Dict[str, Any] = {
            "source_block": int(ref_block),
            "target_block": int(tgt_block),
            "euc_gw_dist": round(gw["euc_gw_dist"], 6),
            "euc_gw_sqrt": round(gw["euc_gw_sqrt"], 5),
            "geo_gw_dist": round(gw["geo_gw_dist"], 6),
            "geo_gw_sqrt": round(gw["geo_gw_sqrt"], 5),
        }
        if "circular_euc" in gw:
            entry_summary["circular_coherence_euc"] = round(
                gw["circular_euc"]["circular_coherence"], 4
            )
            entry_summary["circular_coherence_geo"] = round(
                gw["circular_geo"]["circular_coherence"], 4
            )
        gw_summary[f"circle_sym_vs_{target_name}"] = entry_summary
        extra = (
            f" | circ_R(euc)={entry_summary['circular_coherence_euc']:.3f}, "
            f"circ_R(geo)={entry_summary['circular_coherence_geo']:.3f}"
            if "circular_coherence_euc" in entry_summary
            else ""
        )
        print(
            f"  circle_sym vs {target_name:<12} | "
            f"Euc GW={entry_summary['euc_gw_dist']:.5f} | "
            f"Geo GW={entry_summary['geo_gw_dist']:.5f}{extra}"
        )

    # 5. Evaluate Gate 1A strictly (no threshold fudging)
    top2_manifolds = {row["matched_manifold"] for row in leaderboard[:2]}
    top2_z_ok = len(leaderboard) >= 2 and all(row["h1_z"] > 3.0 for row in leaderboard[:2])
    top2_are_circles = top2_manifolds == {"circle_sym", "circle_warp"}

    non_loops = {"disk_2d", "line_1d", "blobs_4", "arc_open"}
    non_loop_max_z = max(
        (row["h1_z"] for row in leaderboard if row["matched_manifold"] in non_loops),
        default=0.0,
    )
    non_loops_below_circles = (
        len(leaderboard) >= 2 and non_loop_max_z < min(leaderboard[0]["h1_z"], leaderboard[1]["h1_z"])
    )

    gw_cw = gw_summary["circle_sym_vs_circle_warp"]
    gw_line = gw_summary["circle_sym_vs_line_1d"]
    gw_blobs = gw_summary["circle_sym_vs_blobs_4"]
    gw_separates_euc = (
        gw_cw["euc_gw_dist"] < 0.5 * gw_line["euc_gw_dist"]
        and gw_cw["euc_gw_dist"] < 0.5 * gw_blobs["euc_gw_dist"]
    )
    gw_separates_geo = (
        gw_cw["geo_gw_dist"] < 0.5 * gw_line["geo_gw_dist"]
        and gw_cw["geo_gw_dist"] < 0.5 * gw_blobs["geo_gw_dist"]
    )

    gate_checks = {
        "top2_are_circle_sym_and_circle_warp": bool(top2_are_circles),
        "top2_h1_z_gt_3": bool(top2_z_ok),
        "non_loops_do_not_falsely_trigger": bool(non_loops_below_circles and non_loop_max_z < 3.0),
        "gw_circle_warp_sharply_lower_euc": bool(gw_separates_euc),
        "gw_circle_warp_sharply_lower_geo": bool(gw_separates_geo),
    }
    gate_passed = all([
        gate_checks["top2_are_circle_sym_and_circle_warp"],
        gate_checks["top2_h1_z_gt_3"],
        gate_checks["non_loops_do_not_falsely_trigger"],
        gate_checks["gw_circle_warp_sharply_lower_euc"] or gate_checks["gw_circle_warp_sharply_lower_geo"],
    ])

    report = {
        "gate_1a_passed": gate_passed,
        "gate_checks": gate_checks,
        "bsf_metrics": bsf_metrics,
        "best_block_for_manifold": best_block_for_manifold,
        "leaderboard": leaderboard,
        "gw_comparisons": gw_summary,
    }

    report_path = output_dir / "gate1a_toy_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_path = output_dir / "gate1a_toy_clouds.png"
    plot_toy_clouds(tda_by_block, best_block_for_manifold, data["factor_params"], plot_path)

    status = "PASSED" if gate_passed else "FAILED"
    print(f"\n>>> GATE 1A: {status} <<<")
    for k, v in gate_checks.items():
        print(f"    - {k}: {v}")
    print(f"Saved: {report_path}")
    print(f"Saved: {plot_path}")
    return report


if __name__ == "__main__":
    run_phase1a(Path("outputs"))
