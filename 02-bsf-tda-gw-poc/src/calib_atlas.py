"""Step 0 Calibration Benchmark: Test the 5-metric geometric scanner on 10 known shapes.

Generates 22,000 vectors in R^64 as 2-sparse sums of 10 ground-truth manifolds
embedded via random orthonormal 3D frames:

    1. line_1d          -> expected: Linear Slider
    2. arc_open         -> expected: Curved Arc           (220-deg bent open curve)
    3. star_3arm        -> expected: Branching / Starburst (3-arm Y-shape)
    4. helix_3d         -> expected: Helix / 3D Curve     (1.6-turn 3D spiral)
    5. circle_sym       -> expected: Closed Ring (S1)     (unit circle)
    6. sheet_2d         -> expected: 2D Sheet / Disk      (uniform bounded 2D square)
    7. blobs_4          -> expected: Discrete Clusters    (4 separated Gaussian islands)
    8. packed_3x1d_lrh  -> expected: Packed Linear (LRH)  (3 independent sparse ReLU axes)
    9. disk_topk_trap   -> expected: Unstructured / Null-Matched (2D Gaussian blob)
   10. gaussian_3d_blob -> expected: Unstructured / Null-Matched (3D Gaussian blob)

Trains a 3D GrassmannianBSF (`n_groups=20, group_size=3, l0=2`) on GPU, runs
`src/geom_scanner.py` blindly on every active block, and verifies whether every
metric earns its keep before we trust it on real Vision Transformers!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bsf_train import encode_blocks, train_bsf
from src.geom_scanner import scan_all_blocks


CALIB_SHAPES: List[Tuple[str, str]] = [
    ("line_1d", "Linear Slider"),
    ("arc_open", "Curved Arc"),
    ("star_3arm", "Branching / Starburst"),
    ("helix_3d", "Helix / 3D Curve"),
    ("circle_sym", "Closed Ring (S1)"),
    ("sheet_2d", "2D Sheet / Disk"),
    ("blobs_4", "Discrete Clusters"),
    ("packed_3x1d_lrh", "Packed Linear (LRH)"),
    ("disk_topk_trap", "Unstructured / Null-Matched"),
    ("gaussian_3d_blob", "Unstructured / Null-Matched"),
]


def sample_shape_3d(name: str, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Sample n points in R^3 from one of the 10 calibration shapes (RMS norm ~ 1.0)."""
    noise = rng.normal(0.0, 0.025, size=(n, 3))

    if name == "line_1d":
        t = rng.uniform(-1.0, 1.0, size=n)
        pts = np.column_stack([t * np.sqrt(3.0), np.zeros((n, 2))]) + noise
        param = t

    elif name == "arc_open":
        # Open 220-degree curved horseshoe (clearly bent, clearly not closed)
        t = rng.uniform(0.0, np.deg2rad(220.0), size=n)
        pts = np.column_stack([np.cos(t), np.sin(t), np.zeros(n)]) + noise
        param = t

    elif name == "star_3arm":
        # 3-arm Y-shaped branching starburst radiating at 0, 120, 240 degrees
        arm = rng.integers(0, 3, size=n)
        r = rng.uniform(0.0, 1.0, size=n) * np.sqrt(3.0)
        angles = arm * (2.0 * np.pi / 3.0)
        pts = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.zeros(n)]) + noise
        param = arm.astype(np.float64) + 0.3 * r

    elif name == "helix_3d":
        # 1.6-turn 3D spiral (high geodesic stretch, 1D intrinsic in 3D extrinsic)
        t = rng.uniform(0.0, 3.2 * np.pi, size=n)
        z = (t / (3.2 * np.pi)) * 2.0 - 1.0
        pts = np.column_stack([0.85 * np.cos(t), 0.85 * np.sin(t), 0.90 * z])
        pts = pts / np.sqrt(np.mean(np.sum(pts ** 2, axis=1))) + noise
        param = t

    elif name == "circle_sym":
        t = rng.uniform(0.0, 2.0 * np.pi, size=n)
        pts = np.column_stack([np.cos(t), np.sin(t), np.zeros(n)]) + noise
        param = t

    elif name == "sheet_2d":
        # Bounded flat uniform 2D square sheet (e.g. x-y grid or bounded hue-sat plane)
        u = rng.uniform(-1.0, 1.0, size=n)
        v = rng.uniform(-1.0, 1.0, size=n)
        pts = np.column_stack([u, v, np.zeros(n)]) * np.sqrt(1.5) + noise
        param = u

    elif name == "blobs_4":
        centers = np.array([
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ], dtype=np.float64) / np.sqrt(3.0)
        labels = rng.integers(0, 4, size=n)
        pts = centers[labels] + rng.normal(0.0, 0.08, size=(n, 3))
        param = labels.astype(np.float64)

    elif name == "packed_3x1d_lrh":
        # 3 independent sparse one-sided (ReLU-like) 1D linear features packed into 1 block!
        # Mimics 3 LRH/SAE dictionary features sharing a 3D BSF subspace.
        pts = np.zeros((n, 3), dtype=np.float64)
        for j in range(3):
            active = rng.random(n) < 0.40
            pts[active, j] = rng.exponential(scale=1.0, size=int(active.sum()))
        # Ensure every active sample has at least 1 of the 3 linear features firing
        all_zero = np.all(pts == 0.0, axis=1)
        if np.any(all_zero):
            which = rng.integers(0, 3, size=int(all_zero.sum()))
            pts[all_zero, which] = rng.exponential(scale=1.0, size=int(all_zero.sum()))
        pts = pts - pts.mean(axis=0, keepdims=True)
        pts = pts / np.sqrt(np.mean(np.sum(pts ** 2, axis=1))) + noise
        param = np.argmax(pts, axis=1).astype(np.float64)

    elif name == "disk_topk_trap":
        # Unbounded 2D Gaussian blob — Top-K punches a hole in its center!
        xy = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n, 2))
        pts = np.column_stack([xy, rng.normal(0.0, 0.03, size=n)])
        param = np.linalg.norm(xy, axis=1)

    elif name == "gaussian_3d_blob":
        # Unstructured isotropic 3D Gaussian blob — must be rejected by ALL tests!
        pts = rng.normal(0.0, 1.0 / np.sqrt(3.0), size=(n, 3))
        param = np.linalg.norm(pts, axis=1)

    else:
        raise ValueError(f"Unknown calibration shape: {name}")

    return pts.astype(np.float32), param.astype(np.float32)


def generate_calib_dataset(
    n_samples: int = 18000,
    d_ambient: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate 2-sparse superpositions of all 7 3D shapes inside R^64."""
    rng = np.random.default_rng(seed)
    names = [name for name, _ in CALIB_SHAPES]
    n_shapes = len(names)

    frames = np.zeros((n_shapes, 3, d_ambient), dtype=np.float32)
    for k in range(n_shapes):
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_ambient, 3)))
        frames[k] = q.T.astype(np.float32)

    x_total = rng.normal(0.0, 0.015, size=(n_samples, d_ambient)).astype(np.float32)
    factor_active = np.zeros((n_samples, n_shapes), dtype=bool)
    factor_params = np.zeros((n_samples, n_shapes), dtype=np.float32)
    ambient_samples: Dict[str, np.ndarray] = {}

    for i in range(n_samples):
        chosen = rng.choice(n_shapes, size=2, replace=False)
        factor_active[i, chosen] = True

    for k, name in enumerate(names):
        idx = np.flatnonzero(factor_active[:, k])
        pts_3d, param = sample_shape_3d(name, len(idx), rng)
        embedded = pts_3d @ frames[k]
        x_total[idx] += embedded
        factor_params[idx, k] = param
        ambient_samples[name] = embedded[:1000]

    x_total -= x_total.mean(axis=0, keepdims=True)
    return {
        "x": x_total,
        "factor_params": factor_params,
        "ambient_samples": ambient_samples,
    }


def _match_blocks(
    decoder_np: np.ndarray,
    ambient_samples: Dict[str, np.ndarray],
    eligible_ids: List[int],
) -> Tuple[Dict[int, Tuple[str, float]], Dict[str, int]]:
    names = [name for name, _ in CALIB_SHAPES]
    n_groups = decoder_np.shape[0]
    cap = np.zeros((n_groups, len(names)), dtype=np.float64)
    for k, name in enumerate(names):
        xk = ambient_samples[name]
        e_tot = float(np.mean(np.sum(xk ** 2, axis=1)))
        for g in range(n_groups):
            proj = xk @ decoder_np[g].T
            cap[g, k] = float(np.mean(np.sum(proj ** 2, axis=1))) / max(e_tot, 1e-12)

    block_map = {}
    for g in range(n_groups):
        k = int(np.argmax(cap[g]))
        block_map[g] = (names[k] if cap[g, k] >= 0.45 else "unmatched", float(cap[g, k]))

    best_for = {
        name: max(eligible_ids, key=lambda g: cap[g, k])
        for k, name in enumerate(names)
    }
    return block_map, best_for


def _pca3(pts: np.ndarray) -> np.ndarray:
    c = pts - pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    proj = c @ vh[:3].T
    return proj


def run_calibration(output_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """Run Step 0 multi-shape calibration on GPU and save report + plot."""
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 86)
    print(f"STEP 0: {len(CALIB_SHAPES)}-SHAPE GEOMETRIC SCANNER CALIBRATION (3D BSF IN R^96)")
    print("=" * 86)

    data = generate_calib_dataset(n_samples=25000, d_ambient=96, seed=seed)
    model, bsf_metrics = train_bsf(
        data["x"],
        n_groups=24,
        group_size=3,
        l0=2,
        epochs=90,
        batch_size=512,
        lr=5e-3,
        resample_dead=True,
        seed=seed,
        verbose=True,
    )
    print(
        f"BSF summary: device={bsf_metrics['device']} | R^2={bsf_metrics['r2']:.4f} | "
        f"ortho_err={bsf_metrics['max_ortho_error']:.2e}"
    )

    enc = encode_blocks(model, data["x"])
    scanned = scan_all_blocks(
        z_codes=enc["z"],
        active_mask=enc["active_mask"],
        min_active=150,
        n_fps=200,
        n_null=15,
        seed=seed,
        verbose=True,
    )

    eligible_ids = [r["block_id"] for r in scanned]
    by_block = {r["block_id"]: r for r in scanned}
    block_map, best_for = _match_blocks(
        model.decoder.detach().cpu().numpy(), data["ambient_samples"], eligible_ids
    )

    print(f"\nCalibration Results ({len(CALIB_SHAPES)} Ground-Truth Shapes):")
    print(
        f"{'True Shape':<16} {'Blk':>3} {'Cap':>5} {'d_ext':>5} {'Str':>5} "
        f"{'StrZ':>6} {'Br':>4} {'H0_Z':>5} {'H1_Z':>6} {'KrtZ':>5} {'NG':>5} {'NG_Z':>6} | {'Predicted Class':<27} {'OK?'}"
    )
    rows = []
    n_correct = 0
    for idx, (name, expected_cls) in enumerate(CALIB_SHAPES):
        g = best_for[name]
        r = by_block[g]
        _, cap = block_map[g]
        pred_cls = r["geometry_class"]
        ok = pred_cls == expected_cls
        n_correct += int(ok)
        print(
            f"{name:<16} {g:3d} {cap:5.3f} {r['d_ext']:5.2f} {r['geo_stretch']:5.2f} "
            f"{r['stretch_z']:6.2f} {r['branch_ratio']:4.2f} "
            f"{r['h0_z']:5.1f} {r['h1_z']:6.1f} {r['kurtosis_z']:5.1f} "
            f"{r['axis_nongauss']:5.2f} {r['axis_nongauss_z']:6.1f} | {pred_cls:<27} {'YES' if ok else 'NO'}"
        )
        rows.append({
            "true_shape": name,
            "expected_class": expected_cls,
            "predicted_class": pred_cls,
            "correct": ok,
            "block_id": int(g),
            "capture": round(cap, 4),
            "d_ext": round(r["d_ext"], 3),
            "d_int": round(r["d_int"], 3),
            "dim_gap": round(r["dim_gap"], 3),
            "geo_stretch": round(r["geo_stretch"], 3),
            "stretch_z": round(r["stretch_z"], 2),
            "branch_ratio": round(r["branch_ratio"], 3),
            "h0_top2_ratio": round(r["h0_top2_ratio"], 3),
            "h0_z": round(r["h0_z"], 2),
            "h1_l1": round(r["h1_l1"], 4),
            "h1_z": round(r["h1_z"], 2),
            "d1_over_b1": round(r["d1_over_b1"], 2),
            "kurtosis_z": round(r["kurtosis_z"], 2),
            "axis_nongauss": round(r["axis_nongauss"], 4),
            "axis_nongauss_z": round(r["axis_nongauss_z"], 2),
            "axis_skew_frac": round(r["axis_skew_frac"], 3),
        })

    # Plot all 10 recovered shapes (top-3 PCs) with predicted vs expected class
    fig = plt.figure(figsize=(19, 8.2))
    for i, (name, expected_cls) in enumerate(CALIB_SHAPES):
        ax = fig.add_subplot(2, 5, i + 1, projection="3d")
        g = best_for[name]
        r = by_block[g]
        pts3 = _pca3(r["pts_norm"])
        col = data["factor_params"][r["dataset_indices"], i]
        cmap = "hsv" if name in ("circle_sym", "helix_3d") else ("tab10" if name in ("blobs_4", "packed_3x1d_lrh") else "viridis")
        ax.scatter(pts3[:, 0], pts3[:, 1], pts3[:, 2], c=col, cmap=cmap, s=16, alpha=0.85)
        mark = "OK" if r["geometry_class"] == expected_cls else "MISS"
        ax.set_title(
            f"{name} -> {r['geometry_class']} [{mark}]\n"
            f"d_ext={r['d_ext']:.2f} strZ={r['stretch_z']:.1f} "
            f"H1Z={r['h1_z']:.1f} NGZ={r['axis_nongauss_z']:.1f}",
            fontsize=8.2,
        )
        ax.set_xlabel("PC1", fontsize=7)
        ax.set_ylabel("PC2", fontsize=7)
        ax.set_zlabel("PC3", fontsize=7)
        ax.view_init(elev=35, azim=-55)

    fig.suptitle(
        f"Step 0 Scanner Calibration: {n_correct}/{len(CALIB_SHAPES)} Ground-Truth Shapes Classified Correctly",
        fontsize=13,
    )
    plt.tight_layout()
    plot_path = output_dir / "step0_scanner_calibration.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    report = {
        "n_correct": n_correct,
        "n_total": len(CALIB_SHAPES),
        "passed": n_correct == len(CALIB_SHAPES),
        "runtime_sec": round(time.time() - t0, 2),
        "bsf_metrics": bsf_metrics,
        "shapes": rows,
    }
    json_path = output_dir / "step0_scanner_calibration.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n>>> STEP 0 CALIBRATION: {n_correct}/{len(CALIB_SHAPES)} CORRECT in {report['runtime_sec']}s <<<")
    print(f"Saved: {json_path}")
    print(f"Saved: {plot_path}")
    return report


if __name__ == "__main__":
    run_calibration(Path(__file__).resolve().parent.parent / "outputs")
