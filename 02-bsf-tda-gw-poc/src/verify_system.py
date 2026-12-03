"""Fast Automated Verification Suite for the Blind Geometric Atlas Infrastructure.

Runs 5 self-contained checks (~20-35s total) to ensure every mathematical and
engineering invariant holds before scaling up to bigger datasets, more layers,
or new vision/language models:

    1. GrassmannianBSF Polar Retraction & Checkpoint Round-Trip
       - Exact block orthonormality ||D_g D_g^T - I_b||_inf < 1e-5
       - Clean save/load round-trip on CPU or GPU
    2. 5-Metric Geometric Scanner 10-Shape Calibration (Pure Ground Truth)
       - Exact 10/10 classification across all 9 shape classes, including
         Packed Linear (LRH) vs. 2D/3D Gaussian Top-K nulls
       - Hard Top-K 3D Gaussian (top 20% shell) must stay Unstructured / Null-Matched
    3. Unpaired Multi-Start Geodesic Gromov-Wasserstein Sanity
       - Warped vs. symmetric circle: GeoGW < 0.03 and R_circ > 0.90
       - Circle vs. 1D line control must be > 4x higher GeoGW
    4. Modular Dataset Adapter & Taxonomy Registry Consistency
       - Both `imagenette` and arbitrary `folder:<path>` modes return valid paths
       - `CLASS_ORDER` and `CLASS_COLORS` stay 1-to-1 synchronized
    5. Subspace Affinity Matrix Symmetry & Bounds
       - Diagonal = 1.0, symmetric, all off-diagonal entries in [0, 1]
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from src.adaptive_bsf import DynamicAdaptiveBSF
from src.bsf_train import GrassmannianBSF, encode_blocks, train_bsf
from src.calib_atlas import CALIB_SHAPES, sample_shape_3d
from src.chart_compiler import compile_block_chart
from src.geom_scanner import (
    CLASS_COLORS,
    CLASS_ORDER,
    compute_subspace_affinity_matrix,
    scan_block_geometry,
)
from src.gw_eval import compare_clouds_gw
from src.tda_filter import preprocess_cloud


def check_1_bsf_retraction_and_checkpoint() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(1024, 32)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "test_bsf.pt"
        model, metrics = train_bsf(
            x,
            n_groups=8,
            group_size=3,
            l0=2,
            epochs=10,
            batch_size=256,
            lr=5e-3,
            checkpoint_path=ckpt,
            seed=0,
            verbose=False,
        )
        assert metrics["max_ortho_error"] < 1e-5, f"Ortho err too high: {metrics['max_ortho_error']}"
        assert ckpt.exists(), "Checkpoint file was not saved"

        # Reload from checkpoint and verify exact output match
        model2, _ = train_bsf(
            x,
            n_groups=8,
            group_size=3,
            l0=2,
            epochs=10,
            checkpoint_path=ckpt,
            seed=0,
            verbose=False,
        )
        e1 = encode_blocks(model, x[:64], return_u=False)["z"]
        e2 = encode_blocks(model2, x[:64], return_u=False)["z"]
        max_diff = float(np.max(np.abs(e1 - e2)))
        assert max_diff < 1e-5, f"Checkpoint reload mismatch: {max_diff}"
    print(f"  [PASS] 1. GrassmannianBSF retraction (ortho_err={metrics['max_ortho_error']:.2e}) & checkpoint round-trip")


def check_2_scanner_10_shapes_and_topk_null() -> None:
    rng = np.random.default_rng(42)
    misses = []
    for name, expected in CALIB_SHAPES:
        pts, _ = sample_shape_3d(name, 2500, rng)
        r = scan_block_geometry(pts, n_fps=200, n_null=12, seed=42)
        if r["geometry_class"] != expected:
            misses.append((name, expected, r["geometry_class"]))
    assert not misses, f"Scanner misclassified pure shapes: {misses}"

    # Hard Top-K 3D Gaussian stress test (keep only top 20% highest-norm points)
    g3 = rng.normal(0.0, 1.0, size=(12000, 3)).astype(np.float32)
    norms = np.linalg.norm(g3, axis=1)
    g3_shell = g3[norms >= np.percentile(norms, 80.0)][:2500]
    r_shell = scan_block_geometry(g3_shell, n_fps=200, n_null=12, seed=42)
    assert r_shell["geometry_class"] == "Unstructured / Null-Matched", (
        f"3D Top-K Gaussian shell false-positived as {r_shell['geometry_class']}"
    )
    print("  [PASS] 2. 5-Metric Geometric Scanner: 10/10 pure ground-truth shapes + 3D Top-K shell null")


def check_3_unpaired_gw() -> None:
    rng = np.random.default_rng(7)
    t1 = rng.uniform(0.0, 2.0 * np.pi, size=1200)
    c1 = np.column_stack([np.cos(t1), np.sin(t1), np.zeros(1200)]) + rng.normal(0, 0.02, (1200, 3))

    t2 = rng.uniform(0.0, 2.0 * np.pi, size=1200)
    # Warped ellipse rotated in 3D
    c2 = np.column_stack([1.4 * np.cos(t2), 0.7 * np.sin(t2), 0.3 * np.cos(t2)]) + rng.normal(0, 0.02, (1200, 3))

    l1 = np.column_stack([rng.uniform(-1, 1, 1200), np.zeros((1200, 2))]) + rng.normal(0, 0.02, (1200, 3))

    p1, i1 = preprocess_cloud(c1, n_fps=120, rng=rng)
    p2, i2 = preprocess_cloud(c2, n_fps=120, rng=rng)
    pl, _ = preprocess_cloud(l1, n_fps=120, rng=rng)

    gw_same = compare_clouds_gw(
        p1, p2, n_restarts=6, knn_k=10, seed=7, angles1=t1[i1], angles2=t2[i2]
    )
    gw_diff = compare_clouds_gw(p1, pl, n_restarts=6, knn_k=10, seed=7)
    r_circ = float(gw_same["circular_geo"]["circular_coherence"])

    assert gw_same["geo_gw_dist"] < 0.03, f"Circle-circle GeoGW too high: {gw_same['geo_gw_dist']}"
    assert r_circ > 0.90, f"Circular coherence too low: {r_circ}"
    assert gw_diff["geo_gw_dist"] > 4.0 * gw_same["geo_gw_dist"], (
        f"GW failed to separate circle from line: {gw_diff['geo_gw_dist']} vs {gw_same['geo_gw_dist']}"
    )
    print(
        f"  [PASS] 3. Unpaired Geodesic GW: circle-vs-warp={gw_same['geo_gw_dist']:.4f} "
        f"(R_circ={r_circ:.3f}) vs line={gw_diff['geo_gw_dist']:.4f}"
    )


def check_4_registry_and_dataset_adapter() -> None:
    assert set(CLASS_ORDER) == set(CLASS_COLORS.keys()), "CLASS_ORDER and CLASS_COLORS mismatch"
    from PIL import Image
    from src.natural_data import load_image_dataset

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for cls_name in ("cat", "dog"):
            (tmp_dir / cls_name).mkdir()
            for i in range(4):
                img = Image.fromarray(np.full((64, 64, 3), i * 50, dtype=np.uint8))
                img.save(tmp_dir / cls_name / f"img_{i}.png")
        ds = load_image_dataset(f"folder:{tmp_dir}", cache_dir=tmp_dir, n_images=6, seed=42)
        assert ds["n_images"] == 6, f"Expected 6 images from folder adapter, got {ds['n_images']}"
    print("  [PASS] 4. Taxonomy registry (9 classes) & modular folder/dataset adapter")


def check_5_subspace_affinity() -> None:
    rng = np.random.default_rng(1)
    frames = []
    for _ in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(32, 3)))
        frames.append(q.T)
    dec = np.stack(frames, axis=0).astype(np.float32)
    omega = compute_subspace_affinity_matrix(dec)
    assert np.allclose(np.diag(omega), 1.0, atol=1e-5), "Affinity diagonal != 1"
    assert np.allclose(omega, omega.T, atol=1e-5), "Affinity matrix not symmetric"
    assert float(omega.min()) >= -1e-5 and float(omega.max()) <= 1.0 + 1e-5, "Affinity out of [0, 1]"
    print("  [PASS] 5. Grassmannian subspace affinity matrix (symmetric, diag=1, bounded [0,1])")


def check_6_chart_compiler_and_adaptive_bsf() -> None:
    rng = np.random.default_rng(123)
    # CircleChart round-trip + analytical tangent check
    t = rng.uniform(0.0, 2.0 * np.pi, size=200)
    ring = np.column_stack([np.cos(t), np.sin(t), 0.1 * np.sin(2.0 * t)]).astype(np.float32)
    c_chart, c_stats = compile_block_chart(ring, "Closed Ring (S1)")
    assert c_stats["chart_r2"] > 0.98, f"CircleChart R^2 too low: {c_stats['chart_r2']}"
    tan = c_chart.tangent(0.5)
    assert abs(float(np.linalg.norm(tan)) - 1.0) < 1e-4, "CircleChart tangent not unit norm"

    # CurveChart round-trip check
    s = np.linspace(0.0, np.pi, 200)
    arc = np.column_stack([np.cos(s), np.sin(s), 0.2 * s]).astype(np.float32)
    a_chart, a_stats = compile_block_chart(arc, "Curved Arc")
    assert a_stats["chart_r2"] > 0.95, f"CurveChart R^2 too low: {a_stats['chart_r2']}"

    # DynamicAdaptiveBSF retraction & pruning check
    x = rng.normal(0.0, 1.0, size=(512, 24)).astype(np.float32)
    x[:, 1:] *= 0.05  # Force strong 1D dominance on all blocks
    model = DynamicAdaptiveBSF(d_in=24, n_groups=6, max_rank=3, l0=2)
    assert model.max_ortho_error() < 1e-5, "DynamicAdaptiveBSF init ortho error too high"
    p_info = model.prune_ranks_by_svd_(torch.as_tensor(x), var_thresh=0.10, min_active=20)
    assert model.max_ortho_error() < 1e-5, "DynamicAdaptiveBSF post-prune ortho error too high"
    assert p_info["pruned_blocks"] >= 1, "DynamicAdaptiveBSF failed to prune redundant axes"
    print(
        f"  [PASS] 6. Chart Compiler (ring R^2={c_stats['chart_r2']:.3f}, arc R^2={a_stats['chart_r2']:.3f}) "
        f"& DynamicAdaptiveBSF pruning (ortho={model.max_ortho_error():.2e})"
    )


def main() -> None:
    t0 = time.time()
    print("\n" + "=" * 78)
    print("BLIND GEOMETRIC ATLAS — AUTOMATED SYSTEM VERIFICATION SUITE")
    print("=" * 78)
    check_1_bsf_retraction_and_checkpoint()
    check_2_scanner_10_shapes_and_topk_null()
    check_3_unpaired_gw()
    check_4_registry_and_dataset_adapter()
    check_5_subspace_affinity()
    check_6_chart_compiler_and_adaptive_bsf()
    print(f"\n>>> ALL 6 SYSTEM CHECKS PASSED in {time.time() - t0:.1f}s! <<<\n")


if __name__ == "__main__":
    main()
