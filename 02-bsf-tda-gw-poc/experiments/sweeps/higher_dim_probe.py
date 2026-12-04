"""Higher-Dimensional Manifold Probe (b_max = 6 Dynamic Adaptive BSF + H_2 Homology).

Un-blinds the Blind Geometric Atlas to higher-dimensional curved/topological
manifolds (`intrinsic dim >= 2`, `ambient dim = 4..6`) that a fixed `b = 3` scan
cannot cleanly represent (e.g., by Whitney/Nash embedding, a flat 2-Torus T^2
needs 4D, and curved 2D/3D manifolds or SO(3) need 4D-6D):

    1. **Dynamic Adaptive-Rank BSF at `b_max = 6`:**
       Starts all blocks at 6D orthonormal frames and dynamically SVD-prunes each
       block's rank down to its true effective dimension `r_g in {1, 2, 3, 4, 5, 6}`!
    2. **Higher-Dimensional Homology & Geometry Scanner (`H_0 + H_1 + H_2`):**
       Upgrades Ripser to `maxdim = 2` (2D hollow cavities!) + generalized
       d_ext, local PCA d_int, geodesic stretch, and matched-rank radial-shell
       null calibration for any rank `r in {2..6}`:
           - **2-Torus (`T^2 = S^1 x S^1`):** `d_int ~ 2`, `d_ext >= 3.2`,
             TWO strong H_1 loops (`h1_z >= 3.0` & `h1_2_ratio >= 1.8`) + H_2 cavity!
           - **Hollow 2-Sphere (`S^2`):** `d_int ~ 2`, `d_ext >= 2.5`,
             strong H_2 void (`h2_z >= 3.0`), no dominant H_1 loop!
           - **Curved 2D Surface (in 3D-6D):** `d_int in [1.6, 2.45]`, `d_ext - d_int >= 0.45`,
             and null-calibrated geodesic stretch (`stretch_z >= 2.2`)!
           - **3D+ Intrinsic Manifold / Sheet (`D^3+`):** `d_int >= 2.55`, `d_ext >= 3.2`,
             curved (`stretch_z >= 2.2`) or structured (`h2_z >= 2.5`)!
           - **1D Ring / Curved Arc / Helix** (low-dim manifolds caught cleanly too)
           - **Packed Multi-Linear (LRH)** vs. **Unstructured / Null-Matched**!
    3. **Part A — Synthetic Validation Proof:**
       Plants exact ground-truth `T^2 (4D)`, `S^2 (3D)`, `Curved 2D Saddle (3D)`,
       `3D Simplex (4D)`, `Closed Ring S^1 (2D)`, and `1D Slider` in 64D ambient
       space to prove both `DynamicAdaptiveBSF(max_rank=6)` and the `H_2` scanner
       recover them cleanly!
    4. **Part B — Real Model Probe (`DINOv2 L11` & `GPT-2 L7`):**
       Runs `DynamicAdaptiveBSF(G=128, max_rank=6, k=4, var_thresh=0.07)` on
       real cached activations to measure:
         - How many blocks naturally keep `4D, 5D, 6D` vs. pruning down to `1D-3D`
         - What actually lives inside surviving `4D-6D` subspaces (real `H_2` voids?
           curved 2D surfaces in 4D+? 3D+ manifolds? or 4-6 packed linear features?)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ripser import ripser

from src.adaptive_bsf import encode_dynamic_adaptive, train_dynamic_adaptive_bsf
from src.geom_scanner import (
    compute_axis_nongaussianity,
    compute_extrinsic_dim,
    compute_geodesic_stats,
    compute_local_pca_dim,
)
from src.tda_filter import preprocess_cloud, sample_radial_shell_null


def compute_ph_h0_h1_h2(pts_norm: np.ndarray) -> Dict[str, float]:
    """Compute H_0, H_1 (top 2 loops!), and H_2 (2D cavity/void!) via Ripser."""
    dgms = ripser(pts_norm, maxdim=2)["dgms"]

    # H_1: top 2 loop lifetimes (2-Torus has TWO strong H_1 loops!)
    h1_l1, h1_l2 = 0.0, 0.0
    if len(dgms) > 1 and len(dgms[1]) > 0:
        d1 = dgms[1]
        finite1 = d1[np.isfinite(d1[:, 1])]
        if len(finite1) > 0:
            lt1 = np.sort(finite1[:, 1] - finite1[:, 0])[::-1]
            h1_l1 = float(lt1[0])
            if len(lt1) > 1:
                h1_l2 = float(lt1[1])

    # H_2: top 2D hollow cavity / void lifetime (2-Sphere S^2 & 2-Torus T^2!)
    h2_l1 = 0.0
    if len(dgms) > 2 and len(dgms[2]) > 0:
        d2 = dgms[2]
        finite2 = d2[np.isfinite(d2[:, 1])]
        if len(finite2) > 0:
            lt2 = np.sort(finite2[:, 1] - finite2[:, 0])[::-1]
            h2_l1 = float(lt2[0])

    return {"h1_l1": h1_l1, "h1_l2": h1_l2, "h2_l1": h2_l1}


def scan_higher_dim_block(
    raw_points: np.ndarray,
    active_rank: int,
    n_fps: int = 120,
    n_null: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """Null-calibrated H_0/H_1/H_2 geometric fingerprint for any block rank r in {1..6}."""
    pts_r = np.ascontiguousarray(raw_points[:, :active_rank], dtype=np.float32)
    norms = np.linalg.norm(pts_r, axis=1)
    tau = float(np.percentile(norms, 5.0))
    real_cut = pts_r[norms >= tau]

    if active_rank == 1 or len(real_cut) < 60:
        return {
            "active_rank": int(active_rank),
            "n_active": int(len(pts_r)),
            "hd_class": "1D Linear Slider",
            "d_ext": 1.0,
            "d_int": 1.0,
            "geo_stretch": 1.0,
            "stretch_z": 0.0,
            "h1_l1": 0.0,
            "h1_l2": 0.0,
            "h1_z": 0.0,
            "h1_l2_z": 0.0,
            "h2_l1": 0.0,
            "h2_z": 0.0,
            "axis_ng_z": 0.0,
        }

    rng = np.random.default_rng(seed)
    pts_norm, _ = preprocess_cloud(real_cut, n_fps=min(n_fps, len(real_cut) - 5), knn_k=8, trim_frac=0.04, rng=rng)

    d_ext = compute_extrinsic_dim(pts_norm)
    d_int = compute_local_pca_dim(pts_norm, k=min(18, len(pts_norm) - 2))
    geo_stretch, branch_ratio = compute_geodesic_stats(pts_norm, knn_k=min(8, len(pts_norm) - 2))
    ph = compute_ph_h0_h1_h2(pts_norm)

    dens_n = min(len(real_cut), 1500)
    real_dens = real_cut[rng.choice(len(real_cut), size=dens_n, replace=False)] if len(real_cut) > dens_n else real_cut
    axis_ng, _, axis_aniso = compute_axis_nongaussianity(real_dens)

    # Matched-rank covariance radial-shell null calibration
    null_n = min(len(real_cut), 2500)
    nh1, nh1_2, nh2, nstr, nng = [], [], [], [], []
    for _ in range(n_null):
        nr = sample_radial_shell_null(pts_r, n_target=null_n, rng=rng)
        nn, _ = preprocess_cloud(nr, n_fps=len(pts_norm), knn_k=8, trim_frac=0.04, rng=rng)
        nph = compute_ph_h0_h1_h2(nn)
        nh1.append(nph["h1_l1"])
        nh1_2.append(nph["h1_l2"])
        nh2.append(nph["h2_l1"])
        ns, _ = compute_geodesic_stats(nn, knn_k=min(8, len(nn) - 2))
        nstr.append(ns)
        ng_v, _, _ = compute_axis_nongaussianity(nr[:dens_n])
        nng.append(ng_v)

    h1_z = float((ph["h1_l1"] - np.mean(nh1)) / (np.std(nh1) + 0.015))
    h1_l2_z = float((ph["h1_l2"] - np.mean(nh1_2)) / (np.std(nh1_2) + 0.015))
    h2_z = float((ph["h2_l1"] - np.mean(nh2)) / (np.std(nh2) + 0.008))
    stretch_z = float((geo_stretch - np.mean(nstr)) / (np.std(nstr) + 0.025))
    ng_z = float((axis_ng - np.mean(nng)) / (np.std(nng) + 0.005))

    # Higher-dimensional taxonomy classification
    hd_class = "Unstructured / Null-Matched"
    if d_ext >= 3.1 and d_int <= 2.65 and h1_z >= 3.0 and h1_l2_z >= 2.5 and ph["h1_l2"] >= 0.25:
        hd_class = "2-Torus (T2 = S1xS1)"
    elif d_ext >= 2.4 and d_int <= 2.75 and h2_z >= 3.0 and ph["h2_l1"] >= 0.08:
        hd_class = "Hollow 2-Sphere (S2)"
    elif d_int <= 1.65 and h1_z >= 3.5 and geo_stretch >= 1.22:
        hd_class = "Closed Ring (S1)"
    elif d_int <= 1.65 and stretch_z >= 2.5 and geo_stretch >= 1.25:
        hd_class = "1D Curved Arc / Helix"
    elif 1.65 < d_int <= 2.55 and (d_ext - d_int) >= 0.45 and stretch_z >= 2.2:
        hd_class = "Curved 2D Surface (in 3D-6D)"
    elif d_int <= 2.55 and active_rank >= 3 and (d_ext - d_int) <= 0.45 and d_int >= 1.65 and d_ext <= 2.6:
        hd_class = "Flat 2D Sheet / Disk"
    elif d_int > 2.55 and (stretch_z >= 2.2 or h2_z >= 2.5):
        hd_class = "Curved 3D+ Manifold"
    elif d_int > 2.55 and ng_z >= 2.5 and axis_aniso >= 1.40:
        hd_class = "Packed Multi-Linear (LRH)"
    elif ng_z >= 2.5 and axis_aniso >= 1.40:
        hd_class = "Packed Multi-Linear (LRH)"

    return {
        "active_rank": int(active_rank),
        "n_active": int(len(pts_r)),
        "hd_class": hd_class,
        "d_ext": round(float(d_ext), 3),
        "d_int": round(float(d_int), 3),
        "dim_gap": round(float(d_ext - d_int), 3),
        "geo_stretch": round(float(geo_stretch), 3),
        "stretch_z": round(float(stretch_z), 2),
        "branch_ratio": round(float(branch_ratio), 3),
        "h1_l1": round(float(ph["h1_l1"]), 3),
        "h1_l2": round(float(ph["h1_l2"]), 3),
        "h1_z": round(float(h1_z), 2),
        "h1_l2_z": round(float(h1_l2_z), 2),
        "h2_l1": round(float(ph["h2_l1"]), 3),
        "h2_z": round(float(h2_z), 2),
        "axis_ng_z": round(float(ng_z), 2),
    }


def run_synthetic_6d_validation() -> Dict[str, Any]:
    """Plant exact T^2 (4D), S^2 (3D), Curved Saddle (3D), 3-Simplex (4D), S^1 (2D), 1D Slider."""
    print("=== PART A: SYNTHETIC 6D HIGHER-DIM VALIDATION ===", flush=True)
    rng = np.random.default_rng(42)
    N = 1200

    # 1. Exact Flat 2-Torus T^2 in R^4: (cos a, sin a, cos b, sin b)
    a, b = rng.uniform(0, 2 * np.pi, N), rng.uniform(0, 2 * np.pi, N)
    t2 = np.column_stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)]) + rng.normal(0, 0.04, (N, 4))

    # 2. Exact Hollow 2-Sphere S^2 in R^3
    u = rng.normal(0, 1, (N, 3))
    s2 = u / np.linalg.norm(u, axis=1, keepdims=True) + rng.normal(0, 0.03, (N, 3))

    # 3. Curved 2D Parabolic Bowl/Sheet in R^4 (curved 2D embedded in 4D!)
    x = rng.uniform(-1, 1, N)
    y = rng.uniform(-1, 1, N)
    surf4d = np.column_stack([x, y, 1.4 * (x ** 2 - y ** 2), 1.4 * (2 * x * y)]) + rng.normal(0, 0.03, (N, 4))

    # 4. 2D Closed Ring S^1
    th = rng.uniform(0, 2 * np.pi, N)
    s1 = np.column_stack([np.cos(th), np.sin(th)]) + rng.normal(0, 0.04, (N, 2))

    # 5. 5D Packed Sparse Linear (5 independent non-negative LRH rays in 5D!)
    p_lrh = np.zeros((N, 5), dtype=np.float32)
    for i in range(N):
        k_on = rng.choice(5, size=2, replace=False)
        p_lrh[i, k_on] = rng.exponential(1.0, size=2)
    p_lrh += rng.normal(0, 0.05, (N, 5))

    # 6. 4D Unstructured Gaussian Shell (Null Control!)
    g4 = rng.normal(0, 1, (N, 4))

    direct_checks = []
    for name, pts in [
        ("Flat 2-Torus T^2 (4D)", t2),
        ("Hollow 2-Sphere S^2 (3D)", s2),
        ("Curved 2D Surface (4D)", surf4d),
        ("Closed Ring S^1 (2D)", s1),
        ("5D Packed Linear LRH", p_lrh),
        ("4D Gaussian Null", g4),
    ]:
        res = scan_higher_dim_block(pts, active_rank=pts.shape[1], n_fps=120, n_null=6, seed=42)
        res["name"] = name
        direct_checks.append(res)
        print(
            f"  [Direct] {name:24s} -> {res['hd_class']:28s} | "
            f"d_ext={res['d_ext']:.2f} d_int={res['d_int']:.2f} | "
            f"strZ={res['stretch_z']:5.1f} | h1Z={res['h1_z']:5.1f} h1_2Z={res['h1_l2_z']:5.1f} | "
            f"h2Z={res['h2_z']:5.1f} | ngZ={res['axis_ng_z']:5.1f}",
            flush=True,
        )

    # Also test end-to-end DynamicAdaptiveBSF(max_rank=6) unmixing planted T^2 + S^2 + S^1 + 1D in 64D!
    d_in = 64
    Q, _ = np.linalg.qr(rng.normal(0, 1, (d_in, 16)))
    n_tot = 12000
    X_syn = np.zeros((n_tot, d_in), dtype=np.float32)
    bases = [
        ("T2_4D", Q[:, 0:4], 4),
        ("S2_3D", Q[:, 4:7], 3),
        ("S1_2D", Q[:, 7:9], 2),
        ("Line_1D", Q[:, 9:10], 1),
    ]
    for i in range(n_tot):
        pick = rng.choice(len(bases), size=2, replace=False)
        for p_i in pick:
            bname, B, r = bases[int(p_i)]
            if bname == "T2_4D":
                aa, bb = rng.uniform(0, 2 * np.pi, 2)
                c = np.array([np.cos(aa), np.sin(aa), np.cos(bb), np.sin(bb)]) * 1.1
            elif bname == "S2_3D":
                v = rng.normal(0, 1, 3)
                c = (v / np.linalg.norm(v)) * 1.3
            elif bname == "S1_2D":
                tt = rng.uniform(0, 2 * np.pi)
                c = np.array([np.cos(tt), np.sin(tt)]) * 1.3
            else:
                c = np.array([rng.uniform(-1.6, 1.6)])
            X_syn[i] += B @ c
    X_syn += rng.normal(0, 0.04, X_syn.shape).astype(np.float32)

    bsf6, m6 = train_dynamic_adaptive_bsf(
        X_syn, n_groups=8, max_rank=6, l0=2, var_thresh=0.06, epochs=70, batch_size=1024, seed=42, verbose=False
    )
    ranks = bsf6.active_ranks()
    dec = bsf6.decoder.detach().cpu().numpy()
    z_syn, mask_syn = encode_dynamic_adaptive(bsf6, X_syn, batch_size=2048)
    print(f"  [End-to-End 6D AdaptiveBSF] R^2={m6['r2']:.4f} | Pruned Ranks={sorted(ranks.tolist())}", flush=True)
    e2e_matches = []
    for bname, B, true_r in bases:
        # Find best matching block by subspace alignment
        best_g, best_ov = 0, -1.0
        for g in range(8):
            r_g = int(ranks[g])
            ov = float(np.linalg.norm(dec[g, :r_g] @ B, ord="fro") / np.sqrt(float(true_r)))
            if ov > best_ov:
                best_ov, best_g = ov, g
        idx = np.flatnonzero(mask_syn[:, best_g])
        sc = scan_higher_dim_block(z_syn[idx, best_g, :], active_rank=int(ranks[best_g]), n_fps=120, n_null=5, seed=42 + best_g)
        e2e_matches.append({"planted": bname, "true_r": true_r, "discovered_r": int(ranks[best_g]), "overlap": round(best_ov, 3), "hd_class": sc["hd_class"], "h1_z": sc["h1_z"], "h2_z": sc["h2_z"]})
        print(f"    Planted {bname:8s} (r={true_r}) -> Blk {best_g} pruned to r={ranks[best_g]} (overlap={best_ov:.3f}) -> {sc['hd_class']} (h1Z={sc['h1_z']}, h2Z={sc['h2_z']})", flush=True)

    return {"direct_checks": direct_checks, "e2e_6d_bsf": e2e_matches}


def probe_real_model_6d(
    label: str,
    norm_path: Path,
    n_groups: int = 128,
    max_rank: int = 6,
    l0: int = 4,
    var_thresh: float = 0.06,
    epochs: int = 85,
    max_samples: int = 48000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train DynamicAdaptiveBSF(max_rank=6) on real cached activations and scan H_2 + 4D-6D geometry."""
    t0 = time.time()
    print(f"\n=== PART B: REAL MODEL 6D HIGHER-DIM PROBE — {label} ===", flush=True)
    arr = np.load(norm_path)
    flat = arr.reshape(-1, arr.shape[-1])
    del arr
    rng = np.random.default_rng(seed)
    if len(flat) > max_samples:
        flat = flat[rng.choice(len(flat), size=max_samples, replace=False)]
    flat = np.ascontiguousarray(flat, dtype=np.float32)

    model, metrics = train_dynamic_adaptive_bsf(
        flat, n_groups=n_groups, max_rank=max_rank, l0=l0, var_thresh=var_thresh,
        epochs=epochs, batch_size=2048, lr=3e-3, seed=seed, verbose=False,
    )
    ranks = model.active_ranks()
    rank_hist = {f"{r}D": int((ranks == r).sum()) for r in range(1, max_rank + 1)}
    z_real, mask_real = encode_dynamic_adaptive(model, flat, batch_size=4096)
    dead_cnt = int((mask_real.sum(axis=0) == 0).sum())
    del model, flat
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"  [{label}] 6D AdaptiveBSF R^2={metrics['r2']:.4f} | Dead={dead_cnt} | Rank Histogram: {rank_hist}", flush=True)

    # Scan ALL active blocks (using H_2 maxdim=2!)
    scanned = []
    for g in range(n_groups):
        idx = np.flatnonzero(mask_real[:, g])
        if len(idx) < 150:
            continue
        r_g = int(ranks[g])
        sc = scan_higher_dim_block(z_real[idx, g, :], active_rank=r_g, n_fps=110, n_null=5, seed=seed + g * 19)
        sc["block_id"] = int(g)
        scanned.append(sc)
    del z_real, mask_real

    class_counts: Dict[str, int] = {}
    rank_by_class: Dict[str, Dict[str, int]] = {}
    for s in scanned:
        c = s["hd_class"]
        rk = f"{s['active_rank']}D"
        class_counts[c] = class_counts.get(c, 0) + 1
        rank_by_class.setdefault(rk, {})
        rank_by_class[rk][c] = rank_by_class[rk].get(c, 0) + 1

    # Surface top candidate higher-dim blocks (rank >= 4 OR highest h2_z / d_int / stretch_z)
    top_h2 = sorted(scanned, key=lambda x: x["h2_z"], reverse=True)[:5]
    top_curved_hd = sorted(
        [s for s in scanned if s["active_rank"] >= 3 and s["d_int"] >= 1.65],
        key=lambda x: x["stretch_z"],
        reverse=True,
    )[:5]

    print(f"  [{label}] Scanned {len(scanned)} active blocks in {time.time() - t0:.1f}s", flush=True)
    print(f"  [{label}] Higher-Dim Class Counts: {class_counts}", flush=True)
    print(f"  [{label}] Top H_2 Cavity Candidates:", flush=True)
    for x in top_h2[:3]:
        print(
            f"    Blk {x['block_id']:3d} ({x['active_rank']}D) [{x['hd_class']}] | "
            f"d_ext={x['d_ext']:.2f}, d_int={x['d_int']:.2f}, strZ={x['stretch_z']:.1f}, "
            f"h1Z={x['h1_z']:.1f}, h2Z={x['h2_z']:.1f} (h2_l1={x['h2_l1']:.3f})",
            flush=True,
        )
    print(f"  [{label}] Top Curved Higher-Dim (d_int>=1.65) Candidates:", flush=True)
    for x in top_curved_hd[:3]:
        print(
            f"    Blk {x['block_id']:3d} ({x['active_rank']}D) [{x['hd_class']}] | "
            f"d_ext={x['d_ext']:.2f}, d_int={x['d_int']:.2f}, dim_gap={x['dim_gap']:.2f}, "
            f"stretch={x['geo_stretch']:.2f} (strZ={x['stretch_z']:.1f}), h2Z={x['h2_z']:.1f}",
            flush=True,
        )

    return {
        "label": label,
        "bsf_r2": round(float(metrics["r2"]), 4),
        "dead_blocks": dead_cnt,
        "n_scanned": len(scanned),
        "rank_histogram": rank_hist,
        "class_counts": class_counts,
        "rank_by_class": rank_by_class,
        "top_h2_candidates": top_h2,
        "top_curved_hd_candidates": top_curved_hd,
        "all_blocks": scanned,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "higher_dim_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    syn = run_synthetic_6d_validation()

    dino_res = probe_real_model_6d(
        "DINOv2 L11 (b_max=6)",
        cache_dir / "atlas_dinov2_l11_n3000_norm.npy",
        seed=42,
    )
    gpt2_res = probe_real_model_6d(
        "GPT-2 L7 (b_max=6)",
        cache_dir / "atlas_llm_gpt2_l7_n1600_norm.npy",
        seed=142,
    )

    report = {"synthetic_6d_validation": syn, "dinov2_l11": dino_res, "gpt2_l7": gpt2_res}
    out_json = out_dir / "higher_dim_probe_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Summary 3-panel plot: Rank Histograms + (d_int vs d_ext) scatter colored by H_2/curvature
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel 1: Pruned Rank Distribution (1D..6D)
    rs = np.arange(1, 7)
    rlabels = [f"{r}D" for r in rs]
    w = 0.36
    axes[0].bar(rs - w / 2, [dino_res["rank_histogram"][k] for k in rlabels], width=w, color="#2b6cb0", label="DINOv2 L11")
    axes[0].bar(rs + w / 2, [gpt2_res["rank_histogram"][k] for k in rlabels], width=w, color="#c53030", label="GPT-2 L7")
    axes[0].set_title("A. Dynamic SVD Rank Survival (Starting at 6D)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Pruned Block Rank (1D..6D)")
    axes[0].set_ylabel("Number of Blocks (G=128)")
    axes[0].set_xticks(rs)
    axes[0].set_xticklabels(rlabels)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel 2 & 3: d_int vs d_ext for DINOv2 L11 and GPT-2 L7
    for ax, res, ttl in [
        (axes[1], dino_res, f"B. DINOv2 L11 (b_max=6, R²={dino_res['bsf_r2']:.3f})"),
        (axes[2], gpt2_res, f"C. GPT-2 L7 (b_max=6, R²={gpt2_res['bsf_r2']:.3f})"),
    ]:
        blks = res["all_blocks"]
        di = [b["d_int"] for b in blks]
        de = [b["d_ext"] for b in blks]
        sz = [max(0.0, b["stretch_z"]) for b in blks]
        sc = ax.scatter(di, de, c=sz, cmap="inferno", s=38, alpha=0.82, vmin=0, vmax=6)
        ax.plot([1, 5.5], [1, 5.5], "--", color="gray", lw=1.2, label="Flat (d_ext = d_int)")
        ax.set_title(ttl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Local Intrinsic Dim (d_int)")
        ax.set_ylabel("Extrinsic Dim (d_ext)")
        ax.set_xlim(0.8, 5.5)
        ax.set_ylim(0.8, 5.8)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, loc="lower right")
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Geodesic Stretch Z", fontsize=8)

    fig.suptitle("Higher-Dimensional Manifold Probe: 6D Dynamic Adaptive BSF + H_2 Homology (DINOv2 L11 & GPT-2 L7)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plot_path = out_dir / "higher_dim_probe_plot.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== HIGHER-DIM PROBE COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {out_json} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
