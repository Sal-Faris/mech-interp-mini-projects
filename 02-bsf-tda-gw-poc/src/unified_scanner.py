"""Unified Higher-Dimensional (1D..6D) + H_2 + Imposter-Hardened Geometric Scanner.

Combines every methodological upgrade validated across our entire project into
one clean, multicore-capable scanner that works seamlessly for any adaptive block
rank `r in {1, 2, 3, 4, 5, 6}`:

    1. **Persistent Homology up to H_2 (`maxdim = 2`):**
       Detects closed 1D loops (`H_1`), double loops (`h1_l1` + `h1_l2` for a
       4D Flat 2-Torus `T^2 = S^1 x S^1`), and 2D hollow cavities (`H_2` for a
       3D Hollow 2-Sphere `S^2` or `T^2`), all calibrated against matched-rank
       covariance radial-shell null clouds.
    2. **Generalized k-Ray Linear-Cone & L-Shape Imposter Filter (`k = 2..r`):**
       - Catches **2-ray linear L/V-shapes** (2 orthogonal 1D features meeting
         only at the origin, with depleted/pinched angular midpoint) so they are
         reclassified as `Packed Multi-Linear (LRH)` instead of fake `Curved Arcs`.
       - Catches **k-ray sparse linear starbursts** (`k = 3..r` straight half-lines
         through the origin explaining >= `cone_r2_thresh` of cloud energy with
         tight ray concentration) so multi-ray LRH collisions in 3D-6D never
         inflate curved-manifold counts!
    3. **Directional Non-Gaussianity (Hyvarinen bounded negentropy):**
       Separates `Packed Multi-Linear (LRH)` from genuinely `Unstructured /
       Null-Matched` Gaussian blobs across any dimension `r in {2..6}`.
    4. **Automatic Linux/Colab Multicore Parallelism:**
       Uses `ProcessPoolExecutor` automatically on Linux/macOS (4x-8x speedup on
       Colab Pro for `G = 512..1024`), defaulting to 1 worker on Windows to avoid
       CUDA DLL spawn pagefile exhaustion.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ripser import ripser

from src.geom_scanner import (
    compute_axis_nongaussianity,
    compute_extrinsic_dim,
    compute_geodesic_stats,
    compute_local_pca_dim,
)
from src.tda_filter import preprocess_cloud, sample_radial_shell_null


UNIFIED_CLASS_ORDER: List[str] = [
    "2-Torus (T2 = S1xS1)",
    "Hollow 2-Sphere (S2)",
    "Closed Ring (S1)",
    "Curved 2D Surface (in 3D-6D)",
    "Curved 3D+ Manifold",
    "1D Curved Arc / Helix",
    "Flat 2D Sheet / Disk",
    "Discrete Clusters",
    "1D Linear Slider",
    "Packed Multi-Linear (LRH)",
    "Unstructured / Null-Matched",
]

TRUE_NONLINEAR_CLASSES = {
    "2-Torus (T2 = S1xS1)",
    "Hollow 2-Sphere (S2)",
    "Closed Ring (S1)",
    "Curved 2D Surface (in 3D-6D)",
    "Curved 3D+ Manifold",
    "1D Curved Arc / Helix",
    "Flat 2D Sheet / Disk",
}


def fit_k_ray_linear_cone(
    points: np.ndarray,
    k: int,
    n_restarts: int = 6,
    seed: int = 42,
) -> Dict[str, float]:
    """Fit `k` unit half-lines through the origin in R^r (generalized to any rank r >= 2)."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    pts = points[valid]
    if len(pts) < max(20, k * 5):
        return {"cone_r2": 0.0, "p25_cos": 0.0, "mid_frac": 1.0, "r_mid_ratio": 1.0, "ray_angle_deg": 0.0}

    unit = pts / norms[valid]
    total_energy = float(np.sum(pts ** 2)) + 1e-12
    best_r2 = -1.0
    best_rays = None
    best_cos = None

    for _ in range(n_restarts):
        idx0 = int(rng.integers(0, len(unit)))
        rays = [unit[idx0].copy()]
        for _r in range(1, k):
            dots = np.max(np.stack([unit @ r for r in rays], axis=1), axis=1)
            probs = np.clip(1.0 - dots, 0.0, None) ** 2
            s = float(probs.sum())
            nxt = int(rng.choice(len(unit), p=probs / s)) if s > 1e-9 else int(rng.integers(0, len(unit)))
            rays.append(unit[nxt].copy())
        rays_arr = np.stack(rays, axis=0)  # (k, r)

        for _it in range(20):
            proj = np.maximum(pts @ rays_arr.T, 0.0)
            assign = np.argmax(proj, axis=1)
            new_rays = rays_arr.copy()
            for j in range(k):
                mask = assign == j
                if np.sum(mask) >= 5:
                    v = pts[mask].sum(axis=0)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-8:
                        new_rays[j] = v / vn
            if np.allclose(new_rays, rays_arr, atol=1e-4):
                rays_arr = new_rays
                break
            rays_arr = new_rays

        proj = np.maximum(pts @ rays_arr.T, 0.0)
        assign = np.argmax(proj, axis=1)
        best_c = proj[np.arange(len(pts)), assign]
        recon = best_c[:, None] * rays_arr[assign]
        r2 = 1.0 - float(np.sum((pts - recon) ** 2)) / total_energy
        if r2 > best_r2:
            best_r2 = r2
            best_rays = rays_arr.copy()
            # Cosine similarity of each point to its assigned ray
            best_cos = np.max(unit @ rays_arr.T, axis=1)

    p25_cos = float(np.percentile(best_cos, 25)) if best_cos is not None else 0.0

    # For k=2: angular midpoint occupancy & radial pinch test (catches L/V-shapes cleanly!)
    mid_frac = 1.0
    r_mid_ratio = 1.0
    ray_angle_deg = 0.0
    if k == 2 and best_rays is not None:
        r0, r1 = best_rays[0], best_rays[1]
        cos_ang = float(np.clip(np.dot(r0, r1), -1.0, 1.0))
        ray_angle_deg = float(np.degrees(np.arccos(cos_ang)))
        if ray_angle_deg > 10.0:
            e1 = r0
            e2 = r1 - cos_ang * r0
            e2 = e2 / (float(np.linalg.norm(e2)) + 1e-8)
            x1 = pts @ e1
            x2 = pts @ e2
            theta = np.arctan2(x2, x1)
            theta_max = np.arccos(cos_ang)
            in_sec = (theta >= -0.15) & (theta <= theta_max + 0.15)
            if np.sum(in_sec) >= 30:
                alpha = theta[in_sec] / max(theta_max, 1e-6)
                radii = np.sqrt(x1[in_sec] ** 2 + x2[in_sec] ** 2)
                mid_m = (alpha >= 0.30) & (alpha <= 0.70)
                end_m = (alpha < 0.25) | (alpha > 0.75)
                mid_frac = float(np.mean(mid_m))
                if np.sum(mid_m) >= 5 and np.sum(end_m) >= 5:
                    r_mid_ratio = float(np.median(radii[mid_m]) / (np.median(radii[end_m]) + 1e-8))
                else:
                    r_mid_ratio = 0.0

    return {
        "cone_r2": round(float(best_r2), 4),
        "p25_cos": round(float(p25_cos), 4),
        "mid_frac": round(float(mid_frac), 4),
        "r_mid_ratio": round(float(r_mid_ratio), 4),
        "ray_angle_deg": round(float(ray_angle_deg), 1),
    }


def compute_ph_h0_h1_h2(pts_norm: np.ndarray) -> Dict[str, float]:
    """Compute H_0 cluster cliff, H_1 top-2 loops, and H_2 2D hollow cavity via Ripser."""
    dgms = ripser(pts_norm, maxdim=2)["dgms"]

    # H_0 MST bridge ratio (detects cleanly separated discrete clusters)
    h0_top2_ratio = 1.0
    if len(dgms) > 0 and len(dgms[0]) > 2:
        d0 = dgms[0]
        fin0 = d0[np.isfinite(d0[:, 1]), 1]
        if len(fin0) >= 6:
            s0 = np.sort(fin0)[::-1]
            med = float(np.median(s0[2:])) + 1e-6
            h0_top2_ratio = float(s0[1] / med)

    h1_l1, h1_l2 = 0.0, 0.0
    if len(dgms) > 1 and len(dgms[1]) > 0:
        d1 = dgms[1]
        fin1 = d1[np.isfinite(d1[:, 1])]
        if len(fin1) > 0:
            lt1 = np.sort(fin1[:, 1] - fin1[:, 0])[::-1]
            h1_l1 = float(lt1[0])
            if len(lt1) > 1:
                h1_l2 = float(lt1[1])

    h2_l1 = 0.0
    if len(dgms) > 2 and len(dgms[2]) > 0:
        d2 = dgms[2]
        fin2 = d2[np.isfinite(d2[:, 1])]
        if len(fin2) > 0:
            lt2 = np.sort(fin2[:, 1] - fin2[:, 0])[::-1]
            h2_l1 = float(lt2[0])

    return {"h0_top2_ratio": h0_top2_ratio, "h1_l1": h1_l1, "h1_l2": h1_l2, "h2_l1": h2_l1}


def scan_unified_block(
    raw_points: np.ndarray,
    active_rank: int,
    n_fps: int = 120,
    n_null: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """Full H_0/H_1/H_2 + k-Ray Imposter-Hardened scan for a block of rank `r in {1..6}`."""
    pts_r = np.ascontiguousarray(raw_points[:, :active_rank], dtype=np.float32)
    norms = np.linalg.norm(pts_r, axis=1)
    tau = float(np.percentile(norms, 5.0))
    real_cut = pts_r[norms >= tau]

    if active_rank == 1 or len(real_cut) < 60:
        return {
            "active_rank": int(active_rank),
            "n_active": int(len(pts_r)),
            "geometry_class": "1D Linear Slider",
            "imposter_flagged": False,
            "imposter_reason": "",
            "d_ext": 1.0,
            "d_int": 1.0,
            "dim_gap": 0.0,
            "geo_stretch": 1.0,
            "stretch_z": 0.0,
            "branch_ratio": 0.0,
            "h0_z": 0.0,
            "h1_l1": 0.0,
            "h1_l2": 0.0,
            "h1_z": 0.0,
            "h1_l2_z": 0.0,
            "h2_l1": 0.0,
            "h2_z": 0.0,
            "axis_ng_z": 0.0,
            "cone2_r2": 1.0,
            "cone_k_r2": 1.0,
        }

    rng = np.random.default_rng(seed)
    pts_norm, _ = preprocess_cloud(real_cut, n_fps=min(n_fps, len(real_cut) - 5), knn_k=8, trim_frac=0.04, rng=rng)

    d_ext = compute_extrinsic_dim(pts_norm)
    d_int = compute_local_pca_dim(pts_norm, k=min(18, len(pts_norm) - 2))
    geo_stretch, branch_ratio = compute_geodesic_stats(pts_norm, knn_k=min(8, len(pts_norm) - 2))
    ph = compute_ph_h0_h1_h2(pts_norm)

    dens_n = min(len(real_cut), 1800)
    real_dens = real_cut[rng.choice(len(real_cut), size=dens_n, replace=False)] if len(real_cut) > dens_n else real_cut
    axis_ng, _, axis_aniso = compute_axis_nongaussianity(real_dens)

    # Generalized k-Ray Linear-Cone Imposter Check (k=2 for L-shapes, k=active_rank for r-ray starbursts)
    fit2 = fit_k_ray_linear_cone(real_dens, k=2, n_restarts=6, seed=seed + 3)
    k_star = max(3, int(active_rank))
    fit_k = fit_k_ray_linear_cone(real_dens, k=k_star, n_restarts=6, seed=seed + 11) if active_rank >= 3 else fit2

    # Matched-rank radial-shell null calibration
    null_n = min(len(real_cut), 2500)
    nh0, nh1, nh1_2, nh2, nstr, nbr, nng = [], [], [], [], [], [], []
    for _ in range(n_null):
        nr = sample_radial_shell_null(pts_r, n_target=null_n, rng=rng)
        nn, _ = preprocess_cloud(nr, n_fps=len(pts_norm), knn_k=8, trim_frac=0.04, rng=rng)
        nph = compute_ph_h0_h1_h2(nn)
        nh0.append(nph["h0_top2_ratio"])
        nh1.append(nph["h1_l1"])
        nh1_2.append(nph["h1_l2"])
        nh2.append(nph["h2_l1"])
        ns, nb = compute_geodesic_stats(nn, knn_k=min(8, len(nn) - 2))
        nstr.append(ns)
        nbr.append(nb)
        ng_v, _, _ = compute_axis_nongaussianity(nr[:dens_n])
        nng.append(ng_v)

    h0_z = float((ph["h0_top2_ratio"] - np.mean(nh0)) / (np.std(nh0) + 0.08))
    h1_z = float((ph["h1_l1"] - np.mean(nh1)) / (np.std(nh1) + 0.015))
    h1_l2_z = float((ph["h1_l2"] - np.mean(nh1_2)) / (np.std(nh1_2) + 0.015))
    h2_z = float((ph["h2_l1"] - np.mean(nh2)) / (np.std(nh2) + 0.008))
    stretch_z = float((geo_stretch - np.mean(nstr)) / (np.std(nstr) + 0.025))
    branch_z = float((branch_ratio - np.mean(nbr)) / (np.std(nbr) + 0.015))
    ng_z = float((axis_ng - np.mean(nng)) / (np.std(nng) + 0.005))

    # --- Imposter Tests ---
    radial_span = float(np.percentile(norms[norms >= tau], 90) / (np.percentile(norms[norms >= tau], 10) + 1e-8))
    is_2ray_l_shape = (
        fit2["cone_r2"] >= 0.88
        and fit2["ray_angle_deg"] >= 35.0
        and (fit2["mid_frac"] < 0.14 or fit2["r_mid_ratio"] < 0.55)
    )
    # Tight k-ray linear starburst in 3D..6D: >=92% energy on k straight half-lines AND 75% of pts within ~20 deg of a ray
    is_kray_starburst = (
        active_rank >= 3
        and fit_k["cone_r2"] >= 0.92
        and fit_k["p25_cos"] >= 0.93
    )

    # --- Hierarchical Unified Classification ---
    imposter_flagged = False
    imposter_reason = ""
    gcls = "Unstructured / Null-Matched"

    if d_ext >= 3.1 and d_int <= 2.65 and h1_z >= 3.0 and h1_l2_z >= 2.5 and ph["h1_l2"] >= 0.25:
        gcls = "2-Torus (T2 = S1xS1)"
    elif d_ext >= 2.4 and d_int <= 2.75 and h2_z >= 3.0 and ph["h2_l1"] >= 0.08:
        gcls = "Hollow 2-Sphere (S2)"
    elif d_int <= 1.65 and h1_z >= 3.5 and geo_stretch >= 1.22:
        gcls = "Closed Ring (S1)"
    elif d_int <= 1.65 and is_2ray_l_shape and radial_span >= 2.2:
        gcls = "Packed Multi-Linear (LRH)"
        imposter_flagged = True
        imposter_reason = "2-ray L-shape imposter"
    elif h0_z >= 4.0 and ph["h0_top2_ratio"] >= 2.1:
        gcls = "Discrete Clusters"
    elif d_int <= 1.65 and stretch_z >= 2.5 and geo_stretch >= 1.25:
        if is_2ray_l_shape:
            gcls = "Packed Multi-Linear (LRH)"
            imposter_flagged = True
            imposter_reason = "2-ray L-shape imposter"
        elif is_kray_starburst or (branch_z >= 3.0 and fit_k["cone_r2"] >= 0.85):
            gcls = "Packed Multi-Linear (LRH)"
            imposter_flagged = True
            imposter_reason = f"{k_star}-ray linear starburst"
        else:
            gcls = "1D Curved Arc / Helix"
    elif 1.65 < d_int <= 2.55 and (d_ext - d_int) >= 0.45 and stretch_z >= 2.2:
        if is_kray_starburst:
            gcls = "Packed Multi-Linear (LRH)"
            imposter_flagged = True
            imposter_reason = f"{k_star}-ray linear starburst (in {active_rank}D)"
        else:
            gcls = "Curved 2D Surface (in 3D-6D)"
    elif 1.65 <= d_int <= 2.55 and d_ext <= 2.65 and (d_ext - d_int) < 0.45:
        if is_kray_starburst:
            gcls = "Packed Multi-Linear (LRH)"
            imposter_flagged = True
            imposter_reason = f"{k_star}-ray linear starburst"
        else:
            gcls = "Flat 2D Sheet / Disk"
    elif d_int > 2.55 and (stretch_z >= 2.2 or h2_z >= 2.5):
        if is_kray_starburst:
            gcls = "Packed Multi-Linear (LRH)"
            imposter_flagged = True
            imposter_reason = f"{k_star}-ray linear starburst (in {active_rank}D)"
        else:
            gcls = "Curved 3D+ Manifold"
    elif d_ext <= 1.40 and d_int <= 1.40:
        gcls = "1D Linear Slider"
    elif ng_z >= 2.5 and axis_aniso >= 1.40:
        gcls = "Packed Multi-Linear (LRH)"

    return {
        "active_rank": int(active_rank),
        "n_active": int(len(pts_r)),
        "geometry_class": gcls,
        "imposter_flagged": imposter_flagged,
        "imposter_reason": imposter_reason,
        "d_ext": round(float(d_ext), 3),
        "d_int": round(float(d_int), 3),
        "dim_gap": round(float(d_ext - d_int), 3),
        "geo_stretch": round(float(geo_stretch), 3),
        "stretch_z": round(float(stretch_z), 2),
        "branch_ratio": round(float(branch_ratio), 3),
        "h0_z": round(float(h0_z), 2),
        "h1_l1": round(float(ph["h1_l1"]), 3),
        "h1_l2": round(float(ph["h1_l2"]), 3),
        "h1_z": round(float(h1_z), 2),
        "h1_l2_z": round(float(h1_l2_z), 2),
        "h2_l1": round(float(ph["h2_l1"]), 3),
        "h2_z": round(float(h2_z), 2),
        "axis_ng_z": round(float(ng_z), 2),
        "cone2_r2": fit2["cone_r2"],
        "cone_k_r2": fit_k["cone_r2"],
    }


def _worker_scan_unified(args: Tuple[int, np.ndarray, int, int, int, int]) -> Dict[str, Any]:
    g, raw_pts, r_g, n_fps, n_null, bseed = args
    res = scan_unified_block(raw_pts, active_rank=r_g, n_fps=n_fps, n_null=n_null, seed=bseed)
    res["block_id"] = int(g)
    return res


def scan_all_unified_blocks(
    z_codes: np.ndarray,
    active_mask: np.ndarray,
    active_ranks: np.ndarray,
    min_active: int = 150,
    entity_ids: Optional[np.ndarray] = None,
    min_entities: int = 25,
    n_fps: int = 120,
    n_null: int = 6,
    seed: int = 42,
    n_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Scan all eligible adaptive-rank BSF blocks (multicore on Linux/Colab, safe single-proc on Windows)."""
    n_groups = z_codes.shape[1]
    tasks: List[Tuple[int, np.ndarray, int, int, int, int]] = []
    entity_counts: Dict[int, int] = {}

    for g in range(n_groups):
        idx = np.flatnonzero(active_mask[:, g])
        if len(idx) < min_active:
            continue
        if entity_ids is not None:
            n_ent = int(len(np.unique(entity_ids[idx])))
            if n_ent < min_entities:
                continue
            entity_counts[g] = n_ent
        r_g = int(active_ranks[g])
        pts = np.ascontiguousarray(z_codes[idx, g, :r_g], dtype=np.float32)
        tasks.append((g, pts, r_g, n_fps, n_null, seed + g * 29))

    if n_workers is None:
        if os.name == "nt":
            n_workers = 1
        else:
            n_workers = max(1, min(os.cpu_count() or 1, 8))

    if n_workers > 1 and len(tasks) >= 16:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_worker_scan_unified, tasks))
    else:
        results = [_worker_scan_unified(t) for t in tasks]

    for r in results:
        if r["block_id"] in entity_counts:
            r["n_entities"] = entity_counts[r["block_id"]]
    return sorted(results, key=lambda x: x["block_id"])
