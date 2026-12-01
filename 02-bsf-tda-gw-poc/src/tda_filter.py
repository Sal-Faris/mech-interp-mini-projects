"""Automated Topological Data Analysis (TDA) filter with radial-shell null control.

For each candidate 3D block cloud Z_g:
    1. Trim the top 4% most distant outlier points (by k=10 nearest neighbors).
    2. Farthest-Point Subsampling (FPS) to N = 200 points for uniform density.
    3. Center and rescale so the mean pairwise Euclidean distance equals 1.0.
    4. Run Persistent Homology (Ripser) up to H_2 and record lifetimes.
    5. Run 15 Monte Carlo trials from a covariance-matched Gaussian N(mu, Sigma)
       thresholded at the 5th-percentile active norm tau_g, passed through the
       exact same trim + FPS + normalize + Ripser pipeline, to compute Z_{H1}.
    6. Optionally compute validation-only diagnostic probes (never fed into PH).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ripser import ripser
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score


def trim_outliers_knn(
    points: np.ndarray,
    k: int = 10,
    trim_frac: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove the top `trim_frac` points with largest mean k-NN distance.

    Returns:
        trimmed_points: Filtered point cloud.
        keep_indices: Indices into the original `points` array.
    """
    n = len(points)
    if n <= k + 2 or trim_frac <= 0.0:
        return points, np.arange(n)

    tree = cKDTree(points)
    # Query k + 1 neighbors because index 0 is the point itself (distance 0)
    dists, _ = tree.query(points, k=k + 1)
    mean_knn_dist = dists[:, 1:].mean(axis=1)

    n_keep = max(k + 1, int(np.floor(n * (1.0 - trim_frac))))
    keep_idx = np.argsort(mean_knn_dist)[:n_keep]
    keep_idx.sort()
    return points[keep_idx], keep_idx


def farthest_point_subsample(
    points: np.ndarray,
    n_samples: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy farthest-point subsampling (FPS) for uniform geometric coverage.

    Returns:
        subsampled_points: Array of shape (min(N, n_samples), dim).
        selected_indices: Indices into `points`.
    """
    n = len(points)
    if n <= n_samples:
        return points.copy(), np.arange(n)

    if rng is None:
        rng = np.random.default_rng(0)

    selected = np.empty(n_samples, dtype=np.int64)
    selected[0] = int(rng.integers(0, n))

    # Maintain squared distance from every point to its nearest selected point
    diff = points - points[selected[0]]
    min_sq_dist = np.einsum("ij,ij->i", diff, diff)

    for i in range(1, n_samples):
        next_idx = int(np.argmax(min_sq_dist))
        selected[i] = next_idx
        diff = points - points[next_idx]
        sq_dist = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_sq_dist, sq_dist, out=min_sq_dist)

    return points[selected], selected


def normalize_cloud(points: np.ndarray) -> np.ndarray:
    """Center a point cloud and scale so mean pairwise Euclidean distance = 1.0."""
    centered = points - points.mean(axis=0, keepdims=True)
    mean_dist = float(pdist(centered).mean())
    if mean_dist < 1e-12:
        return centered
    return centered / mean_dist


def preprocess_cloud(
    points: np.ndarray,
    n_fps: int = 200,
    knn_k: int = 10,
    trim_frac: float = 0.04,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full geometry pipeline: outlier trim -> FPS -> center & scale.

    Returns:
        pts_norm: Normalized (<= n_fps, d) cloud ready for Ripser / GW.
        orig_indices: Indices into the input `points` array corresponding to pts_norm.
    """
    trimmed_pts, trim_idx = trim_outliers_knn(points, k=knn_k, trim_frac=trim_frac)
    fps_pts, fps_sub_idx = farthest_point_subsample(trimmed_pts, n_samples=n_fps, rng=rng)
    pts_norm = normalize_cloud(fps_pts)
    orig_indices = trim_idx[fps_sub_idx]
    return pts_norm, orig_indices


def compute_ph_stats(points_norm: np.ndarray, maxdim: int = 2) -> Dict[str, float]:
    """Run Ripser persistent homology and extract summary loop/void statistics."""
    dgms = ripser(points_norm, maxdim=maxdim)["dgms"]

    # H_1 (1D loops)
    dgm1 = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
    finite1 = dgm1[np.isfinite(dgm1[:, 1])] if len(dgm1) > 0 else np.empty((0, 2))
    if len(finite1) > 0:
        lifetimes1 = finite1[:, 1] - finite1[:, 0]
        order = np.argsort(lifetimes1)[::-1]
        h1_l1 = float(lifetimes1[order[0]])
        h1_l2 = float(lifetimes1[order[1]]) if len(order) > 1 else 0.0
        b1, d1 = float(finite1[order[0], 0]), float(finite1[order[0], 1])
        d1_over_b1 = float(d1 / (b1 + 1e-8))
    else:
        h1_l1, h1_l2, b1, d1, d1_over_b1 = 0.0, 0.0, 0.0, 0.0, 0.0

    # H_2 (2D voids)
    h2_l1 = 0.0
    if maxdim >= 2 and len(dgms) > 2:
        dgm2 = dgms[2]
        finite2 = dgm2[np.isfinite(dgm2[:, 1])] if len(dgm2) > 0 else np.empty((0, 2))
        if len(finite2) > 0:
            h2_l1 = float((finite2[:, 1] - finite2[:, 0]).max())

    return {
        "h1_l1": h1_l1,
        "h1_l2": h1_l2,
        "h1_b1": b1,
        "h1_d1": d1,
        "d1_over_b1": d1_over_b1,
        "h2_l1": h2_l1,
    }


def sample_radial_shell_null(
    raw_points: np.ndarray,
    n_target: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a covariance-matched Gaussian cloud with Top-K radial-shell cutoff.

    Matches:
        - empirical mean mu_hat
        - empirical covariance Sigma_hat
        - 5th-percentile active norm cutoff tau_g (keeps ||z||_2 >= tau_g)
    """
    dim = raw_points.shape[1]
    mu = raw_points.mean(axis=0)
    cov = np.cov(raw_points, rowvar=False) + 1e-6 * np.eye(dim)
    tau = float(np.percentile(np.linalg.norm(raw_points, axis=1), 5.0))

    collected: List[np.ndarray] = []
    total = 0
    batch_draw = max(n_target * 2, 1000)

    # Rejection-sample until we match n_target points above the radial cutoff
    for _ in range(25):
        cand = rng.multivariate_normal(mu, cov, size=batch_draw)
        kept = cand[np.linalg.norm(cand, axis=1) >= tau]
        if len(kept) > 0:
            collected.append(kept)
            total += len(kept)
            if total >= n_target:
                break

    if total == 0:
        return rng.multivariate_normal(mu, cov, size=n_target)

    out = np.concatenate(collected, axis=0)
    return out[:n_target]


def compute_stable_rank(points: np.ndarray) -> float:
    """Stable rank = ||X_centered||_F^2 / ||X_centered||_2^2 in [1, dim]."""
    centered = points - points.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    if len(s) == 0 or s[0] < 1e-12:
        return 0.0
    return float(np.sum(s ** 2) / (s[0] ** 2))


def evaluate_block_topology(
    raw_points: np.ndarray,
    n_fps: int = 200,
    n_null: int = 15,
    knn_k: int = 10,
    trim_frac: float = 0.04,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run full PH + covariance-matched radial-shell null scoring on one block.

    Beginner's Guide to Why Every Step Here Exists:
        1. Symmetric 5th-percentile radial cutoff (||z||_2 >= tau_g):
           Both the real active cloud and the Gaussian null drop points with
           norm below the 5th percentile `tau_g`. Why? In Phase 1A we found
           that even 1-2% low-norm Top-K leakage points near (0,0,0) get
           picked by Farthest-Point Subsampling and cut a true circle's H_1
           lifetime in half — making a real circle score LOWER than its own
           null! Applying the same cutoff to both sides keeps the test fair
           while still letting the null catch Top-K disk artifacts.
        2. 10-NN Outlier Trimming (top 4%):
           Drops isolated noise spikes outside the manifold before FPS.
        3. Farthest-Point Subsampling (FPS to N = 200) + Mean-Distance Scaling:
           Gives every block the same point count (200) and spatial scale
           (mean pairwise distance = 1.0) so Ripser lifetimes are comparable
           across blocks with different firing rates or amplitudes.
        4. Covariance-Matched Radial-Shell Null (15 Monte Carlo trials):
           Tests: "Could this loop just be a boring 2D Gaussian slab with a
           hole punched in the center by Block Top-K?" Only clouds whose H_1
           lifetime strongly exceeds this null get high Z_{H1}.
    """
    rng = np.random.default_rng(seed)

    # Symmetric 5th-percentile active norm cutoff tau_g
    norms = np.linalg.norm(raw_points, axis=1)
    tau = float(np.percentile(norms, 5.0))
    above_tau_idx = np.flatnonzero(norms >= tau)
    real_cut = raw_points[above_tau_idx]

    # 1. Real cloud: radial cutoff -> outlier trim -> FPS -> normalize -> Ripser (up to H_2)
    pts_norm, sub_idx = preprocess_cloud(
        real_cut, n_fps=n_fps, knn_k=knn_k, trim_frac=trim_frac, rng=rng
    )
    kept_idx = above_tau_idx[sub_idx]
    ph = compute_ph_stats(pts_norm, maxdim=2)

    # 2. Covariance-matched radial-shell null (15 Monte Carlo trials)
    # Match sample size (capped at 3000 for speed while preserving tail quantiles)
    null_sample_n = min(len(real_cut), 3000)
    null_l1s = np.empty(n_null, dtype=np.float64)
    sample_null_cloud: Optional[np.ndarray] = None

    for trial in range(n_null):
        null_raw = sample_radial_shell_null(raw_points, n_target=null_sample_n, rng=rng)
        null_norm, _ = preprocess_cloud(
            null_raw, n_fps=n_fps, knn_k=knn_k, trim_frac=trim_frac, rng=rng
        )
        null_ph = compute_ph_stats(null_norm, maxdim=1)
        null_l1s[trial] = null_ph["h1_l1"]
        if trial == 0:
            sample_null_cloud = null_norm

    null_mean = float(null_l1s.mean())
    null_std = float(null_l1s.std())
    h1_z = float((ph["h1_l1"] - null_mean) / (null_std + 1e-3))

    return {
        "n_active": int(len(raw_points)),
        "stable_rank": compute_stable_rank(raw_points),
        "h1_l1": ph["h1_l1"],
        "h1_l2": ph["h1_l2"],
        "d1_over_b1": ph["d1_over_b1"],
        "h2_l1": ph["h2_l1"],
        "null_h1_mean": null_mean,
        "null_h1_std": null_std,
        "h1_z": h1_z,
        "pts_norm": pts_norm,
        "kept_idx": kept_idx,
        "sample_null_cloud": sample_null_cloud,
    }


def fit_vision_diagnostic_probes(
    z_block: np.ndarray,
    image_ids: np.ndarray,
    orientations: np.ndarray,
    hues: np.ndarray,
    frequencies: np.ndarray,
    shapes: np.ndarray,
    train_image_ids: set,
) -> Dict[str, float]:
    """Validation-only probes using an image-level 75/25 split (no patch leakage).

    Never fed into Persistent Homology — strictly used to verify what semantic
    factor each discovered block represents.
    """
    is_train = np.array([int(img_id) in train_image_ids for img_id in image_ids])
    is_test = ~is_train

    if is_train.sum() < 20 or is_test.sum() < 10:
        return {
            "orient_r2": float("nan"),
            "hue_r2": float("nan"),
            "freq_r2": float("nan"),
            "shape_acc": float("nan"),
        }

    x_tr, x_te = z_block[is_train], z_block[is_test]

    # Orientation: 2*theta is periodic on [0, 2*pi)
    y_ori = np.column_stack([np.cos(2.0 * orientations), np.sin(2.0 * orientations)])
    ori_model = Ridge(alpha=1.0).fit(x_tr, y_ori[is_train])
    orient_r2 = float(r2_score(y_ori[is_test], ori_model.predict(x_te)))

    # Hue: phi is periodic on [0, 2*pi)
    y_hue = np.column_stack([np.cos(hues), np.sin(hues)])
    hue_model = Ridge(alpha=1.0).fit(x_tr, y_hue[is_train])
    hue_r2 = float(r2_score(y_hue[is_test], hue_model.predict(x_te)))

    # Spatial frequency: scalar 1D interval
    freq_model = Ridge(alpha=1.0).fit(x_tr, frequencies[is_train])
    freq_r2 = float(r2_score(frequencies[is_test], freq_model.predict(x_te)))

    # Discrete shape: 4-class linear classifier
    y_shp_tr, y_shp_te = shapes[is_train], shapes[is_test]
    if len(np.unique(y_shp_tr)) < 2:
        shape_acc = 0.25
    else:
        shp_model = LogisticRegression(max_iter=500).fit(x_tr, y_shp_tr)
        shape_acc = float(accuracy_score(y_shp_te, shp_model.predict(x_te)))

    return {
        "orient_r2": orient_r2,
        "hue_r2": hue_r2,
        "freq_r2": freq_r2,
        "shape_acc": shape_acc,
    }


def score_all_blocks(
    z_codes: np.ndarray,
    active_mask: np.ndarray,
    min_active: int = 150,
    image_ids: Optional[np.ndarray] = None,
    min_images: int = 30,
    vision_labels: Optional[Dict[str, np.ndarray]] = None,
    n_fps: int = 200,
    n_null: int = 15,
    seed: int = 42,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run the full TDA filter over all eligible blocks and rank by Z_{H1}.

    Args:
        z_codes: (N, n_groups, 3) sparse block codes.
        active_mask: (N, n_groups) boolean mask.
        min_active: Minimum active points required to analyze a block.
        image_ids: Optional (N,) array of image indices (for vision PoC).
        min_images: Minimum distinct images required when image_ids is provided.
        vision_labels: Optional dict with keys "orientation", "hue", "frequency", "shape".
    """
    n_groups = z_codes.shape[1]

    # Build a single consistent image-level 75/25 split for all vision probes
    train_image_ids: set = set()
    if image_ids is not None:
        unique_imgs = np.unique(image_ids)
        split_rng = np.random.default_rng(seed)
        perm_imgs = split_rng.permutation(unique_imgs)
        n_train = int(round(0.75 * len(perm_imgs)))
        train_image_ids = set(int(i) for i in perm_imgs[:n_train])

    results: List[Dict[str, Any]] = []
    for g in range(n_groups):
        idx = np.flatnonzero(active_mask[:, g])
        if len(idx) < min_active:
            continue

        n_distinct_imgs = None
        if image_ids is not None:
            n_distinct_imgs = int(len(np.unique(image_ids[idx])))
            if n_distinct_imgs < min_images:
                continue

        raw_pts = z_codes[idx, g, :]
        topo = evaluate_block_topology(
            raw_pts,
            n_fps=n_fps,
            n_null=n_null,
            seed=seed + g * 31,
        )
        # Map kept_idx back to indices in the full dataset
        topo["block_id"] = int(g)
        topo["dataset_indices"] = idx[topo["kept_idx"]]
        topo["all_active_indices"] = idx
        if n_distinct_imgs is not None:
            topo["n_images"] = n_distinct_imgs

        # Validation-only semantic probes (for Phase 1B)
        if vision_labels is not None and image_ids is not None:
            probes = fit_vision_diagnostic_probes(
                z_block=raw_pts,
                image_ids=image_ids[idx],
                orientations=vision_labels["orientation"][idx],
                hues=vision_labels["hue"][idx],
                frequencies=vision_labels["frequency"][idx],
                shapes=vision_labels["shape"][idx],
                train_image_ids=train_image_ids,
            )
            topo.update(probes)

        results.append(topo)

    results.sort(key=lambda r: r["h1_z"], reverse=True)
    if verbose:
        print(f"  [TDA] Scored {len(results)}/{n_groups} eligible blocks.")
    return results
