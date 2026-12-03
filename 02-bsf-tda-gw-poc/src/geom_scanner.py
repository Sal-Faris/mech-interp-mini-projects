"""Null-calibrated multi-shape geometric scanner for de-superposed BSF subspaces.

Upgrades the Phase 1 loop-only detector (`tda_filter.py`) into a lean 5-metric
geometric fingerprint scanner that works on any block dimension b >= 2 (e.g.,
b = 3 or b = 4) and classifies every active subspace into a clean 9-class
shape taxonomy:

    1. Extrinsic Dimension (d_ext):
       Participation ratio (sum s_i^2)^2 / sum s_i^4 of the cloud's singular
       values — measures how many straight linear axes the cloud occupies.
    2. Local Intrinsic Dimension (d_int):
       Median Local PCA participation ratio at k = 20 nearest FPS neighbors —
       measures how many local degrees of freedom an "ant" walking ON the shape
       has (1 on a line/arc/circle/helix, 2 on a flat sheet/disk).
    3. Null-Calibrated Geodesic Stretch & Branching (geo_stretch, branch_ratio):
       95th-percentile ratio of k-NN shortest-path distance to straight-line
       Euclidean distance plus off-backbone branch prominence, calibrated
       against the covariance-matched radial-shell null. Separates smooth curved
       arcs and 3D helices from Y-shaped branching starbursts.
    4. Null-Calibrated Persistent Homology (H_0 cluster gap & H_1 loop z-score):
       Separates discrete clusters (H_0 MST bridge cliff) and closed loops
       (H_1 lifetime) from Block Top-K radial-shell artifacts.
    5. Null-Calibrated Directional Non-Gaussianity (axis_nongauss, axis_nongauss_z):
       Whitens the active cloud and scans Hyvarinen's bounded negentropy across
       128 unit directions on the hemisphere (compared against the radial-shell
       null of identical sample size). Separates Packed 1D Linear Features (LRH:
       2-3 sparse/ReLU axes sharing one 3D block) from genuinely Unstructured /
       Null-Matched Gaussian blobs.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from ripser import ripser
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (
    connected_components,
    minimum_spanning_tree,
    shortest_path,
)
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from src.tda_filter import (
    compute_stable_rank,
    preprocess_cloud,
    sample_radial_shell_null,
)

# Single source of truth for the 9-family calibrated geometric taxonomy
CLASS_ORDER: List[str] = [
    "Closed Ring (S1)",
    "Helix / 3D Curve",
    "Curved Arc",
    "Branching / Starburst",
    "2D Sheet / Disk",
    "Discrete Clusters",
    "Linear Slider",
    "Packed Linear (LRH)",
    "Unstructured / Null-Matched",
]

CLASS_COLORS: Dict[str, str] = {
    "Closed Ring (S1)": "#e53e3e",
    "Helix / 3D Curve": "#805ad5",
    "Curved Arc": "#dd6b20",
    "Branching / Starburst": "#d69e2e",
    "2D Sheet / Disk": "#3182ce",
    "Discrete Clusters": "#38a169",
    "Linear Slider": "#319795",
    "Packed Linear (LRH)": "#b794f4",
    "Unstructured / Null-Matched": "#a0aec0",
}


def compute_extrinsic_dim(points: np.ndarray) -> float:
    """Participation ratio = (sum s_i^2)^2 / sum s_i^4 in [1, dim].

    Gives exact 1.0 for a 1D line, 2.0 for a uniform 2D circle/square,
    3.0 for an isotropic 3D cloud, and handles mild ellipticity more smoothly
    than raw stable rank.
    """
    centered = points - points.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    e = s ** 2
    denom = float(np.sum(e ** 2))
    if denom < 1e-20:
        return 0.0
    return float((np.sum(e) ** 2) / denom)


def compute_local_pca_dim(points_norm: np.ndarray, k: int = 20) -> float:
    """Median local PCA participation ratio across k-nearest-neighbor patches.

    Beginner's Intuition (Why Local PCA instead of Levina-Bickel / TwoNN?):
        In our Step 0 calibration we empirically discovered that Levina-Bickel
        MLE fails on noisy 1D curves (giving d_int ~ 2.5 on a straight 1D line!)
        because nearest-neighbor log-ratios measure the 3D Gaussian noise tube
        rather than the manifold.

        Local PCA takes the k = 20 nearest FPS points around each point (about
        10% of the cloud), computes their covariance eigenvalues, and takes the
        participation ratio. Since noise variance scales as sigma^2 (tiny) while
        manifold tangent variance is large, Local PCA gives ~1.1 on a noisy 1D
        circle/helix, ~1.3 on an open arc, and ~1.95 on a flat 2D sheet!
    """
    n = len(points_norm)
    k_eff = min(k, max(4, n))
    tree = cKDTree(points_norm)
    _, indices = tree.query(points_norm, k=k_eff)

    # Vectorized batched SVD across all n neighborhoods: (n, k_eff, b) -> 10x faster
    nb = points_norm[indices]
    nb = nb - nb.mean(axis=1, keepdims=True)
    s = np.linalg.svd(nb, compute_uv=False)  # (n, min(k_eff, b))
    e = s ** 2
    denom = np.sum(e ** 2, axis=1)
    num = np.sum(e, axis=1) ** 2
    local_dims = np.where(denom > 1e-20, num / np.maximum(denom, 1e-20), 1.0)
    return float(np.median(local_dims))


def compute_geodesic_stats(points: np.ndarray, knn_k: int = 8) -> Tuple[float, float]:
    """Compute (geo_stretch, branch_ratio) from the undirected k-NN geodesic graph.

    1. `geo_stretch`: 95th-percentile ratio of k-NN shortest-path distance to
       Euclidean distance (for pairs >= 25% of median Euclidean distance).
       Spikes on curved arcs, horseshoes, circles, and helices.

    2. `branch_ratio`: Off-backbone branch prominence in [0, 0.5+].
       Finds the geodesic diameter endpoints (A, B), traces the shortest path
       (backbone) between A and B, and measures:
           max_i min_{v in backbone} d_geo(i, v)  /  d_geo(A, B)
       - Straight line or smooth U-curve/horseshoe: every point sits near the
         main backbone -> branch_ratio is small (~0.08 - 0.22).
       - 3-arm Y-branch / starburst: the 3rd arm sticks far out perpendicular
         to the A-B backbone -> branch_ratio is large (~0.32 - 0.50).
    """
    n = len(points)
    c_euc = cdist(points, points, metric="euclidean")

    # Fast exact k-NN graph directly from c_euc (avoids 100ms sklearn wrapper overhead!)
    k_eff = min(knn_k, max(2, n - 1))
    c_no_self = c_euc.copy()
    np.fill_diagonal(c_no_self, np.inf)
    nbr_cols = np.argpartition(c_no_self, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.repeat(np.arange(n), k_eff)
    cols = nbr_cols.ravel()
    weights = c_euc[rows, cols]
    knn = csr_matrix((weights, (rows, cols)), shape=(n, n))
    graph = knn.maximum(knn.T)

    # Guarantee connectivity via MST only if the k-NN graph is disconnected
    n_comp, _ = connected_components(graph, directed=False)
    if n_comp > 1:
        mst = minimum_spanning_tree(c_euc)
        graph = graph.maximum(mst.maximum(mst.T))

    c_geo, predecessors = shortest_path(graph, directed=False, return_predecessors=True)

    # --- Metric A: 95th-percentile geodesic-to-Euclidean stretch ---
    tri_i, tri_j = np.triu_indices(n, k=1)
    euc_vals = c_euc[tri_i, tri_j]
    geo_vals = c_geo[tri_i, tri_j]
    min_sep = 0.25 * float(np.median(euc_vals))
    valid = euc_vals >= max(min_sep, 1e-8)
    stretch = float(np.percentile(geo_vals[valid] / euc_vals[valid], 95.0)) if np.any(valid) else 1.0

    # --- Metric B: Off-backbone branch ratio ---
    # Diameter endpoints (A, B) with longest shortest-path distance
    end_a, end_b = np.unravel_index(int(np.argmax(c_geo)), c_geo.shape)
    geo_diam = float(c_geo[end_a, end_b])
    if geo_diam < 1e-12:
        return stretch, 0.0

    # Reconstruct nodes on the shortest-path backbone from A to B
    backbone = [int(end_b)]
    cur = int(end_b)
    for _ in range(n):
        nxt = int(predecessors[end_a, cur])
        if nxt < 0 or nxt == cur:
            break
        backbone.append(nxt)
        cur = nxt
        if cur == int(end_a):
            break

    # 95th-percentile geodesic distance from any point to the closest backbone node
    dist_to_backbone = c_geo[:, backbone].min(axis=1)
    branch_ratio = float(np.percentile(dist_to_backbone, 95.0) / geo_diam)
    return stretch, branch_ratio


def compute_geodesic_stretch(points: np.ndarray, knn_k: int = 8) -> float:
    """Convenience wrapper returning only `geo_stretch`."""
    stretch, _ = compute_geodesic_stats(points, knn_k=knn_k)
    return stretch


def compute_ph_h0_h1(points_norm: np.ndarray) -> Dict[str, float]:
    """Compute H_0 cluster-gap statistics and H_1 loop statistics via Ripser."""
    dgms = ripser(points_norm, maxdim=1)["dgms"]

    # --- H_0 (discrete cluster separation from MST edge-length cliff) ---
    dgm0 = dgms[0]
    finite0 = dgm0[np.isfinite(dgm0[:, 1]), 1]  # All finite H_0 births are 0
    if len(finite0) >= 10:
        edges_desc = np.sort(finite0)[::-1]
        # Median intra-cluster edge length (robust baseline scale)
        med_edge = float(np.median(edges_desc))
        # Use 2nd-largest bridge (robust to a single 2-piece Top-K split on a 1D line)
        # AND largest bridge so 2-cluster vs 3+ cluster structures are both visible
        h0_top1_ratio = float(edges_desc[0] / max(med_edge, 1e-8))
        h0_top2_ratio = float(edges_desc[1] / max(med_edge, 1e-8))
        # Relative cliff drop across top-6 bridges (high when K discrete islands exist)
        h0_top3_mean = float(edges_desc[:3].mean() / max(med_edge, 1e-8))
    else:
        h0_top1_ratio, h0_top2_ratio, h0_top3_mean = 1.0, 1.0, 1.0

    # --- H_1 (1D closed loops) ---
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
        h1_l1, h1_l2, d1_over_b1 = 0.0, 0.0, 0.0

    return {
        "h0_top1_ratio": h0_top1_ratio,
        "h0_top2_ratio": h0_top2_ratio,
        "h0_top3_mean": h0_top3_mean,
        "h1_l1": h1_l1,
        "h1_l2": h1_l2,
        "d1_over_b1": d1_over_b1,
    }


def _hemisphere_directions(dim: int, n_dirs: int = 128) -> np.ndarray:
    """Return `n_dirs` deterministic unit vectors covering the hemisphere in R^dim.

    For dim == 3, uses a golden-angle Fibonacci lattice on the upper hemisphere
    (covers every direction to within ~10 deg with zero random jitter). For other
    dimensions, uses coordinate axes + a fixed deterministic Sobol-like draw.
    """
    if dim == 3:
        idx = np.arange(n_dirs, dtype=np.float64) + 0.5
        z = idx / float(n_dirs)  # uniform in (0, 1) -> upper hemisphere
        r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        theta = golden_angle * idx
        return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])

    rng = np.random.default_rng(12345 + dim)
    vecs = rng.normal(0.0, 1.0, size=(max(n_dirs - dim, 1), dim))
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    return np.vstack([np.eye(dim, dtype=np.float64), vecs])


_DIR_CACHE: Dict[int, np.ndarray] = {}


def compute_axis_nongaussianity(points: np.ndarray, n_dirs: int = 128) -> Tuple[float, float, float]:
    """Measure strongest directional 1D non-Gaussianity after whitening in R^b.

    Beginner's Intuition (Why this catches Packed 1D Linear Features / LRH):
        Suppose 2 or 3 independent sparse/ReLU 1D linear features get packed into
        one 3D BSF block to save dictionary slots. Together they form a 3D cloud
        with no holes and low geodesic stretch — so shape-only tests mistake them
        for a boring "Gaussian blob"!

        However, after whitening (making covariance = Identity), a true Gaussian
        blob looks Gaussian along EVERY 1D direction (negentropy ~ 0). By contrast,
        packed sparse/rectified linear features concentrate along specific axes/rays,
        so projecting onto those axes yields HUGE bounded negentropy (Hyvarinen's
        classic FastICA contrast):
            J(u) = k1 * E[u * exp(-u^2/2)]^2  +  k2 * (E[exp(-u^2/2)] - 1/sqrt(2))^2
        - Term 1 catches asymmetric / one-sided ReLU rays.
        - Term 2 catches both heavy-tailed sparse spikes and flat bounded boxes.
        - Both terms are bounded, so a single outlier can never blow them up!
        Comparing against the covariance-matched radial-shell null of the EXACT
        same sample size cancels out any hollow-center Top-K artifact.

    Returns:
        axis_nongauss: Max directional negentropy J(u) across the hemisphere.
        axis_skew_frac: Fraction of peak J(u) coming from odd asymmetry (ReLU rays).
        axis_aniso: Ratio max(J) / median(J) — high when specific linear axes stand out.
    """
    n, dim = points.shape
    if n < 20 or dim < 2:
        return 0.0, 0.0, 1.0

    centered = points.astype(np.float64) - np.mean(points, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    # Keep only axes carrying meaningful variance (> 2.25% of top PC variance).
    # Ignoring tiny noise axes (s < 0.15 * s[0]) prevents whitening from amplifying
    # tiny 3rd-axis interference on flat 2D clouds by 30x!
    active = s > (0.15 * max(float(s[0]), 1e-12))
    if int(np.sum(active)) < 2:
        return 0.0, 0.0, 1.0

    # Rows of whitened = U * sqrt(n), which has exact mean 0 and covariance I_k
    whitened = u[:, active] * np.sqrt(float(n))
    eff_dim = whitened.shape[1]

    if eff_dim not in _DIR_CACHE:
        _DIR_CACHE[eff_dim] = _hemisphere_directions(eff_dim, n_dirs=n_dirs)
    dirs = _DIR_CACHE[eff_dim]

    proj = whitened @ dirs.T  # (n, n_dirs), each column has exact mean 0 & var 1
    exp_half = np.exp(-0.5 * (proj ** 2))

    # Hyvarinen (1998) exact two-term bounded negentropy constants
    k1 = 36.0 / (8.0 * np.sqrt(3.0) - 9.0)       # ~7.413
    k2 = 24.0 / (16.0 * np.sqrt(3.0) - 27.0)     # ~33.66
    odd_j = k1 * (np.mean(proj * exp_half, axis=0) ** 2)
    even_j = k2 * ((np.mean(exp_half, axis=0) - (1.0 / np.sqrt(2.0))) ** 2)
    total_j = odd_j + even_j

    best_i = int(np.argmax(total_j))
    peak = float(total_j[best_i])
    skew_frac = float(odd_j[best_i] / max(peak, 1e-12))
    aniso = float(peak / (float(np.median(total_j)) + 1e-4))
    return peak, skew_frac, aniso


def classify_geometry(metrics: Dict[str, float]) -> str:
    """Assign a clean geometric family label from null-calibrated invariants.

    Decision hierarchy (every nontrivial class must clear its null control):
        1. Linear Slider:         Global extrinsic dim ~ 1D and low geodesic stretch.
        2. Discrete Clusters:     Strong null-calibrated H_0 MST bridge cliff.
        3. Helix / 3D Curve:      Extreme geodesic stretch (> 2.2, far past a circle's
                                  theoretical pi/2 = 1.57 limit) + low local dim in 3D+.
        4. Closed Ring (S1):      Strong null-calibrated macroscopic H_1 loop.
        5. Curved Arc / Branching:Strong null-calibrated geodesic stretch without a closed loop;
                                  split by off-backbone branch_ratio (< 0.25 vs >= 0.25).
        6. 2D Sheet / Disk:       Planar 2D (d_ext ~ 2, low stretch) with non-Gaussian
                                  radial density profile (|kurtosis_z| >= 2.5).
        7. Packed Linear (LRH):   Filled 2D/3D cloud whose whitened directional negentropy
                                  strongly exceeds the radial-shell null — signature of
                                  2-3 sparse/ReLU 1D linear features sharing one 3D block.
        8. Unstructured / Null-Matched: Matches covariance-matched Top-K Gaussian null
                                  across all geometric, topological, and ICA tests.
    """
    h1_l1 = metrics["h1_l1"]
    h1_z = metrics["h1_z"]
    d1_b1 = metrics["d1_over_b1"]
    h0_z = metrics["h0_z"]
    h0_top2 = metrics["h0_top2_ratio"]
    stretch = metrics["geo_stretch"]
    stretch_z = metrics["stretch_z"]
    d_ext = metrics["d_ext"]

    # 1. Straight 1D Linear Slider
    if d_ext <= 1.30 and stretch < 1.25:
        return "Linear Slider"

    # 2. Discrete Clusters (multiple separated islands beyond radial-shell null)
    if h0_z >= 5.0 and h0_top2 >= 3.5:
        return "Discrete Clusters"

    # 3. Helix / 3D Multi-Turn Curve (stretch >> pi/2 of a flat circle, single thin backbone)
    if stretch >= 2.20 and stretch_z >= 5.0 and d_ext >= 2.20 and metrics.get("branch_ratio", 0.0) <= 0.25:
        return "Helix / 3D Curve"

    # 4. Closed Loop (S^1) — requires macroscopic loop above radial-shell null
    # AND genuine geodesic detour (stretch >= 1.22; ideal circle is pi/2 = 1.57,
    # whereas a flat 2D square with a small Top-K origin dimple has stretch ~ 1.13).
    if h1_z >= 3.5 and h1_l1 >= 0.35 and d1_b1 >= 3.0 and stretch >= 1.22:
        return "Closed Ring (S1)"

    # 5. Open Curved Arc vs 3+ Arm Branching / Starburst (both have high geodesic stretch!)
    if stretch_z >= 3.0 and stretch >= 1.18:
        if metrics.get("branch_ratio", 0.0) >= 0.25:
            return "Branching / Starburst"
        return "Curved Arc"

    # 6. Structured 2D Sheet / Disk
    if 1.55 <= d_ext <= 2.35 and stretch < 1.30 and abs(metrics["kurtosis_z"]) >= 2.5:
        return "2D Sheet / Disk"

    # 7. Packed Linear (LRH): 2-3 sparse/rectified 1D linear features packed into one 3D block.
    # Requires BOTH strong negentropy above the radial-shell null AND directional anisotropy
    # (max/median >= 1.5) so isotropic radial-shell Top-K truncations can never false-positive!
    if (
        metrics.get("axis_nongauss_z", 0.0) >= 3.5
        and metrics.get("axis_nongauss", 0.0) >= 0.06
        and metrics.get("axis_aniso", 1.0) >= 1.50
    ):
        return "Packed Linear (LRH)"

    # 8. Genuinely matches the covariance-matched Top-K Gaussian radial-shell null
    return "Unstructured / Null-Matched"


def _radial_kurtosis_stat(points_norm: np.ndarray) -> float:
    """Excess kurtosis of squared norms — negative for uniform bounded sheets/disks,
    near 0 or positive for heavy-tailed Gaussian blobs."""
    r2 = np.sum(points_norm ** 2, axis=1)
    mu = float(np.mean(r2))
    var = float(np.var(r2))
    if var < 1e-12:
        return 0.0
    m4 = float(np.mean((r2 - mu) ** 4))
    return float(m4 / (var ** 2) - 3.0)


def scan_block_geometry(
    raw_points: np.ndarray,
    n_fps: int = 200,
    n_null: int = 15,
    knn_k_trim: int = 10,
    knn_k_geo: int = 8,
    knn_k_id: int = 20,
    trim_frac: float = 0.04,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute the full null-calibrated 4-metric geometric fingerprint for one block."""
    rng = np.random.default_rng(seed)

    # Symmetric 5th-percentile radial cutoff (applied identically to real & null)
    norms = np.linalg.norm(raw_points, axis=1)
    tau = float(np.percentile(norms, 5.0))
    above_tau_idx = np.flatnonzero(norms >= tau)
    real_cut = raw_points[above_tau_idx]

    # Real cloud preprocessing: trim top 4% outliers -> FPS(200) -> mean-dist=1
    pts_norm, sub_idx = preprocess_cloud(
        real_cut, n_fps=n_fps, knn_k=knn_k_trim, trim_frac=trim_frac, rng=rng
    )
    kept_idx = above_tau_idx[sub_idx]

    # Real cloud invariants
    d_ext = compute_extrinsic_dim(pts_norm)
    s_rank = compute_stable_rank(real_cut)
    d_int = compute_local_pca_dim(pts_norm, k=knn_k_id)
    geo_stretch, branch_ratio = compute_geodesic_stats(pts_norm, knn_k=knn_k_geo)
    ph = compute_ph_h0_h1(pts_norm)
    kurt = _radial_kurtosis_stat(pts_norm)

    # Directional non-Gaussianity (density-sensitive! Run on uniform random subsample
    # of `real_cut`, NEVER on FPS, matched to the EXACT same sample size in the null!)
    dens_n = min(len(real_cut), 1500)
    if len(real_cut) > dens_n:
        real_dens = real_cut[rng.choice(len(real_cut), size=dens_n, replace=False)]
    else:
        real_dens = real_cut
    axis_ng, axis_skew_frac, axis_aniso = compute_axis_nongaussianity(real_dens)

    # 15 Monte Carlo covariance-matched radial-shell null trials
    null_sample_n = min(len(real_cut), 3000)
    null_h1 = np.empty(n_null, dtype=np.float64)
    null_h0 = np.empty(n_null, dtype=np.float64)
    null_stretch = np.empty(n_null, dtype=np.float64)
    null_branch = np.empty(n_null, dtype=np.float64)
    null_d_int = np.empty(n_null, dtype=np.float64)
    null_kurt = np.empty(n_null, dtype=np.float64)
    null_ng = np.empty(n_null, dtype=np.float64)

    for trial in range(n_null):
        null_raw = sample_radial_shell_null(raw_points, n_target=null_sample_n, rng=rng)
        null_norm, _ = preprocess_cloud(
            null_raw, n_fps=n_fps, knn_k=knn_k_trim, trim_frac=trim_frac, rng=rng
        )
        n_ph = compute_ph_h0_h1(null_norm)
        null_h1[trial] = n_ph["h1_l1"]
        null_h0[trial] = n_ph["h0_top2_ratio"]
        n_str, n_br = compute_geodesic_stats(null_norm, knn_k=knn_k_geo)
        null_stretch[trial] = n_str
        null_branch[trial] = n_br
        null_d_int[trial] = compute_local_pca_dim(null_norm, k=knn_k_id)
        null_kurt[trial] = _radial_kurtosis_stat(null_norm)
        # Exact matched sample size `dens_n` for fair finite-sample negentropy variance
        n_ng, _, _ = compute_axis_nongaussianity(null_raw[:dens_n])
        null_ng[trial] = n_ng

    h1_z = float((ph["h1_l1"] - null_h1.mean()) / (null_h1.std() + 1e-3))
    h0_z = float((ph["h0_top2_ratio"] - null_h0.mean()) / (null_h0.std() + 0.05))
    stretch_z = float((geo_stretch - null_stretch.mean()) / (null_stretch.std() + 0.02))
    branch_z = float((branch_ratio - null_branch.mean()) / (null_branch.std() + 0.01))
    kurtosis_z = float((kurt - null_kurt.mean()) / (null_kurt.std() + 0.05))
    axis_nongauss_z = float((axis_ng - null_ng.mean()) / (null_ng.std() + 0.005))

    metrics: Dict[str, Any] = {
        "n_active": int(len(raw_points)),
        "d_ext": float(d_ext),
        "stable_rank": float(s_rank),
        "d_int": float(d_int),
        "dim_gap": float(d_ext - d_int),
        "null_d_int_mean": float(null_d_int.mean()),
        "geo_stretch": float(geo_stretch),
        "null_stretch_mean": float(null_stretch.mean()),
        "stretch_z": float(stretch_z),
        "branch_ratio": float(branch_ratio),
        "null_branch_mean": float(null_branch.mean()),
        "branch_z": float(branch_z),
        "h0_top1_ratio": float(ph["h0_top1_ratio"]),
        "h0_top2_ratio": float(ph["h0_top2_ratio"]),
        "null_h0_mean": float(null_h0.mean()),
        "h0_z": float(h0_z),
        "h1_l1": float(ph["h1_l1"]),
        "null_h1_mean": float(null_h1.mean()),
        "h1_z": float(h1_z),
        "d1_over_b1": float(ph["d1_over_b1"]),
        "kurtosis_z": float(kurtosis_z),
        "axis_nongauss": float(axis_ng),
        "null_axis_nongauss_mean": float(null_ng.mean()),
        "axis_nongauss_z": float(axis_nongauss_z),
        "axis_skew_frac": float(axis_skew_frac),
        "axis_aniso": float(axis_aniso),
    }
    metrics["geometry_class"] = classify_geometry(metrics)
    metrics["pts_norm"] = pts_norm
    metrics["kept_idx"] = kept_idx
    return metrics


def compute_subspace_affinity_matrix(decoder_np: np.ndarray) -> np.ndarray:
    """Compute pairwise Grassmannian subspace affinity Omega_gh = ||D_g D_h^T||_F / sqrt(b).

    Value is 1.0 when two blocks span the exact same subspace and 0.0 when they
    are completely orthogonal. Useful for detecting feature splitting across blocks.
    """
    n_groups, b, _ = decoder_np.shape
    # Pairwise inner products: (G, b, d) x (H, b, d) -> (G, H, b, b)
    overlaps = np.einsum("gbd,hcd->ghbc", decoder_np, decoder_np)
    frob = np.sqrt(np.sum(overlaps ** 2, axis=(2, 3)))
    return (frob / np.sqrt(float(b))).astype(np.float32)


def _scan_one_block_worker(args: Tuple[int, np.ndarray, Optional[int], int, int, int]) -> Dict[str, Any]:
    """Top-level multiprocessing worker (picklable on Windows) for one BSF block."""
    g, raw_pts, n_distinct_imgs, n_fps, n_null, block_seed = args
    entry = scan_block_geometry(
        raw_pts,
        n_fps=n_fps,
        n_null=n_null,
        seed=block_seed,
    )
    entry["block_id"] = int(g)
    if n_distinct_imgs is not None:
        entry["n_images"] = n_distinct_imgs
    return entry


def scan_all_blocks(
    z_codes: np.ndarray,
    active_mask: np.ndarray,
    min_active: int = 150,
    image_ids: Optional[np.ndarray] = None,
    min_images: int = 30,
    n_fps: int = 200,
    n_null: int = 15,
    seed: int = 42,
    n_workers: Optional[int] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run the full 5-metric geometric scanner across all eligible BSF blocks.

    Uses multiprocessing (`ProcessPoolExecutor`) automatically when scanning
    >= 16 blocks on multi-core CPUs for a ~4x-5x speedup over single-threaded
    Ripser/geodesic scanning while keeping exact per-block deterministic seeds.
    """
    n_groups = z_codes.shape[1]
    tasks: List[Tuple[int, np.ndarray, Optional[int], int, int, int]] = []
    idx_by_block: Dict[int, np.ndarray] = {}

    for g in range(n_groups):
        idx = np.flatnonzero(active_mask[:, g])
        if len(idx) < min_active:
            continue

        n_distinct_imgs = None
        if image_ids is not None:
            n_distinct_imgs = int(len(np.unique(image_ids[idx])))
            if n_distinct_imgs < min_images:
                continue

        raw_pts = np.ascontiguousarray(z_codes[idx, g, :], dtype=np.float32)
        idx_by_block[int(g)] = idx
        tasks.append((int(g), raw_pts, n_distinct_imgs, n_fps, n_null, seed + g * 31))

    if n_workers is None:
        # On Windows (`spawn`), multiprocessing re-imports torch CUDA DLLs per worker
        # and can exhaust the pagefile; default to 1 on Windows, multicore on Linux/macOS.
        if os.name == "nt":
            n_workers = 1
        else:
            cpu_n = os.cpu_count() or 1
            n_workers = min(6, max(1, cpu_n - 2)) if len(tasks) >= 16 else 1

    results: List[Dict[str, Any]] = []
    if n_workers > 1 and len(tasks) >= 16:
        if verbose:
            print(f"  [Scanner] Scanning {len(tasks)}/{n_groups} eligible blocks across {n_workers} CPU workers...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for done_i, entry in enumerate(pool.map(_scan_one_block_worker, tasks, chunksize=4), start=1):
                g = int(entry["block_id"])
                idx = idx_by_block[g]
                entry["dataset_indices"] = idx[entry["kept_idx"]]
                entry["all_active_indices"] = idx
                results.append(entry)
                if verbose and (done_i % 64 == 0 or done_i == len(tasks)):
                    print(f"  [Scanner] Progress: {done_i}/{len(tasks)} eligible blocks scanned", flush=True)
    else:
        for done_i, task in enumerate(tasks, start=1):
            entry = _scan_one_block_worker(task)
            g = int(entry["block_id"])
            idx = idx_by_block[g]
            entry["dataset_indices"] = idx[entry["kept_idx"]]
            entry["all_active_indices"] = idx
            results.append(entry)
            if verbose and (done_i % 64 == 0 or done_i == len(tasks)):
                print(f"  [Scanner] Progress: {done_i}/{len(tasks)} eligible blocks scanned", flush=True)

    # Sort by "most geometrically nontrivial" score (max of h1_z, stretch_z, h0_z)
    results.sort(
        key=lambda r: max(r["h1_z"], r["stretch_z"], r["h0_z"]),
        reverse=True,
    )
    if verbose:
        counts: Dict[str, int] = {}
        for r in results:
            cls = r["geometry_class"]
            counts[cls] = counts.get(cls, 0) + 1
        print(f"  [Scanner] Classified {len(results)}/{n_groups} eligible blocks: {counts}", flush=True)
    return results
