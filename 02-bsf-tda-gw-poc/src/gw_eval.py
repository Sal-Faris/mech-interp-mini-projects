"""Unpaired multi-start Gromov-Wasserstein (GW) optimal transport evaluation.

Given two 3D point clouds X and Y (with zero sample pairing):
    1. Shuffle both point clouds independently so no alignment leaks in.
    2. Build normalized pairwise Euclidean (C_euc) and k-NN geodesic (C_geo)
       distance matrices, each normalized so its mean entry equals 1.0.
    3. Run POT's gromov_wasserstein from 10 randomized doubly-stochastic
       initial couplings G0 (via Sinkhorn row/column scaling) and keep the
       minimum GW discrepancy and its coupling matrix pi*.
    4. For two cyclic manifolds (orientation 2*theta and hue phi), evaluate
       circular order preservation up to optimal rotation delta and flip s.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import ot
from scipy.sparse.csgraph import (
    connected_components,
    minimum_spanning_tree,
    shortest_path,
)
from scipy.spatial.distance import cdist
from sklearn.neighbors import kneighbors_graph


def compute_distance_matrices(
    points: np.ndarray,
    knn_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean-normalized Euclidean and k-NN geodesic distance matrices.

    If the k-NN graph has disconnected components (e.g. discrete clusters),
    minimum spanning tree (MST) edges are added so all geodesic distances
    stay finite without distorting local manifold geometry.
    """
    n = len(points)
    c_euc_raw = cdist(points, points, metric="euclidean")

    # Build symmetric undirected k-NN graph
    k_eff = min(knn_k, max(1, n - 1))
    knn_graph = kneighbors_graph(
        points, n_neighbors=k_eff, mode="distance", include_self=False
    )
    graph = knn_graph.maximum(knn_graph.T)

    # Guarantee connectivity via MST only if k-NN graph is disconnected
    n_comp, _ = connected_components(graph, directed=False)
    if n_comp > 1:
        mst = minimum_spanning_tree(c_euc_raw)
        mst_sym = mst.maximum(mst.T)
        graph = graph.maximum(mst_sym)

    c_geo_raw = shortest_path(graph, directed=False)

    # Normalize each matrix by its mean entry so scales are directly comparable
    c_euc = c_euc_raw / max(float(c_euc_raw.mean()), 1e-12)
    c_geo = c_geo_raw / max(float(c_geo_raw.mean()), 1e-12)
    return c_euc, c_geo


def random_doubly_stochastic_plan(
    n: int,
    m: int,
    rng: np.random.Generator,
    n_iters: int = 60,
) -> np.ndarray:
    """Create a random coupling G0 with uniform marginals via Sinkhorn scaling."""
    p = np.full(n, 1.0 / n, dtype=np.float64)
    q = np.full(m, 1.0 / m, dtype=np.float64)

    # Random strictly positive matrix projected onto the transport polytope
    g = rng.exponential(scale=1.0, size=(n, m)) + 1e-6
    for _ in range(n_iters):
        g *= (p / np.maximum(g.sum(axis=1), 1e-15))[:, None]
        g *= (q / np.maximum(g.sum(axis=0), 1e-15))[None, :]
    return g


def multistart_gw(
    c1: np.ndarray,
    c2: np.ndarray,
    n_restarts: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Gromov-Wasserstein with randomized initial plans and keep the best."""
    rng = np.random.default_rng(seed)
    n, m = c1.shape[0], c2.shape[0]
    p = np.full(n, 1.0 / n, dtype=np.float64)
    q = np.full(m, 1.0 / m, dtype=np.float64)

    best_loss = float("inf")
    best_pi: Optional[np.ndarray] = None
    all_losses = []

    for _ in range(n_restarts):
        g0 = random_doubly_stochastic_plan(n, m, rng=rng)
        pi, log = ot.gromov.gromov_wasserstein(
            c1, c2, p, q, loss_fun="square_loss", G0=g0, log=True
        )
        loss = float(log["gw_dist"])
        all_losses.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_pi = pi

    return {
        "gw_dist": best_loss,
        "gw_dist_sqrt": float(np.sqrt(max(best_loss, 0.0))),
        "all_losses": all_losses,
        "coupling": best_pi,
    }


def evaluate_circular_alignment(
    coupling: np.ndarray,
    angles1: np.ndarray,
    angles2: np.ndarray,
) -> Dict[str, Any]:
    """Measure circular order preservation of coupling pi up to (delta, flip s).

    Beginner's Intuition (Why use complex numbers `exp(1j * angle)`?):
        Two circles have no "0 degree" landmark: rotating circle 2 by any shift
        `delta` or flipping it clockwise/counter-clockwise (`s = +1` or `-1`)
        is still a perfect topological match.

        We want to maximize the coupling-weighted cosine agreement:
            max_{s in {+1, -1}, delta}  sum_{i,j} pi_ij * cos(beta_j - s*alpha_i - delta)

        Using Euler's identity  exp(i * x) = cos(x) + i * sin(x), the sum over
        all pairs collapses into ONE complex number:
            z_s = sum_{i,j} pi_ij * exp(i * (beta_j - s * alpha_i))

        Its magnitude `|z_s|` in [0, 1] is the EXACT maximum possible circular
        coherence over all shifts `delta` (1.0 = perfect cyclic alignment,
        0.0 = random), and its angle `arg(z_s)` is the exact best shift `delta*`!
        No grid search needed.
    """
    a1 = np.asarray(angles1, dtype=np.float64) % (2.0 * np.pi)
    a2 = np.asarray(angles2, dtype=np.float64) % (2.0 * np.pi)

    pi = np.asarray(coupling, dtype=np.float64)
    pi_norm = pi / max(float(pi.sum()), 1e-15)

    # Complex unit phasors for exact closed-form circular optimization
    e2 = np.exp(1j * a2)
    best_r = -1.0
    best_sign = 1
    best_delta = 0.0

    for sign in (1, -1):
        # sum_{i,j} pi_ij exp(i * beta_j) * exp(-i * sign * alpha_i)
        e1 = np.exp(-1j * sign * a1)
        z = np.sum(e1 * (pi_norm @ e2))
        r_val = float(np.abs(z))
        if r_val > best_r:
            best_r = r_val
            best_sign = sign
            best_delta = float(np.angle(z) % (2.0 * np.pi))

    # Barycentric mapped angle on the circle for each source point i
    row_sums = np.maximum(pi_norm.sum(axis=1), 1e-15)
    bary_complex = (pi_norm @ e2) / row_sums
    mapped_angles = np.angle(bary_complex) % (2.0 * np.pi)

    # Rotate/reflect mapped angles into the coordinate frame of angles1 for plotting
    aligned_mapped = (best_sign * (mapped_angles - best_delta)) % (2.0 * np.pi)
    mean_cos_error = float(np.mean(np.cos(aligned_mapped - a1)))

    # Standard Jammalamadaka-Sarma circular correlation between a1 and aligned_mapped
    m1 = np.angle(np.mean(np.exp(1j * a1)))
    m2 = np.angle(np.mean(np.exp(1j * aligned_mapped)))
    s1 = np.sin(a1 - m1)
    s2 = np.sin(aligned_mapped - m2)
    denom = float(np.sqrt(np.sum(s1 ** 2) * np.sum(s2 ** 2)))
    circ_corr = float(np.sum(s1 * s2) / denom) if denom > 1e-12 else 0.0

    return {
        "circular_coherence": best_r,          # in [0, 1]; 1 = perfect cyclic transport
        "barycentric_cos_align": mean_cos_error,
        "circular_corr": circ_corr,            # in [-1, 1]; near +1 after alignment
        "optimal_sign": int(best_sign),
        "optimal_shift_rad": best_delta,
        "source_angles": a1,
        "mapped_angles_raw": mapped_angles,
        "mapped_angles_aligned": aligned_mapped,
    }


def compare_clouds_gw(
    pts1: np.ndarray,
    pts2: np.ndarray,
    n_restarts: int = 10,
    knn_k: int = 10,
    seed: int = 42,
    angles1: Optional[np.ndarray] = None,
    angles2: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare two clouds with unpaired multi-start Euclidean & geodesic GW.

    Both point clouds are completely shuffled before GW so zero sample pairing
    exists. Optional angles are shuffled identically only for post-hoc evaluation.
    """
    rng = np.random.default_rng(seed)
    perm1 = rng.permutation(len(pts1))
    perm2 = rng.permutation(len(pts2))

    x1 = pts1[perm1]
    x2 = pts2[perm2]

    c1_euc, c1_geo = compute_distance_matrices(x1, knn_k=knn_k)
    c2_euc, c2_geo = compute_distance_matrices(x2, knn_k=knn_k)

    res_euc = multistart_gw(c1_euc, c2_euc, n_restarts=n_restarts, seed=seed + 1)
    res_geo = multistart_gw(c1_geo, c2_geo, n_restarts=n_restarts, seed=seed + 2)

    out: Dict[str, Any] = {
        "euc_gw_dist": res_euc["gw_dist"],
        "euc_gw_sqrt": res_euc["gw_dist_sqrt"],
        "geo_gw_dist": res_geo["gw_dist"],
        "geo_gw_sqrt": res_geo["gw_dist_sqrt"],
        "coupling_euc": res_euc["coupling"],
        "coupling_geo": res_geo["coupling"],
    }

    if angles1 is not None and angles2 is not None:
        a1_shuf = np.asarray(angles1)[perm1]
        a2_shuf = np.asarray(angles2)[perm2]
        out["circular_euc"] = evaluate_circular_alignment(
            res_euc["coupling"], a1_shuf, a2_shuf
        )
        out["circular_geo"] = evaluate_circular_alignment(
            res_geo["coupling"], a1_shuf, a2_shuf
        )

    return out
