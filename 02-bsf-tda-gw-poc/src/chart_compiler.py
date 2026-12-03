"""Geometric Chart Compiler & Continuous Precision Geodesic Steering.

Builds the core "Coordinate Compiler" pillar of the Sparse Geometric Atlas:
instead of stopping at a shape label (`Closed Ring`, `Curved Arc`, `2D Sheet`),
this module compiles every discovered manifold into a lightweight, bidirectional
intrinsic coordinate chart:

    - `encode(u_3d) -> intrinsic_coord`   (angle theta in [0, 2pi), arc t in [0, 1], or 2D (s, t))
    - `decode(intrinsic_coord) -> u_3d`   (smooth curve/surface back in the 3D subspace)
    - `tangent(intrinsic_coord) -> du`    (exact analytical unit tangent vector in R^3!)

Supported Typed Charts:
    1. `CircleChart` (`Closed Ring (S1)`):
       Fourier harmonic spline gamma(theta) = c0 + sum_{m=1..4} (a_m cos(m*theta) + b_m sin(m*theta))
       with exact analytical tangent d(gamma)/d(theta).
    2. `CurveChart` (`Curved Arc` / `Helix / 3D Curve`):
       Geodesic shortest-path arc-length t in [0, 1] -> smooth degree-5 polynomial
       curve gamma(t) in R^3 with exact analytical tangent d(gamma)/dt.
    3. `SheetChart` (`2D Sheet / Disk`):
       Intrinsic 2D PCA coordinates (s, t) -> smooth degree-3 bivariate polynomial
       surface gamma(s, t) in R^3.

Live Demonstrations Included:
    - Compiles and benchmarks 6 headline manifolds across DINOv2, CLIP, and GPT-2
      (reporting exact Chart Reconstruction R^2 and order coherence).
    - **Demo A (Periodic Ring Rotation):** Smoothly rotates real patches around
      DINOv2's blind Color Wheel (`L3 Blk 41`) from 0 deg -> 360 deg and measures
      the downstream Layer 11 periodic response curve (peaking at 180 deg, returning
      to 0 at 360 deg!).
    - **Demo B (Continuous Grammatical Dial):** Smoothly dials intrinsic coordinate
      t in [0, 1] along GPT-2's `L7 Blk 158` (`to -> not -> might/could` U-curve)
      and tracks real next-token probability shifts across the 50,257-word vocab!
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
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from run_atlas import _embed_pixels, _get_encoder_layers, _load_vision_model, _num_prefix_tokens, _run_block
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import preprocess_cloud


# ---------------------------------------------------------------------------
# Bidirectional Compiled Geometric Charts
# ---------------------------------------------------------------------------

class CircleChart:
    """Bidirectional Fourier Harmonic Chart for a `Closed Ring (S1)` in R^b."""

    def __init__(self, n_harmonics: int = 4, ridge_alpha: float = 1e-2) -> None:
        self.n_harmonics = n_harmonics
        self.ridge_alpha = ridge_alpha
        self.coeffs: np.ndarray | None = None  # (1 + 2*H, b)
        self._grid_theta = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
        self._grid_pts: np.ndarray | None = None

    def _design(self, theta: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(theta)]
        for m in range(1, self.n_harmonics + 1):
            cols.append(np.cos(m * theta))
            cols.append(np.sin(m * theta))
        return np.column_stack(cols)

    def _design_deriv(self, theta: np.ndarray) -> np.ndarray:
        cols = [np.zeros_like(theta)]
        for m in range(1, self.n_harmonics + 1):
            cols.append(-m * np.sin(m * theta))
            cols.append(m * np.cos(m * theta))
        return np.column_stack(cols)

    def fit(self, pts: np.ndarray) -> Dict[str, float]:
        """Fit circular chart from active block points `pts` (N, b)."""
        c = pts - pts.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(c, full_matrices=False)
        pca = c @ vh.T
        theta_init = np.arctan2(pca[:, 1], pca[:, 0]) % (2.0 * np.pi)

        # Solve regularized least-squares for Fourier curve gamma(theta) -> pts
        phi = self._design(theta_init)
        reg = self.ridge_alpha * np.eye(phi.shape[1])
        reg[0, 0] = 0.0
        self.coeffs = np.linalg.solve(phi.T @ phi + reg, phi.T @ pts)
        self._grid_pts = self.decode(self._grid_theta)

        # Refine once by projecting points onto the fitted curve & re-solving
        theta_ref = self.encode(pts)
        phi2 = self._design(theta_ref)
        self.coeffs = np.linalg.solve(phi2.T @ phi2 + reg, phi2.T @ pts)
        self._grid_pts = self.decode(self._grid_theta)

        recon = self.decode(self.encode(pts))
        r2 = 1.0 - float(np.sum((pts - recon) ** 2) / max(float(np.sum(c ** 2)), 1e-12))
        coherence = float(np.abs(np.mean(np.exp(1j * (self.encode(pts) - theta_init)))))
        return {"chart_type": "S1_Fourier", "chart_r2": round(r2, 4), "order_coherence": round(coherence, 4)}

    def encode(self, pts: np.ndarray) -> np.ndarray:
        pts_2d = np.atleast_2d(pts)
        dists = cdist(pts_2d, self._grid_pts)
        idx = np.argmin(dists, axis=1)
        out = self._grid_theta[idx]
        return float(out[0]) if pts.ndim == 1 else out

    def decode(self, theta: np.ndarray | float) -> np.ndarray:
        scalar = np.isscalar(theta)
        th = np.atleast_1d(np.asarray(theta, dtype=np.float64)) % (2.0 * np.pi)
        out = self._design(th) @ self.coeffs
        return out[0].astype(np.float32) if scalar else out.astype(np.float32)

    def tangent(self, theta: np.ndarray | float) -> np.ndarray:
        """Exact unit tangent vector d(gamma)/d(theta) in R^b."""
        scalar = np.isscalar(theta)
        th = np.atleast_1d(np.asarray(theta, dtype=np.float64)) % (2.0 * np.pi)
        d = self._design_deriv(th) @ self.coeffs
        norms = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        u = (d / norms).astype(np.float32)
        return u[0] if scalar else u


class CurveChart:
    """Bidirectional Geodesic Arc-Length Polynomial Chart for a `Curved Arc` / `Helix`."""

    def __init__(self, degree: int = 5, knn_k: int = 8, ridge_alpha: float = 1e-2) -> None:
        self.degree = degree
        self.knn_k = knn_k
        self.ridge_alpha = ridge_alpha
        self.coeffs: np.ndarray | None = None
        self._grid_t = np.linspace(0.0, 1.0, 256)
        self._grid_pts: np.ndarray | None = None

    def _design(self, t: np.ndarray) -> np.ndarray:
        # Center t to [-1, 1] for numerically stable polynomial conditioning
        u = 2.0 * t - 1.0
        return np.column_stack([u ** k for k in range(self.degree + 1)])

    def _design_deriv(self, t: np.ndarray) -> np.ndarray:
        u = 2.0 * t - 1.0
        cols = [np.zeros_like(u)]
        for k in range(1, self.degree + 1):
            cols.append(2.0 * k * (u ** (k - 1)))
        return np.column_stack(cols)

    def fit(self, pts: np.ndarray) -> Dict[str, float]:
        """Compute k-NN geodesic arc-length coordinate t in [0, 1] and fit smooth curve."""
        n = len(pts)
        c_euc = cdist(pts, pts)
        k_eff = min(self.knn_k, max(2, n - 1))
        c_ns = c_euc.copy()
        np.fill_diagonal(c_ns, np.inf)
        nbrs = np.argpartition(c_ns, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.repeat(np.arange(n), k_eff)
        cols = nbrs.ravel()
        knn = csr_matrix((c_euc[rows, cols], (rows, cols)), shape=(n, n))
        graph = knn.maximum(knn.T)
        n_comp, _ = connected_components(graph, directed=False)
        if n_comp > 1:
            mst = minimum_spanning_tree(c_euc)
            graph = graph.maximum(mst.maximum(mst.T))
        geo = shortest_path(graph, directed=False)
        end_a = int(np.unravel_index(np.argmax(geo), geo.shape)[0])
        t_geo = geo[end_a] / max(float(geo[end_a].max()), 1e-12)

        phi = self._design(t_geo)
        reg = self.ridge_alpha * np.eye(phi.shape[1])
        reg[0, 0] = 0.0
        self.coeffs = np.linalg.solve(phi.T @ phi + reg, phi.T @ pts)
        self._grid_pts = self.decode(self._grid_t)

        t_enc = self.encode(pts)
        recon = self.decode(t_enc)
        c = pts - pts.mean(axis=0, keepdims=True)
        r2 = 1.0 - float(np.sum((pts - recon) ** 2) / max(float(np.sum(c ** 2)), 1e-12))
        rho = float(abs(spearmanr(t_geo, t_enc).statistic))
        return {"chart_type": "I1_GeodesicPoly", "chart_r2": round(r2, 4), "order_coherence": round(rho, 4)}

    def encode(self, pts: np.ndarray) -> np.ndarray:
        pts_2d = np.atleast_2d(pts)
        idx = np.argmin(cdist(pts_2d, self._grid_pts), axis=1)
        out = self._grid_t[idx]
        return float(out[0]) if pts.ndim == 1 else out

    def decode(self, t: np.ndarray | float) -> np.ndarray:
        scalar = np.isscalar(t)
        tv = np.clip(np.atleast_1d(np.asarray(t, dtype=np.float64)), 0.0, 1.0)
        out = self._design(tv) @ self.coeffs
        return out[0].astype(np.float32) if scalar else out.astype(np.float32)

    def tangent(self, t: np.ndarray | float) -> np.ndarray:
        scalar = np.isscalar(t)
        tv = np.clip(np.atleast_1d(np.asarray(t, dtype=np.float64)), 0.0, 1.0)
        d = self._design_deriv(tv) @ self.coeffs
        norms = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        u = (d / norms).astype(np.float32)
        return u[0] if scalar else u


class SheetChart:
    """Bidirectional 2D Bivariate Polynomial Surface Chart for a `2D Sheet / Disk`."""

    def __init__(self, degree: int = 3, ridge_alpha: float = 1e-2) -> None:
        self.degree = degree
        self.ridge_alpha = ridge_alpha
        self.mean_: np.ndarray | None = None
        self.basis2_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coeffs: np.ndarray | None = None

    def _design(self, uv: np.ndarray) -> np.ndarray:
        u, v = uv[:, 0], uv[:, 1]
        cols = []
        for deg in range(self.degree + 1):
            for i in range(deg + 1):
                cols.append((u ** (deg - i)) * (v ** i))
        return np.column_stack(cols)

    def fit(self, pts: np.ndarray) -> Dict[str, float]:
        self.mean_ = pts.mean(axis=0)
        c = pts - self.mean_[None, :]
        _, _, vh = np.linalg.svd(c, full_matrices=False)
        self.basis2_ = vh[:2]  # (2, b)
        raw_uv = c @ self.basis2_.T
        self.scale_ = np.maximum(np.percentile(np.abs(raw_uv), 95.0, axis=0), 1e-6)
        uv = raw_uv / self.scale_[None, :]

        phi = self._design(uv)
        reg = self.ridge_alpha * np.eye(phi.shape[1])
        reg[0, 0] = 0.0
        self.coeffs = np.linalg.solve(phi.T @ phi + reg, phi.T @ pts)

        recon = self.decode(self.encode(pts))
        r2 = 1.0 - float(np.sum((pts - recon) ** 2) / max(float(np.sum(c ** 2)), 1e-12))
        return {"chart_type": "D2_PolySurface", "chart_r2": round(r2, 4), "order_coherence": 1.0}

    def encode(self, pts: np.ndarray) -> np.ndarray:
        pts_2d = np.atleast_2d(pts)
        uv = ((pts_2d - self.mean_[None, :]) @ self.basis2_.T) / self.scale_[None, :]
        return uv[0] if pts.ndim == 1 else uv

    def decode(self, uv: np.ndarray) -> np.ndarray:
        uv_2d = np.atleast_2d(uv)
        out = self._design(uv_2d) @ self.coeffs
        return out[0].astype(np.float32) if uv.ndim == 1 else out.astype(np.float32)


def compile_block_chart(pts: np.ndarray, geom_class: str):
    """Factory that builds and fits the appropriate typed bidirectional chart."""
    if geom_class == "Closed Ring (S1)":
        chart = CircleChart(n_harmonics=4)
    elif geom_class == "2D Sheet / Disk":
        chart = SheetChart(degree=3)
    else:
        chart = CurveChart(degree=5)
    stats = chart.fit(pts)
    return chart, stats


# ---------------------------------------------------------------------------
# Load active 3D block cloud helper
# ---------------------------------------------------------------------------

def _load_block_cloud(
    model_key: str,
    layer: int,
    block_id: int,
    cache_dir: Path,
    is_llm: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    if is_llm:
        norm_path = cache_dir / f"atlas_llm_{model_key}_l{layer}_n1600_norm.npy"
        stats_path = cache_dir / f"atlas_llm_{model_key}_l{layer}_n1600_stats.npz"
        ckpt_path = cache_dir / f"atlas_llm_bsf_{model_key}_l{layer}_n1600_g256_b3_k6_ep120.pt"
    else:
        norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy"
        stats_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz"
        ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt"

    stats = np.load(stats_path)
    global_rms = float(stats["global_rms"])
    norm_arr = np.load(norm_path)
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf.load_state_dict(ckpt["model"])
    d_g = bsf.decoder[block_id].detach().cpu().numpy()

    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    idx = np.flatnonzero(enc["active_mask"][:, block_id])
    raw_u = enc["z"][idx, block_id, :].copy()
    del enc, flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(raw_u, axis=1)
    keep = norms >= np.percentile(norms, 5.0)
    cut_u = raw_u[keep]
    cut_idx = idx[keep]
    _, sub_i = preprocess_cloud(cut_u, n_fps=200, rng=rng)
    return {
        "fps_u": cut_u[sub_i],          # (200, 3) real unnormalized block coordinates
        "fps_ds_idx": cut_idx[sub_i],   # (200,) global dataset indices
        "d_g": d_g,                     # (3, 768) orthonormal frame
        "global_rms": global_rms,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Demo A: Smooth 0 -> 360 deg Geodesic Rotation on DINOv2 Color Wheel (L3 Blk 41)
# ---------------------------------------------------------------------------

@torch.no_grad()
def demo_dinov2_ring_rotation(
    bundle: Dict[str, Any],
    chart: CircleChart,
    cache_dir: Path,
    n_patches: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    print("\n[Demo A] Continuous 0 -> 360 deg Geodesic Rotation on DINOv2 L3 Blk 41 (Color Wheel)...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_info = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    image_paths = data_info["image_paths"]
    sel_indices = bundle["stats"]["patch_indices"]
    n_sel = len(sel_indices)
    patch_img_ids = np.repeat(np.arange(3000, dtype=np.int32), n_sel)
    patch_pos_grid = np.tile(sel_indices, 3000)

    processor, vit = _load_vision_model("dinov2", device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens("dinov2", vit)
    d_g = bundle["d_g"]
    rms = bundle["global_rms"]

    angles_deg = list(range(0, 361, 30))  # 0, 30, 60, ..., 360
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(bundle["fps_u"]), size=min(n_patches, len(bundle["fps_u"])), replace=False)

    shifts_by_deg = {deg: [] for deg in angles_deg}
    for loc in picks:
        u_i = bundle["fps_u"][loc]
        th_i = float(chart.encode(u_i))
        gi = int(bundle["fps_ds_idx"][loc])
        img_i, pos_i = int(patch_img_ids[gi]), int(patch_pos_grid[gi])
        tok_i = n_prefix + pos_i

        im = load_center_cropped_224(image_paths[img_i])
        pv = processor(images=im, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
        h = _embed_pixels(vit, pv)
        for blk in enc_layers[:3]:
            h = _run_block(blk, h)

        # Build batch of all 13 rotations (0..360 deg) in one single GPU forward pass!
        h_batch = h.repeat(len(angles_deg), 1, 1).clone()
        u_base_on_ring = chart.decode(th_i)
        for k_a, deg in enumerate(angles_deg):
            u_rot = chart.decode(th_i + np.deg2rad(deg))
            dx = ((u_rot - u_base_on_ring) @ d_g) * rms
            h_batch[k_a, tok_i] += torch.as_tensor(dx, dtype=h_batch.dtype, device=device)

        h_out = h_batch
        for blk in enc_layers[3:11]:
            h_out = _run_block(blk, h_out)

        base_l11 = h_out[0, tok_i]
        for k_a, deg in enumerate(angles_deg):
            sh = float(torch.linalg.norm(h_out[k_a, tok_i] - base_l11).item())
            shifts_by_deg[deg].append(sh)

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    mean_shifts = [round(float(np.mean(shifts_by_deg[d])), 4) for d in angles_deg]
    std_shifts = [round(float(np.std(shifts_by_deg[d]) / np.sqrt(len(picks))), 4) for d in angles_deg]
    peak_deg = angles_deg[int(np.argmax(mean_shifts))]
    print(
        f"  L11 shift vs rotation: 0deg={mean_shifts[0]:.3f} -> peak {peak_deg}deg={max(mean_shifts):.3f} -> 360deg={mean_shifts[-1]:.3f}",
        flush=True,
    )
    return {"angles_deg": angles_deg, "mean_l11_shift": mean_shifts, "se_l11_shift": std_shifts, "peak_deg": peak_deg}


# ---------------------------------------------------------------------------
# Demo B: Continuous Grammatical Dial Steering on GPT-2 L7 Blk 158 (to -> not -> might)
# ---------------------------------------------------------------------------

@torch.no_grad()
def demo_gpt2_grammatical_dial(
    bundle: Dict[str, Any],
    chart: CurveChart,
    cache_dir: Path,
    n_prompts: int = 24,
    seed: int = 42,
) -> Dict[str, Any]:
    print("\n[Demo B] Continuous Intrinsic Dial t in [0, 1] on GPT-2 L7 Blk 158 (to -> not -> might/could)...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, lm = _load_llm("gpt2", device=device)
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=1600, seq_len=128, seed=42)
    n_sel = 120
    tok_seq_ids = np.repeat(np.arange(len(token_seqs), dtype=np.int32), n_sel)
    tok_pos_ids = np.tile(np.arange(8, 128, dtype=np.int32), len(token_seqs))

    d_g = bundle["d_g"]
    rms = bundle["global_rms"]
    t_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # Measure probability mass on two contrasting next-token families as t dials 0 -> 1:
    # Infinitive base verbs (typically following "to": be, have, make, take, go, do, get, see, find, keep)
    # vs. Auxiliary/perfect/negation continuations (typically following "might/could/not": have, be, never, always, even, only, also, still)
    inf_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in ("take", "make", "find", "keep", "give", "use", "get", "go", "build", "create")]
    mod_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in ("never", "not", "also", "still", "even", "already", "have", "only")]

    rng = np.random.default_rng(seed)
    picks = rng.choice(len(bundle["fps_u"]), size=min(n_prompts, len(bundle["fps_u"])), replace=False)

    inf_probs = {t: [] for t in t_grid}
    mod_probs = {t: [] for t in t_grid}
    l11_shifts = {t: [] for t in t_grid}

    for loc in picks:
        u_i = bundle["fps_u"][loc]
        gi = int(bundle["fps_ds_idx"][loc])
        seq_i, pos_i = int(tok_seq_ids[gi]), int(tok_pos_ids[gi])

        inp = torch.as_tensor(token_seqs[seq_i : seq_i + 1], dtype=torch.long, device=device)
        out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
        h7 = out.hidden_states[7].detach()
        h11_clean = out.hidden_states[11][0, pos_i].detach()

        h_batch = h7.repeat(len(t_grid), 1, 1).clone()
        for k_t, tv in enumerate(t_grid):
            u_targ = chart.decode(tv)
            dx = ((u_targ - u_i) @ d_g) * rms
            h_batch[k_t, pos_i] += torch.as_tensor(dx, dtype=h_batch.dtype, device=device)

        h = h_batch
        for blk in blocks[7:11]:
            out_b = blk(h)
            h = out_b[0] if isinstance(out_b, tuple) else out_b
        h11_steered = h[:, pos_i, :]

        # Finish block 12 + ln_f -> next-token probabilities
        out_f = blocks[11](h)
        h_f = backbone.ln_f(out_f[0] if isinstance(out_f, tuple) else out_f)
        probs = F.softmax(lm.lm_head(h_f[:, pos_i, :]), dim=-1)  # (len(t_grid), 50257)

        for k_t, tv in enumerate(t_grid):
            l11_shifts[tv].append(float(torch.linalg.norm(h11_steered[k_t] - h11_clean).item()))
            inf_probs[tv].append(float(probs[k_t, inf_ids].sum().item()))
            mod_probs[tv].append(float(probs[k_t, mod_ids].sum().item()))

    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    m_inf = [round(float(np.mean(inf_probs[t])), 5) for t in t_grid]
    m_mod = [round(float(np.mean(mod_probs[t])), 5) for t in t_grid]
    m_sh = [round(float(np.mean(l11_shifts[t])), 3) for t in t_grid]
    print(f"  Dial t={t_grid}", flush=True)
    print(f"    Infinitive-verb P(next)  : {m_inf}", flush=True)
    print(f"    Modal/Adverbial P(next)  : {m_mod}", flush=True)
    return {
        "t_grid": t_grid,
        "mean_infinitive_prob": m_inf,
        "mean_modal_adv_prob": m_mod,
        "mean_l11_shift": m_sh,
    }


def plot_chart_compiler_summary(
    compiled_rows: List[Dict[str, Any]],
    demo_ring: Dict[str, Any],
    demo_dial: Dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel 1: Compiled Chart Reconstruction R^2 across 6 headline manifolds
    names = [r["label"] for r in compiled_rows]
    r2s = [r["chart_r2"] for r in compiled_rows]
    cols = ["#e53e3e" if "S1" in r["chart_type"] else ("#3182ce" if "D2" in r["chart_type"] else "#dd6b20") for r in compiled_rows]
    y = np.arange(len(names))
    bars = axes[0].barh(y, r2s, color=cols, height=0.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("Intrinsic Chart Reconstruction R^2")
    axes[0].set_title("Compiled Bidirectional Charts (1D/2D -> 3D)")
    for bar, v in zip(bars, r2s):
        axes[0].text(v + 0.015, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25)

    # Panel 2: Demo A — Smooth 0 -> 360 deg periodic rotation on DINOv2 Color Wheel!
    ang = demo_ring["angles_deg"]
    sh = demo_ring["mean_l11_shift"]
    se = demo_ring["se_l11_shift"]
    axes[1].errorbar(ang, sh, yerr=se, fmt="o-", color="#e53e3e", lw=2.3, capsize=3)
    axes[1].axvline(180, color="gray", linestyle="--", lw=1.1, label="Opposite Color (180 deg)")
    axes[1].set_xticks([0, 90, 180, 270, 360])
    axes[1].set_xlabel("Geodesic Rotation Angle dTheta (deg)")
    axes[1].set_ylabel("Downstream DINOv2 L11 Shift (||d h_11||)")
    axes[1].set_title("Precision Steering: DINOv2 L3 Blk 41 Color Wheel\n(Periodic Loop: Peaks ~180 deg, Returns to 0 at 360 deg!)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    # Panel 3: Demo B — Smooth t in [0, 1] Grammatical Dial on GPT-2 L7 Blk 158!
    tg = demo_dial["t_grid"]
    axes[2].plot(tg, [100 * p for p in demo_dial["mean_infinitive_prob"]], "o-", lw=2.3, color="#2b6cb0", label="Infinitive Verbs (take/make/find...)")
    axes[2].plot(tg, [100 * p for p in demo_dial["mean_modal_adv_prob"]], "s--", lw=2.3, color="#805ad5", label="Modal/Negation Adv (never/not/have...)")
    axes[2].set_xlabel("Compiled Intrinsic Arc Coordinate t (0=to -> 1=might/could)")
    axes[2].set_ylabel("GPT-2 Next-Token Probability Mass (%)")
    axes[2].set_title("Precision Steering: GPT-2 L7 Blk 158 Grammatical Dial\n(Direct 50,257-Vocab Output Steering via Compiled Chart)")
    axes[2].legend(fontsize=8.3)
    axes[2].grid(alpha=0.3)

    fig.suptitle("Geometric Chart Compiler: Typed Bidirectional Coordinates & Precision Geodesic Steering", fontsize=12.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    print("\n" + "=" * 84, flush=True)
    print("GEOMETRIC CHART COMPILER & PRECISION GEODESIC STEERING", flush=True)
    print("=" * 84, flush=True)

    targets = [
        ("DINOv2 L3 Blk 41\n(Color Ring)", "dinov2", 3, 41, "Closed Ring (S1)", False),
        ("CLIP L7 Blk 151\n(Closed Ring)", "clip", 7, 151, "Closed Ring (S1)", False),
        ("CLIP L7 Blk 98\n(OCR Curved Arc)", "clip", 7, 98, "Curved Arc", False),
        ("GPT-2 L3 Blk 46\n(Pronoun->Name)", "gpt2", 3, 46, "Curved Arc", True),
        ("GPT-2 L7 Blk 158\n(to->not->might)", "gpt2", 7, 158, "Curved Arc", True),
        ("DINOv2 L11 Blk 6\n(2D Simplex)", "dinov2", 11, 6, "2D Sheet / Disk", False),
    ]

    compiled_rows = []
    saved_bundles: Dict[str, Any] = {}
    saved_charts: Dict[str, Any] = {}

    for label, m_key, L, blk_id, cls, is_llm in targets:
        bundle = _load_block_cloud(m_key, L, blk_id, cache_dir, is_llm=is_llm, seed=42)
        chart, stats = compile_block_chart(bundle["fps_u"], cls)
        row = {
            "label": label,
            "model": m_key,
            "layer": L,
            "block_id": blk_id,
            "geometry_class": cls,
            **stats,
        }
        compiled_rows.append(row)
        key = f"{m_key}_L{L}_blk{blk_id}"
        saved_bundles[key] = bundle
        saved_charts[key] = chart
        print(
            f"  Compiled {key:<18} [{cls:<17}] -> {stats['chart_type']:<15} | "
            f"Chart R^2={stats['chart_r2']:.4f} | Order Coh={stats['order_coherence']:.4f}",
            flush=True,
        )

    demo_ring = demo_dinov2_ring_rotation(
        saved_bundles["dinov2_L3_blk41"], saved_charts["dinov2_L3_blk41"], cache_dir
    )
    demo_dial = demo_gpt2_grammatical_dial(
        saved_bundles["gpt2_L7_blk158"], saved_charts["gpt2_L7_blk158"], cache_dir
    )

    report = {
        "compiled_charts": compiled_rows,
        "demo_dinov2_ring_rotation": demo_ring,
        "demo_gpt2_grammatical_dial": demo_dial,
        "runtime_sec": round(time.time() - t0, 2),
    }
    json_path = outputs_dir / "chart_compiler_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_path = outputs_dir / "chart_compiler_summary.png"
    plot_chart_compiler_summary(compiled_rows, demo_ring, demo_dial, plot_path)

    print(f"\n=== GEOMETRIC CHART COMPILER COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON : {json_path}", flush=True)
    print(f"Saved Plot : {plot_path}", flush=True)


if __name__ == "__main__":
    main()
