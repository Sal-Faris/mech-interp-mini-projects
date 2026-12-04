"""Weight-Level "Opcodes" & How Downstream Layers Read Shapes (Roadmap Section 1).

Directly tests whether downstream Transformer MLP and Attention weights passively
ignore curved BSF manifolds (Diaconis byproduct) or ACTIVELY exploit their
geometry via discrete single-block opcodes:

    Probe 1A — Pre-LN-Folded MLP Weight-Energy & Multiplexing Audit:
        Folds pre-MLP LayerNorm gain `gamma_LN` into `W_in` (`w_tilde = w_in * gamma_LN`),
        measures fractional weight energy inside target subspace `D_g` vs. 100 random
        orthonormal 3D subspaces (random baseline = 3/768 = 0.39%), AND projects all
        3,072 MLP neurons across ALL 256 BSF subspaces to measure multiplexing.

    Probe 1B — Causal 1D Tuning Curves & Exact Opcode Classification:
        Freezes all orthogonal residual components `x_perp` on real active inputs,
        slides ONLY the `D_g` component along our compiled chart `gamma(u)`, runs
        the exact Layer-(L+1) Pre-LN + GELU MLP, and classifies top-aligned neurons:
          - Local Spotlight (Bandpass): interior peak (impossible in 1 neuron on a 1D line!)
          - Two-Tip Extremes Detector (U-Cut): fires at both tips, silent in the middle
          - Monotonic Ramp (C-Cut): smooth tip-to-tip split
          - Geometric AND-Gate / Context-Sliding Knife: activation gated by `x_perp`!
        Also inspects `W_out` write-back alignment into `D_g` (read-only controller
        vs. manifold editor / curvature canceller).

    Probe 1C — Empirical Kernel Gram Matrix & Pre-LN-Folded Attention QK Scan:
        Checks Toeplitz / circulant shift-invariant kernel structure in ordered `Z Z^T`,
        then computes `M_g^(h) = D_g W_Q_tilde^(h)^T W_K_tilde^(h) D_g^T` for every
        head in Block L+1, decomposing `M_g = M_sym + M_skew` vs. 100 random 3D
        subspaces to catch Similarity Matchers, Contrast Pairers, and Rotation Lookups!
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from run_atlas import _get_encoder_layers, _load_vision_model
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.chart_compiler import compile_block_chart


def extract_block_weights(model_key: str, block) -> Dict[str, Any]:
    """Extract standardized Pre-LN, Attention Q/K/V/O, and MLP weights for any of our 4 models.

    Conventions:
        W_Q, W_K, W_V, W_O: (d_model, d_model) in (out, in) format
        W_in: (d_mlp, d_model), b_in: (d_mlp,), W_out: (d_model, d_mlp)
        ln1_w, ln1_b: pre-attention LayerNorm; ln2_w, ln2_b: pre-MLP LayerNorm
    """
    with torch.no_grad():
        if model_key == "dinov2":
            ln1_w = block.norm1.weight.detach().float().cpu().numpy()
            ln1_b = block.norm1.bias.detach().float().cpu().numpy()
            ln2_w = block.norm2.weight.detach().float().cpu().numpy()
            ln2_b = block.norm2.bias.detach().float().cpu().numpy()
            W_Q = block.attention.q_proj.weight.detach().float().cpu().numpy()
            W_K = block.attention.k_proj.weight.detach().float().cpu().numpy()
            W_V = block.attention.v_proj.weight.detach().float().cpu().numpy()
            W_O = block.attention.o_proj.weight.detach().float().cpu().numpy()
            W_in = block.mlp.fc1.weight.detach().float().cpu().numpy()
            b_in = block.mlp.fc1.bias.detach().float().cpu().numpy()
            W_out = block.mlp.fc2.weight.detach().float().cpu().numpy()
            if hasattr(block, "layer_scale2"):
                ls2 = block.layer_scale2.lambda1.detach().float().cpu().numpy()
                W_out = W_out * ls2[:, None]
            act_fn = "gelu"
        elif model_key == "clip":
            ln1_w = block.layer_norm1.weight.detach().float().cpu().numpy()
            ln1_b = block.layer_norm1.bias.detach().float().cpu().numpy()
            ln2_w = block.layer_norm2.weight.detach().float().cpu().numpy()
            ln2_b = block.layer_norm2.bias.detach().float().cpu().numpy()
            W_Q = block.self_attn.q_proj.weight.detach().float().cpu().numpy()
            W_K = block.self_attn.k_proj.weight.detach().float().cpu().numpy()
            W_V = block.self_attn.v_proj.weight.detach().float().cpu().numpy()
            W_O = block.self_attn.out_proj.weight.detach().float().cpu().numpy()
            W_in = block.mlp.fc1.weight.detach().float().cpu().numpy()
            b_in = block.mlp.fc1.bias.detach().float().cpu().numpy()
            W_out = block.mlp.fc2.weight.detach().float().cpu().numpy()
            act_fn = "quick_gelu"
        elif model_key == "vit_sup":
            ln1_w = block.layernorm_before.weight.detach().float().cpu().numpy()
            ln1_b = block.layernorm_before.bias.detach().float().cpu().numpy()
            ln2_w = block.layernorm_after.weight.detach().float().cpu().numpy()
            ln2_b = block.layernorm_after.bias.detach().float().cpu().numpy()
            W_Q = block.attention.q_proj.weight.detach().float().cpu().numpy()
            W_K = block.attention.k_proj.weight.detach().float().cpu().numpy()
            W_V = block.attention.v_proj.weight.detach().float().cpu().numpy()
            W_O = block.attention.o_proj.weight.detach().float().cpu().numpy()
            W_in = block.mlp.fc1.weight.detach().float().cpu().numpy()
            b_in = block.mlp.fc1.bias.detach().float().cpu().numpy()
            W_out = block.mlp.fc2.weight.detach().float().cpu().numpy()
            act_fn = "gelu"
        elif model_key == "gpt2":
            ln1_w = block.ln_1.weight.detach().float().cpu().numpy()
            ln1_b = block.ln_1.bias.detach().float().cpu().numpy()
            ln2_w = block.ln_2.weight.detach().float().cpu().numpy()
            ln2_b = block.ln_2.bias.detach().float().cpu().numpy()
            # GPT-2 uses Conv1D: weight shape is (in_features, out_features)
            c_attn = block.attn.c_attn.weight.detach().float().cpu().numpy()  # (768, 2304)
            d = c_attn.shape[0]
            W_Q = c_attn[:, 0:d].T.copy()
            W_K = c_attn[:, d : 2 * d].T.copy()
            W_V = c_attn[:, 2 * d : 3 * d].T.copy()
            W_O = block.attn.c_proj.weight.detach().float().cpu().numpy().T.copy()
            W_in = block.mlp.c_fc.weight.detach().float().cpu().numpy().T.copy()
            b_in = block.mlp.c_fc.bias.detach().float().cpu().numpy()
            W_out = block.mlp.c_proj.weight.detach().float().cpu().numpy().T.copy()
            act_fn = "gelu_new"
        else:
            raise ValueError(f"Unsupported model_key: {model_key}")

    return {
        "ln1_w": ln1_w, "ln1_b": ln1_b,
        "ln2_w": ln2_w, "ln2_b": ln2_b,
        "W_Q": W_Q, "W_K": W_K, "W_V": W_V, "W_O": W_O,
        "W_in": W_in, "b_in": b_in, "W_out": W_out,
        "act_fn": act_fn,
        "n_heads": 12,
        "d_head": W_Q.shape[0] // 12,
    }


def _apply_mlp_act(x: np.ndarray, act_fn: str) -> np.ndarray:
    t = torch.from_numpy(x.astype(np.float32))
    if act_fn == "quick_gelu":
        y = t * torch.sigmoid(1.702 * t)
    elif act_fn == "gelu_new":
        y = F.gelu(t, approximate="tanh")
    else:
        y = F.gelu(t)
    return y.numpy()


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w[None, :] + b[None, :]


def _random_orthonormal_frames(n_trials: int, b: int, d: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = np.empty((n_trials, b, d), dtype=np.float32)
    for i in range(n_trials):
        q, _ = np.linalg.qr(rng.normal(0, 1, (d, b)))
        frames[i] = q.T
    return frames


def probe_mlp_weights_and_multiplexing(
    W_in: np.ndarray,
    W_out: np.ndarray,
    ln2_w: np.ndarray,
    D_all: np.ndarray,
    block_id: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Probe 1A: Pre-LN-folded MLP weight-energy in D_g + full-layer multiplexing across 256 blocks."""
    D_g = D_all[block_id]  # (3, 768)
    b_dim, d_in = D_g.shape
    rand_baseline = float(b_dim) / float(d_in)  # 3/768 = 0.003906

    # Fold pre-MLP LayerNorm gain into W_in: w_tilde_j = w_in_j * gamma_LN
    W_tilde = W_in * ln2_w[None, :]  # (3072, 768)
    w_norms_sq = np.sum(W_tilde ** 2, axis=1) + 1e-12
    W_unit = W_tilde / np.sqrt(w_norms_sq)[:, None]

    # Target subspace energy per neuron
    proj_g = W_unit @ D_g.T  # (3072, 3)
    align_g = np.sum(proj_g ** 2, axis=1)  # in [0, 1]

    # Write-back alignment of W_out into D_g
    wout_t = W_out.T  # (3072, 768)
    wout_unit = wout_t / (np.linalg.norm(wout_t, axis=1, keepdims=True) + 1e-12)
    write_align_g = np.sum((wout_unit @ D_g.T) ** 2, axis=1)

    # Null calibration: max neuron alignment against 100 random orthonormal 3D subspaces
    rand_frames = _random_orthonormal_frames(100, b_dim, d_in, seed=seed)
    null_max = np.empty(100, dtype=np.float64)
    null_top10 = np.empty(100, dtype=np.float64)
    for t in range(100):
        al = np.sum((W_unit @ rand_frames[t].T) ** 2, axis=1)
        null_max[t] = float(al.max())
        null_top10[t] = float(np.mean(np.sort(al)[-10:]))

    real_max = float(align_g.max())
    real_top10 = float(np.mean(np.sort(align_g)[-10:]))
    max_z = float((real_max - null_max.mean()) / (null_max.std() + 1e-6))
    top10_z = float((real_top10 - null_top10.mean()) / (null_top10.std() + 1e-6))

    # Full-layer multiplexing audit: project ALL 3072 neurons onto ALL 256 BSF blocks
    # Energy matrix E[j, g] = ||D_g w_unit_j||^2
    # Compute in chunks for speed & low RAM
    n_neurons = W_unit.shape[0]
    n_groups = D_all.shape[0]
    D_flat = D_all.reshape(n_groups * b_dim, d_in)  # (768, 768)
    proj_all = (W_unit @ D_flat.T).reshape(n_neurons, n_groups, b_dim)
    E_mat = np.sum(proj_all ** 2, axis=-1)  # (3072, 256)
    E_norm = E_mat / (E_mat.sum(axis=1, keepdims=True) + 1e-12)
    E_sorted = np.sort(E_norm, axis=1)[:, ::-1]
    csum = np.cumsum(E_sorted, axis=1)
    n_blocks_50 = np.argmax(csum >= 0.50, axis=1) + 1
    n_blocks_80 = np.argmax(csum >= 0.80, axis=1) + 1
    top1_frac = E_sorted[:, 0]

    # Random unit vector baseline for multiplexing (projected onto the SAME 256 BSF blocks)
    rng = np.random.default_rng(seed + 9)
    R_vec = rng.normal(0, 1, (1000, d_in)).astype(np.float32)
    R_vec /= np.linalg.norm(R_vec, axis=1, keepdims=True)
    R_proj = (R_vec @ D_flat.T).reshape(1000, n_groups, b_dim)
    RE_mat = np.sum(R_proj ** 2, axis=-1)
    RE_norm = RE_mat / (RE_mat.sum(axis=1, keepdims=True) + 1e-12)
    RE_sorted = np.sort(RE_norm, axis=1)[:, ::-1]
    r_n80 = np.argmax(np.cumsum(RE_sorted, axis=1) >= 0.80, axis=1) + 1
    r_top1 = RE_sorted[:, 0]

    top_idx = np.argsort(align_g)[::-1][:24]
    return {
        "rand_baseline": round(rand_baseline, 5),
        "max_align": round(real_max, 4),
        "max_enrichment_vs_rand": round(real_max / rand_baseline, 2),
        "null_max_mean": round(float(null_max.mean()), 4),
        "max_align_z": round(max_z, 2),
        "top10_mean_align": round(real_top10, 4),
        "top10_enrichment_vs_null": round(real_top10 / max(float(null_top10.mean()), 1e-6), 2),
        "top10_align_z": round(top10_z, 2),
        "n_neurons_gt_5x_base": int(np.sum(align_g >= 5.0 * rand_baseline)),
        "n_neurons_gt_15x_base": int(np.sum(align_g >= 15.0 * rand_baseline)),
        "top_neuron_indices": [int(i) for i in top_idx],
        "top_neuron_aligns": [round(float(align_g[i]), 4) for i in top_idx[:10]],
        "top_neuron_write_aligns": [round(float(write_align_g[i]), 4) for i in top_idx[:10]],
        "multiplexing": {
            "median_blocks_50pct": float(np.median(n_blocks_50)),
            "median_blocks_80pct": float(np.median(n_blocks_80)),
            "rand_median_blocks_80pct": float(np.median(r_n80)),
            "median_top1_block_frac": round(float(np.median(top1_frac)), 4),
            "p90_top1_block_frac": round(float(np.percentile(top1_frac, 90)), 4),
            "rand_median_top1_frac": round(float(np.median(r_top1)), 4),
            "n_specialist_neurons_top1_gt_15pct": int(np.sum(top1_frac >= 0.15)),
            "n_blocks_80pct_hist": n_blocks_80.tolist()[:500],
            "rand_n80_hist": r_n80.tolist()[:500],
        },
    }


def probe_causal_1d_tuning_curves(
    weights: Dict[str, Any],
    D_g: np.ndarray,
    chart,
    geom_class: str,
    raw_active_x: np.ndarray,
    mu_center: np.ndarray,
    global_rms: float,
    top_neurons: List[int],
    n_contexts: int = 16,
    n_grid: int = 41,
    seed: int = 42,
) -> Dict[str, Any]:
    """Probe 1B: Freeze x_perp on real active inputs, slide ONLY u along compiled chart gamma(u)."""
    rng = np.random.default_rng(seed)
    n_avail = len(raw_active_x)
    ctx_idx = rng.choice(n_avail, size=min(n_contexts, n_avail), replace=False)
    x_ctx_raw = raw_active_x[ctx_idx].astype(np.float32)  # physical Layer-L activations (M, 768)

    is_ring = "Ring" in geom_class
    u_grid = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False) if is_ring else np.linspace(0.0, 1.0, n_grid)
    gamma_u = chart.decode(u_grid).astype(np.float32)  # (G, 3) in normalized BSF coordinates

    # Decompose each physical vector into normalized x_norm = (x_raw - mu) / rms
    # Slide ONLY the D_g component in normalized space, then un-normalize back to physical space
    x_norm_ctx = (x_ctx_raw - mu_center[None, :]) / global_rms  # (M, 768)
    u_orig = x_norm_ctx @ D_g.T  # (M, 3)
    x_perp_norm = x_norm_ctx - (u_orig @ D_g)  # (M, 768) frozen orthogonal context!

    W_in = weights["W_in"][top_neurons]  # (K, 768)
    b_in = weights["b_in"][top_neurons]  # (K,)
    ln2_w, ln2_b = weights["ln2_w"], weights["ln2_b"]

    # Evaluate exact post-GELU activation h_j(m, u) across (M contexts x G grid points)
    M = len(x_ctx_raw)
    K = len(top_neurons)
    curves = np.empty((M, n_grid, K), dtype=np.float32)
    for g_i in range(n_grid):
        x_norm_step = x_perp_norm + (gamma_u[g_i][None, :] @ D_g)  # (M, 768)
        x_phys_step = x_norm_step * global_rms + mu_center[None, :]
        x_ln = _layer_norm_np(x_phys_step, ln2_w, ln2_b)
        pre = x_ln @ W_in.T + b_in[None, :]
        curves[:, g_i, :] = _apply_mlp_act(pre, weights["act_fn"])

    # Mean tuning curve across contexts + context-gating (AND-gate) check!
    mean_curves = curves.mean(axis=0)  # (G, K)
    opcodes = {"spotlight_bandpass": 0, "u_cut_extremes": 0, "c_cut_ramp": 0, "weak_or_flat": 0}
    and_gate_count = 0
    neuron_details = []

    for k_i, nid in enumerate(top_neurons):
        y = mean_curves[:, k_i]
        y_min, y_max = float(y.min()), float(y.max())
        dyn_range = y_max - y_min
        peak_i = int(np.argmax(y))
        peak_u = float(u_grid[peak_i] / (2.0 * np.pi) if is_ring else u_grid[peak_i])

        # Context-sliding / AND-gate check: across the M real contexts, what is the peak activation?
        ctx_peaks = curves[:, :, k_i].max(axis=1)  # (M,)
        ctx_ranges = curves[:, :, k_i].max(axis=1) - curves[:, :, k_i].min(axis=1)
        frac_ctx_silent = float(np.mean(ctx_peaks < 0.25 * max(float(ctx_peaks.max()), 1e-6)))
        is_and_gate = (float(ctx_ranges.max()) >= 0.25) and (frac_ctx_silent >= 0.25)

        if dyn_range < 0.08:
            op = "weak_or_flat"
        elif is_ring:
            # On a circle, check angular FWHM (half-max width < 160 deg -> sharp directional spotlight!)
            half_lvl = y_min + 0.5 * dyn_range
            frac_above = float(np.mean(y >= half_lvl))
            op = "spotlight_bandpass" if frac_above <= 0.45 else "c_cut_ramp"
        else:
            rho = float(abs(spearmanr(u_grid, y).statistic))
            left_max = float(y[:5].max())
            right_max = float(y[-5:].max())
            mid_min = float(y[n_grid // 4 : (3 * n_grid) // 4].min())
            mid_max = float(y[n_grid // 4 : (3 * n_grid) // 4].max())
            ends_max = max(float(y[0]), float(y[-1]))
            # U-cut: BOTH tips high, middle dips well below the lower tip
            if min(left_max, right_max) - mid_min >= 0.35 * dyn_range and mid_min < min(left_max, right_max) - 0.15 * dyn_range:
                op = "u_cut_extremes"
            # Local Spotlight (Bandpass): interior peak strictly above BOTH endpoints!
            elif (0.12 <= peak_u <= 0.88) and (mid_max - ends_max >= 0.30 * dyn_range):
                op = "spotlight_bandpass"
            elif rho >= 0.80:
                op = "c_cut_ramp"
            else:
                op = "spotlight_bandpass" if (0.12 <= peak_u <= 0.88) else "c_cut_ramp"

        opcodes[op] += 1
        if is_and_gate and op != "weak_or_flat":
            and_gate_count += 1

        neuron_details.append({
            "neuron_id": int(nid),
            "opcode": op,
            "dyn_range": round(dyn_range, 3),
            "peak_u": round(peak_u, 3),
            "and_gate": bool(is_and_gate),
            "frac_ctx_silent": round(frac_ctx_silent, 2),
            "curve": [round(float(v), 4) for v in y],
        })

    return {
        "u_grid": [round(float(v / (2.0 * np.pi) if is_ring else v), 4) for v in u_grid],
        "opcode_counts": opcodes,
        "and_gate_count": and_gate_count,
        "neurons": neuron_details,
    }


def probe_gram_and_qk_heads(
    weights: Dict[str, Any],
    D_g: np.ndarray,
    chart,
    geom_class: str,
    raw_u_cloud: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Probe 1C: Empirical Toeplitz/Circulant Gram matrix + Attention QK M_g = D_g W_Q^T W_K D_g^T."""
    # 1. Empirical Kernel Gram Matrix Z Z^T ordered along compiled coordinate u
    u_enc = chart.encode(raw_u_cloud)
    order = np.argsort(u_enc)
    pick = order[np.linspace(0, len(order) - 1, min(80, len(order)), dtype=int)]
    Z_ord = raw_u_cloud[pick].astype(np.float32)
    Z_unit = Z_ord / (np.linalg.norm(Z_ord, axis=1, keepdims=True) + 1e-8)
    gram = Z_unit @ Z_unit.T  # (M, M)

    # Measure shift-invariance (how well G[i,j] is explained purely by lag |i - j|!)
    M = len(gram)
    is_ring = "Ring" in geom_class
    lag_mat = np.abs(np.arange(M)[:, None] - np.arange(M)[None, :])
    if is_ring:
        lag_mat = np.minimum(lag_mat, M - lag_mat)
    gram_fit = np.zeros_like(gram)
    for lag in np.unique(lag_mat):
        m = lag_mat == lag
        gram_fit[m] = gram[m].mean()
    toeplitz_r2 = float(1.0 - np.sum((gram - gram_fit) ** 2) / (np.sum((gram - gram.mean()) ** 2) + 1e-12))

    # 2. Pre-LN-folded Attention QK bilinear forms M_g^(h) = D_g (W_Q_tilde^(h))^T W_K_tilde^(h) D_g^T
    ln1_w = weights["ln1_w"]
    W_Q_t = weights["W_Q"] * ln1_w[None, :]  # (768, 768)
    W_K_t = weights["W_K"] * ln1_w[None, :]
    n_heads = weights["n_heads"]
    d_head = weights["d_head"]
    b_dim, d_in = D_g.shape

    rand_frames = _random_orthonormal_frames(100, b_dim, d_in, seed=seed + 33)
    heads_out = []

    for h in range(n_heads):
        s, e = h * d_head, (h + 1) * d_head
        Wq_h = W_Q_t[s:e, :]  # (64, 768)
        Wk_h = W_K_t[s:e, :]  # (64, 768)

        # Target M_g (3 x 3)
        M_g = (Wq_h @ D_g.T).T @ (Wk_h @ D_g.T) / math.sqrt(float(d_head))
        M_sym = 0.5 * (M_g + M_g.T)
        M_skew = 0.5 * (M_g - M_g.T)
        frob = float(np.linalg.norm(M_g, ord="fro"))
        sym_frob = float(np.linalg.norm(M_sym, ord="fro"))
        skew_frob = float(np.linalg.norm(M_skew, ord="fro"))
        skew_frac = skew_frob / (frob + 1e-12)
        eigs = np.sort(np.linalg.eigvalsh(M_sym))[::-1]

        # 100 random orthonormal 3D subspaces for THIS exact head
        null_frobs = np.empty(100, dtype=np.float64)
        for t in range(100):
            Rt = rand_frames[t]
            Mt = (Wq_h @ Rt.T).T @ (Wk_h @ Rt.T) / math.sqrt(float(d_head))
            null_frobs[t] = float(np.linalg.norm(Mt, ord="fro"))
        frob_z = float((frob - null_frobs.mean()) / (null_frobs.std() + 1e-6))
        enrich = float(frob / (null_frobs.mean() + 1e-8))

        if frob_z < 2.5:
            role = "background"
        elif skew_frac >= 0.35:
            role = "rotation_offset"
        elif float(eigs[0]) > 0 and float(eigs[-1]) < -0.35 * float(eigs[0]):
            role = "contrast_pairing"
        elif float(np.trace(M_sym)) > 0:
            role = "similarity_matching"
        else:
            role = "anti_similarity"

        heads_out.append({
            "head": h,
            "frob": round(frob, 4),
            "null_frob_mean": round(float(null_frobs.mean()), 4),
            "enrichment": round(enrich, 2),
            "frob_z": round(frob_z, 2),
            "skew_frac": round(skew_frac, 3),
            "sym_eigs": [round(float(v), 3) for v in eigs],
            "role": role,
        })

    top_heads = sorted(heads_out, key=lambda x: x["frob_z"], reverse=True)
    return {
        "toeplitz_kernel_r2": round(toeplitz_r2, 4),
        "gram_small": np.round(gram[::2, ::2], 3).tolist(),
        "n_enriched_heads_z_gt_3": int(sum(1 for h in heads_out if h["frob_z"] >= 3.0)),
        "max_head_enrichment": top_heads[0]["enrichment"],
        "max_head_z": top_heads[0]["frob_z"],
        "top_head_role": top_heads[0]["role"],
        "heads": heads_out,
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "opcode_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cpu"  # Weight projections & 16x41 forward slices are tiny & instant on CPU/GPU!

    # 7 headline blindly-discovered curved/ring manifolds across ALL 4 models
    targets = [
        ("dinov2", False, 3, 41, "Closed Ring (S1)", "DINOv2 L3 Color Wheel (S1)"),
        ("clip", False, 3, 24, "Closed Ring (S1)", "CLIP L3 Contrast Ring (S1)"),
        ("clip", False, 7, 151, "Closed Ring (S1)", "CLIP L7 Causal Ring (S1)"),
        ("clip", False, 7, 98, "Curved Arc", "CLIP L7 OCR Arc"),
        ("vit_sup", False, 7, 57, "Curved Arc", "ViT-Sup L7 Gothic<->Studio Arc"),
        ("gpt2", True, 3, 46, "Curved Arc", "GPT-2 L3 Pronoun->Name Arc"),
        ("gpt2", True, 7, 158, "Curved Arc", "GPT-2 L7 to->not->might Arc"),
    ]

    # Cache loaded transformer blocks per model so each model loads only once
    model_blocks_cache: Dict[str, List[Any]] = {}
    results: List[Dict[str, Any]] = []

    print("=" * 84, flush=True)
    print("EXPERIMENT 1: WEIGHT-LEVEL OPCODES & HOW DOWNSTREAM LAYERS READ SHAPES", flush=True)
    print("=" * 84, flush=True)

    for m_key, is_llm, L, blk_id, gcls, label in targets:
        print(f"\n[OpcodeAudit] {label} (Reading Layer {L} -> Downstream Block {L+1})...", flush=True)
        if m_key not in model_blocks_cache:
            if is_llm:
                _, lm = _load_llm(m_key, device=device)
                _, blks, _ = _get_lm_backbone_and_blocks(lm)
                model_blocks_cache[m_key] = blks
            else:
                _, vit = _load_vision_model(m_key, device=device)
                model_blocks_cache[m_key] = _get_encoder_layers(vit)

        # Layer L output is read directly by 0-indexed block `L` (which is 1-indexed Layer L+1!)
        next_block = model_blocks_cache[m_key][L]
        weights = extract_block_weights(m_key, next_block)

        # Load Layer L cached activations, stats, and BSF decoder
        if is_llm:
            norm_path = cache_dir / f"atlas_llm_{m_key}_l{L}_n1600_norm.npy"
            stats_path = cache_dir / f"atlas_llm_{m_key}_l{L}_n1600_stats.npz"
            ckpt_path = cache_dir / f"atlas_llm_bsf_{m_key}_l{L}_n1600_g256_b3_k6_ep120.pt"
        else:
            norm_path = cache_dir / f"atlas_{m_key}_l{L}_n3000_norm.npy"
            stats_path = cache_dir / f"atlas_{m_key}_l{L}_n3000_stats.npz"
            ckpt_path = cache_dir / f"atlas_bsf_{m_key}_l{L}_n3000_g256_b3_k6_ep120.pt"

        stats = np.load(stats_path)
        mu_pos = stats["mu_pos"]  # (n_pos, 768)
        global_rms = float(stats["global_rms"])
        mu_mean = mu_pos.mean(axis=0).astype(np.float32)

        norm_arr = np.load(norm_path)  # (N, n_pos, 768)
        n_pos = norm_arr.shape[1]
        d_in = norm_arr.shape[-1]
        flat_acts = norm_arr.reshape(-1, d_in)
        del norm_arr

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bsf = GrassmannianBSF(d_in, 256, 3, 6)
        bsf.load_state_dict(ckpt["model"])
        D_all = bsf.decoder.detach().cpu().numpy()  # (256, 3, 768)
        D_g = D_all[blk_id]

        # Encode on GPU if available for speed
        enc_dev = "cuda" if torch.cuda.is_available() else "cpu"
        bsf = bsf.to(enc_dev)
        enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
        act_idx = np.flatnonzero(enc["active_mask"][:, blk_id])
        raw_u = enc["z"][act_idx, blk_id, :]
        # Reconstruct exact physical Layer-L activations for a subsample of active tokens/patches
        rng = np.random.default_rng(42 + blk_id)
        sub_pick = act_idx[rng.choice(len(act_idx), size=min(128, len(act_idx)), replace=False)]
        sub_pos = sub_pick % n_pos
        raw_active_x = flat_acts[sub_pick] * global_rms + mu_pos[sub_pos]
        del enc, flat_acts, bsf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Compile bidirectional chart for causal 1D tuning curve sweep
        chart, chart_stats = compile_block_chart(raw_u, gcls)

        # Probe 1A: MLP Weight Energy + Multiplexing
        p1a = probe_mlp_weights_and_multiplexing(
            weights["W_in"], weights["W_out"], weights["ln2_w"], D_all, blk_id, seed=42 + blk_id
        )
        # Probe 1B: Causal 1D Tuning Curves
        p1b = probe_causal_1d_tuning_curves(
            weights, D_g, chart, gcls, raw_active_x, mu_mean, global_rms,
            top_neurons=p1a["top_neuron_indices"][:20], n_contexts=16, n_grid=41, seed=42 + blk_id,
        )
        # Probe 1C: Empirical Kernel Gram Matrix + Attention QK M_g Scan
        p1c = probe_gram_and_qk_heads(weights, D_g, chart, gcls, raw_u, seed=42 + blk_id)

        entry = {
            "label": label,
            "model": m_key,
            "layer": L,
            "downstream_layer": L + 1,
            "block_id": blk_id,
            "geom_class": gcls,
            "chart_r2": round(float(chart_stats["chart_r2"]), 4),
            "probe_1a_mlp_weights": p1a,
            "probe_1b_tuning_curves": p1b,
            "probe_1c_gram_and_qk": p1c,
        }
        results.append(entry)

        ops = p1b["opcode_counts"]
        print(
            f"  [1A MLP] max_align={p1a['max_align']*100:.1f}% ({p1a['max_enrichment_vs_rand']:.1f}x rand, Z={p1a['max_align_z']:.1f}) | "
            f"top10={p1a['top10_enrichment_vs_null']:.2f}x null (Z={p1a['top10_align_z']:.1f}) | "
            f"Multiplex 80%={p1a['multiplexing']['median_blocks_80pct']:.0f} blks (rand={p1a['multiplexing']['rand_median_blocks_80pct']:.0f})",
            flush=True,
        )
        print(
            f"  [1B Ops] Spotlights={ops['spotlight_bandpass']}, U-Cuts={ops['u_cut_extremes']}, "
            f"C-Cuts={ops['c_cut_ramp']}, AND-Gates={p1b['and_gate_count']} | "
            f"Top write_align={max(p1a['top_neuron_write_aligns'])*100:.1f}%",
            flush=True,
        )
        print(
            f"  [1C QK ] Toeplitz Gram R^2={p1c['toeplitz_kernel_r2']:.3f} | "
            f"Enriched Heads (Z>=3)={p1c['n_enriched_heads_z_gt_3']}/12 | "
            f"Max Head={p1c['max_head_enrichment']:.2f}x (Z={p1c['max_head_z']:.1f}, role={p1c['top_head_role']})",
            flush=True,
        )

    del model_blocks_cache
    gc.collect()

    # Save full JSON report
    json_path = out_dir / "opcode_audit_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Publication 2x2 Summary Plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))

    # Panel A: MLP Weight-Energy Max Enrichment & Attention QK Max Enrichment across all 7 manifolds
    ax = axes[0, 0]
    short_names = [f"{r['model'].upper()} L{r['layer']}\nBlk {r['block_id']}" for r in results]
    xs = np.arange(len(results))
    mlp_enr = [r["probe_1a_mlp_weights"]["max_enrichment_vs_rand"] for r in results]
    qk_enr = [r["probe_1c_gram_and_qk"]["max_head_enrichment"] for r in results]
    ax2 = ax.twinx()
    b1 = ax.bar(xs - 0.18, mlp_enr, width=0.35, color="#805ad5", label="Max MLP Neuron Align (x Random 0.39%) [L]")
    b2 = ax2.bar(xs + 0.18, qk_enr, width=0.35, color="#dd6b20", alpha=0.85, label="Max Attention QK ||M_g|| (x Null) [R]")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    for i in range(len(results)):
        ax.text(xs[i] - 0.18, mlp_enr[i] + 0.8, f"{mlp_enr[i]:.0f}x", ha="center", fontsize=8, fontweight="bold", color="#553c9a")
        ax2.text(xs[i] + 0.18, qk_enr[i] + 0.08, f"{qk_enr[i]:.1f}x", ha="center", fontsize=8, fontweight="bold", color="#9c4221")
    ax.set_title("A. Pre-LN-Folded Downstream Weight Alignment (MLP & Attention QK)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_ylabel("MLP Weight Energy / Random Baseline (0.39%)", color="#553c9a")
    ax2.set_ylabel("Attention QK ||M_g||_F / Random 3D Null", color="#9c4221")
    ax.legend(handles=[b1, b2], fontsize=8, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Causal 1D Tuning Curves showing real Spotlights, U-Cuts, and C-Cuts!
    ax = axes[0, 1]
    palette = ["#e53e3e", "#3182ce", "#38a169", "#d69e2e", "#805ad5", "#dd6b20"]
    plotted = 0
    for r_i, pick_idx in enumerate([0, 2, 4, 6]):  # DINOv2 Ring, CLIP Ring, ViT-Sup Arc, GPT-2 Arc
        r = results[pick_idx]
        u_g = r["probe_1b_tuning_curves"]["u_grid"]
        # Pick best Spotlight or U-Cut neuron if present, else strongest range neuron
        cands = sorted(
            r["probe_1b_tuning_curves"]["neurons"],
            key=lambda n: (n["opcode"] in ("spotlight_bandpass", "u_cut_extremes"), n["dyn_range"]),
            reverse=True,
        )
        best_n = cands[0]
        y = np.array(best_n["curve"], dtype=np.float32)
        y_norm = (y - y.min()) / (y.max() - y.min() + 1e-8)
        tag = f"{r['model'].upper()} L{r['layer']}->L{r['downstream_layer']} n{best_n['neuron_id']} [{best_n['opcode']}]"
        if best_n["and_gate"]:
            tag += " +AND"
        ax.plot(u_g, y_norm, lw=2.3, color=palette[plotted % len(palette)], label=tag)
        plotted += 1
    ax.set_title("B. Causal 1D Tuning Curves (Frozen x_perp, Sliding u Along Chart)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Compiled Intrinsic Manifold Coordinate u (normalized [0, 1])")
    ax.set_ylabel("Normalized Post-GELU Activation h_j(u)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="best")

    # Panel C: Empirical Kernel Gram Matrix Z Z^T on DINOv2 L3 Color Wheel (Toeplitz/Circulant Proof!)
    ax = axes[1, 0]
    gram0 = np.array(results[0]["probe_1c_gram_and_qk"]["gram_small"])
    im = ax.imshow(gram0, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_title(
        f"C. Empirical Kernel Gram Matrix Z Z^T: DINOv2 L3 Color Wheel "
        f"(Circulant R²={results[0]['probe_1c_gram_and_qk']['toeplitz_kernel_r2']:.3f})",
        fontsize=10.0, fontweight="bold",
    )
    ax.set_xlabel("Ordered Manifold Sample Index")
    ax.set_ylabel("Ordered Manifold Sample Index")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel D: MLP Neuron Multiplexing Distribution (How many of 256 BSF blocks carry 80% of weight energy?)
    ax = axes[1, 1]
    for r_i, col in [(0, "#2b6cb0"), (2, "#dd6b20"), (6, "#c53030")]:
        r = results[r_i]
        m = r["probe_1a_mlp_weights"]["multiplexing"]
        ax.hist(
            m["n_blocks_80pct_hist"], bins=25, alpha=0.45, density=True, color=col,
            label=f"{r['model'].upper()} L{r['downstream_layer']} MLP (med={m['median_blocks_80pct']:.0f}/256 blks)",
        )
    r_rand = results[0]["probe_1a_mlp_weights"]["multiplexing"]["rand_n80_hist"]
    ax.hist(r_rand, bins=25, histtype="step", lw=2.2, ls="--", color="black", density=True,
            label=f"Random 768D Vector Baseline (med={np.median(r_rand):.0f}/256 blks)")
    ax.set_title("D. MLP Weight Multiplexing Across All 256 BSF Subspaces", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("# of BSF Subspaces (out of 256) Needed for 80% of Neuron Weight Energy")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Weight-Level Opcode Audit: Pre-LN MLP Cuts, Causal 1D Tuning Curves, Kernel Grams & Attention QK",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plot_path = out_dir / "opcode_audit_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== OPCODE AUDIT COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
