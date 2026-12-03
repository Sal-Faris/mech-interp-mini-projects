"""In-Distribution Manifold Feature Visualization (Counterfactual Anchoring + MACO Natural Prior).

Addresses the classic deep-layer feature-visualization problem: unconstrained
Fourier optimization matches the 3 coordinates of 1 BSF block while letting the
other 765 dimensions drift far out-of-distribution (OOD), producing surreal textures.

This script builds a 3-row side-by-side comparison for the EXACT same 6 target
coordinates along each discovered manifold:

    Row 1 — Closest Real Natural Photos (100% in-distribution ground truth)
    Row 2 — Real-Photo Counterfactual Morph (Option 1: starts from ONE real photo,
            steers ONLY Block g along the manifold while anchoring the orthogonal
            765D residual + Layer-2 perceptual features to the real photo)
    Row 3 — MACO + Empirical Natural-Activation Prior (Option 2: from-scratch
            synthesis locking non-DC Fourier magnitudes to the exact empirical
            Imagenette amplitude spectrum + penalizing Layer-L Mahalanobis OOD
            distance from the natural dataset distribution)

It also measures and logs the exact **Natural Mahalanobis OOD Score** (where
real Imagenette patches average ~1.0) across all methods so visual cleanliness
is backed by a quantitative in-distribution metric.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _order_points_along_manifold,
    _run_block,
)
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.manifold_viz_batch import _COLOR_CORR_NORM, _jitter_and_scale
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import preprocess_cloud


def compute_natural_amplitude_spectrum(
    image_paths: List[Path],
    n_samples: int = 256,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute the empirical average 2D Fourier amplitude spectrum of natural images.

    Used by MACO (Fel et al., 2023) to lock non-DC frequency magnitudes to the
    exact natural-image spectrum while optimizing only phase + bounded DC mean.
    """
    step = max(1, len(image_paths) // n_samples)
    chosen = image_paths[::step][:n_samples]
    acc = None
    for p in chosen:
        im = np.asarray(load_center_cropped_224(p, size=224), dtype=np.float32) / 255.0
        t = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0) - 0.5  # (1, 3, 224, 224)
        mag = torch.abs(torch.fft.rfft2(t, norm="ortho"))
        acc = mag if acc is None else (acc + mag)
    amp = (acc / float(len(chosen))).to(device)
    return amp  # (1, 3, 224, 113)


def compute_natural_mahalanobis_stats(
    flat_acts: np.ndarray,
    n_sample: int = 12000,
    reg_frac: float = 0.02,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Fit a regularized empirical Gaussian (PCA/Mahalanobis) prior on real Layer-L activations.

    Returns:
        mu_real: (d,) mean of real activations
        V: (d, d) orthonormal eigenvectors (rows)
        inv_var: (d,) 1 / (var_j + tau), scaled so real patches average ~1.0
        real_ood_median: median score on real natural patches
    """
    rng = np.random.default_rng(seed)
    n = flat_acts.shape[0]
    sub = flat_acts[rng.choice(n, size=min(n, n_sample), replace=False)].astype(np.float32)
    mu = sub.mean(axis=0, keepdims=True)
    xc = sub - mu
    # Covariance eigendecomposition (768x768 is tiny & instant!)
    cov = (xc.T @ xc) / float(len(xc) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    tau = float(reg_frac * np.mean(eigvals))
    inv_var = 1.0 / (eigvals + tau)
    # Check empirical score on real patches
    proj = xc @ eigvecs
    scores = np.mean((proj ** 2) * inv_var[None, :], axis=1)
    scale_factor = float(np.median(scores))
    inv_var_norm = inv_var / max(scale_factor, 1e-6)

    return (
        torch.as_tensor(mu[0], dtype=torch.float32, device=device),
        torch.as_tensor(eigvecs, dtype=torch.float32, device=device),
        torch.as_tensor(inv_var_norm, dtype=torch.float32, device=device),
        1.0,
    )


def mahalanobis_ood_score(
    x_norm: torch.Tensor,
    mu_real: torch.Tensor,
    eigvecs: torch.Tensor,
    inv_var_norm: torch.Tensor,
) -> torch.Tensor:
    """Compute regularized Mahalanobis OOD energy (~1.0 for real natural patches)."""
    diff = x_norm - mu_real
    proj = diff @ eigvecs
    return torch.mean((proj ** 2) * inv_var_norm)


def _crop_around_patch(
    img_np: np.ndarray,
    patch_grid_idx: int,
    grid_size: int,
    crop_size: int = 160,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Crop a natural 224x224 image centered around a ViT patch (clamped to image bounds).

    Returns (cropped_img, (box_x, box_y, box_w, box_h)) for drawing the exact target patch.
    """
    patch_px = 224.0 / float(grid_size)
    pr = int(patch_grid_idx // grid_size)
    pc = int(patch_grid_idx % grid_size)
    cy = (pr + 0.5) * patch_px
    cx = (pc + 0.5) * patch_px

    half = crop_size // 2
    y0 = int(round(cy - half))
    x0 = int(round(cx - half))
    y0 = max(0, min(224 - crop_size, y0))
    x0 = max(0, min(224 - crop_size, x0))

    crop = img_np[y0 : y0 + crop_size, x0 : x0 + crop_size]
    bx = pc * patch_px - x0
    by = pr * patch_px - y0
    return crop, (bx, by, patch_px, patch_px)


def _delta_fourier_to_rgb(
    spec_delta: torch.Tensor,
    scale_lowfreq: torch.Tensor,
    color_mat: torch.Tensor,
    max_amp: float = 0.42,
) -> torch.Tensor:
    """Smooth low-frequency, color-correlated edit delta in [-max_amp, +max_amp]."""
    spec_c = torch.view_as_complex(spec_delta) * scale_lowfreq
    raw = torch.fft.irfft2(spec_c, s=(224, 224), norm="ortho")
    corr = torch.einsum("cd,bdhw->bchw", color_mat, raw)
    return max_amp * torch.tanh(corr * 1.8)


def _maco_phase_to_rgb(
    phase: torch.Tensor,
    dc_offset: torch.Tensor,
    nat_amp: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MACO parameterization: lock non-DC Fourier magnitudes to natural Imagenette spectrum.

    Returns (rgb_clamped, img_raw) so saturation regularization can apply smooth
    gradients on pre-clamped pixels outside [0, 1].
    """
    cos_p = torch.cos(phase)
    sin_p = torch.sin(phase)
    spec = torch.complex(nat_amp * cos_p, nat_amp * sin_p)
    # Allow DC (0, 0) component to shift mean brightness/color within natural bounds
    dc_val = 224.0 * 0.36 * torch.tanh(dc_offset)  # mean shift in ~[-0.36, +0.36]
    spec = spec.clone()
    spec[:, :, 0, 0] = torch.complex(dc_val[:, :, 0], torch.zeros_like(dc_val[:, :, 0]))
    img_raw = torch.fft.irfft2(spec, s=(224, 224), norm="ortho") + 0.5
    return torch.clamp(img_raw, 0.0, 1.0), img_raw


def run_indist_comparison(
    model_key: str,
    layer: int,
    block_id: int,
    geom_class: str,
    subtitle: str,
    image_paths: List[Path],
    nat_amp: torch.Tensor,
    cache_dir: Path,
    out_dir: Path,
    n_targets: int = 6,
    cf_steps: int = 110,
    maco_steps: int = 150,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate the 3-row In-Distribution Manifold Visualization comparison for one block."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[InDistViz] {model_key.upper()} L{layer} Blk {block_id} ({geom_class} — {subtitle})...", flush=True)

    stats = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz")
    mu_pos = stats["mu_pos"]
    global_rms = float(stats["global_rms"])
    sel_indices = stats["patch_indices"]
    n_sel = len(sel_indices)

    grid_size = int(MODEL_SPECS[model_key]["grid_size"])
    center_r, center_c = grid_size // 2, grid_size // 2
    sel_pos_i = int(np.argmin([
        (int(p // grid_size) - center_r) ** 2 + (int(p % grid_size) - center_c) ** 2
        for p in sel_indices
    ]))
    target_patch_grid_idx = int(sel_indices[sel_pos_i])
    mu_center = torch.as_tensor(mu_pos[sel_pos_i], dtype=torch.float32, device=device)

    # Load cached normalized activations & BSF decoder
    norm_arr = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy")
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    # Fit natural Layer-L Mahalanobis OOD prior from real dataset activations
    mu_real, eigvecs, inv_var_norm, _ = compute_natural_mahalanobis_stats(
        flat_acts, n_sample=12000, reg_frac=0.02, seed=seed, device=device
    )

    ckpt = torch.load(
        cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt",
        map_location=device,
        weights_only=False,
    )
    bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf.load_state_dict(ckpt["model"])
    d_g_np = bsf.decoder[block_id].detach().cpu().numpy()

    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    active_flat_idx = np.flatnonzero(enc["active_mask"][:, block_id])
    raw_pts = enc["z"][active_flat_idx, block_id, :]
    del enc, flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Order manifold points and pick 6 evenly spaced targets
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(raw_pts, axis=1)
    keep_mask = norms >= np.percentile(norms, 5.0)
    cut_pts = raw_pts[keep_mask]
    cut_flat_idx = active_flat_idx[keep_mask]

    pts_norm, sub_i = preprocess_cloud(cut_pts, n_fps=200, rng=rng)
    fps_raw_u = cut_pts[sub_i]

    c = pts_norm - pts_norm.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    order, coord = _order_points_along_manifold(pts_norm, geom_class)
    pick_pos = np.linspace(0, len(order) - 1, n_targets, endpoint=(geom_class != "Closed Ring (S1)"), dtype=int)
    chosen_local = order[pick_pos]
    target_us = fps_raw_u[chosen_local]
    tile_labels = [f"#{k+1} (t={coord[loc]:.2f})" for k, loc in enumerate(chosen_local)]

    # ------------------------------------------------------------------
    # Row 1: Closest Real Natural Photos for each target coordinate u*_k
    # ------------------------------------------------------------------
    real_crops = []
    real_boxes = []
    real_meta = []
    used_imgs = set()
    for k_i in range(n_targets):
        dists = np.linalg.norm(cut_pts - target_us[k_i][None, :], axis=1)
        order_nn = np.argsort(dists)
        best_j = int(order_nn[0])
        for cand in order_nn[:50]:
            img_i = int(cut_flat_idx[int(cand)] // n_sel)
            if img_i not in used_imgs:
                best_j = int(cand)
                used_imgs.add(img_i)
                break
        f_idx = int(cut_flat_idx[best_j])
        img_i = f_idx // n_sel
        pos_i = f_idx % n_sel
        p_grid = int(sel_indices[pos_i])
        im_np = np.asarray(load_center_cropped_224(image_paths[img_i], size=224), dtype=np.float32) / 255.0
        crop, box = _crop_around_patch(im_np, p_grid, grid_size, crop_size=160)
        real_crops.append(crop)
        real_boxes.append(box)
        real_meta.append({"img_idx": img_i, "patch_grid": p_grid})

    # Pick ONE clean real anchor photo whose CENTER patch (`sel_pos_i`) is active on this block
    center_mask = (cut_flat_idx % n_sel) == sel_pos_i
    if np.any(center_mask):
        cand_idx = np.flatnonzero(center_mask)
        mid_u = target_us[n_targets // 2]
        anchor_j = cand_idx[int(np.argmin(np.linalg.norm(cut_pts[cand_idx] - mid_u[None, :], axis=1)))]
    else:
        mid_u = target_us[n_targets // 2]
        anchor_j = int(np.argmin(np.linalg.norm(cut_pts - mid_u[None, :], axis=1)))
    anchor_img_i = int(cut_flat_idx[anchor_j] // n_sel)
    anchor_im_np = np.asarray(load_center_cropped_224(image_paths[anchor_img_i], size=224), dtype=np.float32) / 255.0
    anchor_crop, anchor_box = _crop_around_patch(anchor_im_np, target_patch_grid_idx, grid_size, crop_size=160)

    # ------------------------------------------------------------------
    # Load frozen ViT for Row 2 (Counterfactual) & Row 3 (MACO + NatPrior)
    # ------------------------------------------------------------------
    processor, vit = _load_vision_model(model_key, device=device)
    for p in vit.parameters():
        p.requires_grad_(False)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    tok_idx = n_prefix + target_patch_grid_idx

    img_mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    d_g = torch.as_tensor(d_g_np, dtype=torch.float32, device=device)  # (3, 768)
    color_mat = torch.as_tensor(_COLOR_CORR_NORM, dtype=torch.float32, device=device)

    fy = torch.fft.fftfreq(224, device=device)[:, None]
    fx = torch.fft.rfftfreq(224, device=device)[None, :]
    freqs = torch.sqrt(fx * fx + fy * fy)
    # Smooth low-frequency decay for counterfactual edits (prevents adversarial dust)
    scale_lowfreq = 1.0 / torch.clamp(freqs, min=1.0 / 224.0) ** 1.55
    scale_lowfreq = (scale_lowfreq / scale_lowfreq.mean()).view(1, 1, 224, 113)

    # Precompute anchor photo's clean activations (Layer 2 perceptual + Layer L orthogonal residual)
    anchor_rgb = torch.from_numpy(anchor_im_np).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        h_a = _embed_pixels(vit, (anchor_rgb - img_mean) / img_std)
        h2_anchor = None
        for l_i, blk in enumerate(enc_layers[:layer], start=1):
            h_a = _run_block(blk, h_a)
            if l_i == 2:
                h2_anchor = h_a[:, n_prefix:, :].detach()
        x_norm_anchor = ((h_a[0, tok_idx] - mu_center) / global_rms).detach()
        u_anchor = d_g @ x_norm_anchor
        x_perp_anchor = x_norm_anchor - (d_g.T @ u_anchor)
        x_perp_anchor_energy = float(torch.mean(x_perp_anchor ** 2).item()) + 1e-6
        h2_anchor_energy = float(torch.mean(h2_anchor ** 2).item()) + 1e-6
        anchor_ood = float(mahalanobis_ood_score(x_norm_anchor, mu_real, eigvecs, inv_var_norm).item())

    # ------------------------------------------------------------------
    # Row 2: Option 1 — Real-Photo Counterfactual Morph (Off-Block Anchored)
    # ------------------------------------------------------------------
    cf_crops, cf_errs, cf_oods, cf_orth_drifts = [], [], [], []
    print(f"  [Option 1] Real-Photo Counterfactual Morph (anchor img #{anchor_img_i}, OOD={anchor_ood:.2f})...", flush=True)
    for k_i in range(n_targets):
        torch.manual_seed(seed + 100 + k_i * 17)
        target_u = torch.as_tensor(target_us[k_i], dtype=torch.float32, device=device)
        spec_delta = torch.nn.Parameter(torch.zeros(1, 3, 224, 113, 2, device=device))
        opt = torch.optim.Adam([spec_delta], lr=0.055)

        for step_i in range(cf_steps):
            opt.zero_grad()
            delta = _delta_fourier_to_rgb(spec_delta, scale_lowfreq, color_mat, max_amp=0.45)
            rgb = torch.clamp(anchor_rgb + delta, 0.0, 1.0)
            # Small jitter (+-2 px) so edits remain spatially natural, not single-pixel exploits
            if step_i < cf_steps - 15:
                dx = int(torch.randint(-2, 3, (1,)).item())
                dy = int(torch.randint(-2, 3, (1,)).item())
                rgb_in = torch.roll(rgb, shifts=(dy, dx), dims=(2, 3))
            else:
                rgb_in = rgb

            h = _embed_pixels(vit, (rgb_in - img_mean) / img_std)
            h2_cur = None
            for l_i, blk in enumerate(enc_layers[:layer], start=1):
                h = _run_block(blk, h)
                if l_i == 2:
                    h2_cur = h[:, n_prefix:, :]

            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_pred = d_g @ x_norm
            x_perp = x_norm - (d_g.T @ u_pred)

            loss_u = F.mse_loss(u_pred, target_u)
            loss_orth = torch.mean((x_perp - x_perp_anchor) ** 2) / x_perp_anchor_energy
            loss_perc = torch.mean((h2_cur - h2_anchor) ** 2) / h2_anchor_energy
            ood_cur = mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm)
            loss_ood = F.relu(ood_cur - 1.35)
            tv_d = (delta[:, :, :, 1:] - delta[:, :, :, :-1]).abs().mean() + (delta[:, :, 1:, :] - delta[:, :, :-1, :]).abs().mean()
            l2_d = (delta ** 2).mean()

            loss = loss_u + 1.8 * loss_orth + 0.9 * loss_perc + 0.35 * loss_ood + 0.35 * tv_d + 0.25 * l2_d
            loss.backward()
            opt.step()

        with torch.no_grad():
            delta_f = _delta_fourier_to_rgb(spec_delta, scale_lowfreq, color_mat, max_amp=0.45)
            rgb_f = torch.clamp(anchor_rgb + delta_f, 0.0, 1.0)
            h = _embed_pixels(vit, (rgb_f - img_mean) / img_std)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_f = d_g @ x_norm
            x_perp_f = x_norm - (d_g.T @ u_f)
            err = float(torch.linalg.norm(u_f - target_u).item() / max(float(torch.linalg.norm(target_u).item()), 1e-6))
            ood_val = float(mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm).item())
            orth_rel = float(torch.linalg.norm(x_perp_f - x_perp_anchor).item() / max(float(torch.linalg.norm(x_perp_anchor).item()), 1e-6))
            cf_errs.append(round(err, 3))
            cf_oods.append(round(ood_val, 2))
            cf_orth_drifts.append(round(orth_rel, 3))

            im_np = rgb_f[0].permute(1, 2, 0).cpu().numpy()
            crop, _ = _crop_around_patch(im_np, target_patch_grid_idx, grid_size, crop_size=160)
            cf_crops.append(crop)

    # ------------------------------------------------------------------
    # Row 3: Option 2 — MACO (Natural Amplitude Lock) + Mahalanobis Prior
    # ------------------------------------------------------------------
    maco_crops, maco_errs, maco_oods = [], [], []
    print(f"  [Option 2] MACO Natural-Spectrum + Mahalanobis Prior Synthesis...", flush=True)
    for k_i in range(n_targets):
        torch.manual_seed(seed + 500 + k_i * 29)
        target_u = torch.as_tensor(target_us[k_i], dtype=torch.float32, device=device)
        phase = torch.nn.Parameter(torch.empty(1, 3, 224, 113, device=device).uniform_(-np.pi, np.pi))
        dc_offset = torch.nn.Parameter(torch.zeros(1, 3, 1, device=device))
        opt = torch.optim.Adam([phase, dc_offset], lr=0.14)

        for step_i in range(maco_steps):
            opt.zero_grad()
            rgb, img_raw = _maco_phase_to_rgb(phase, dc_offset, nat_amp)
            rgb_aug = _jitter_and_scale(rgb) if step_i < maco_steps - 15 else rgb

            h = _embed_pixels(vit, (rgb_aug - img_mean) / img_std)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)

            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_pred = d_g @ x_norm

            loss_u = F.mse_loss(u_pred, target_u)
            ood_cur = mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm)
            loss_ood = F.relu(ood_cur - 1.25)
            tv = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean() + (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean()
            # Keep pre-clamped MACO image smoothly inside natural [0.02, 0.98] dynamic range
            sat_pen = F.relu((img_raw - 0.5).abs() - 0.48).pow(2).mean()

            loss = loss_u + 0.55 * loss_ood + 0.14 * tv + 4.0 * sat_pen
            loss.backward()
            opt.step()

        with torch.no_grad():
            rgb_f, _ = _maco_phase_to_rgb(phase, dc_offset, nat_amp)
            h = _embed_pixels(vit, (rgb_f - img_mean) / img_std)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_f = d_g @ x_norm
            err = float(torch.linalg.norm(u_f - target_u).item() / max(float(torch.linalg.norm(target_u).item()), 1e-6))
            ood_val = float(mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm).item())
            maco_errs.append(round(err, 3))
            maco_oods.append(round(ood_val, 2))

            im_np = rgb_f[0].permute(1, 2, 0).cpu().numpy()
            crop, _ = _crop_around_patch(im_np, target_patch_grid_idx, grid_size, crop_size=160)
            maco_crops.append(crop)

    # Also measure OOD baseline of unconstrained Fourier on point #3 for quantitative comparison
    torch.manual_seed(seed + 999)
    target_u_mid = torch.as_tensor(target_us[n_targets // 2], dtype=torch.float32, device=device)
    scale_base = 1.0 / torch.clamp(freqs, min=1.0 / 224.0) ** 1.25
    scale_base = (scale_base / scale_base.mean()).view(1, 1, 224, 113)
    spec_u = torch.nn.Parameter(torch.randn(1, 3, 224, 113, 2, device=device) * 0.08)
    opt_u = torch.optim.Adam([spec_u], lr=0.075)
    for _ in range(120):
        opt_u.zero_grad()
        sc = torch.view_as_complex(spec_u) * scale_base
        raw = torch.fft.irfft2(sc, s=(224, 224), norm="ortho")
        rgb = torch.sigmoid(torch.einsum("cd,bdhw->bchw", color_mat, raw) * 2.2)
        h = _embed_pixels(vit, (_jitter_and_scale(rgb) - img_mean) / img_std)
        for blk in enc_layers[:layer]:
            h = _run_block(blk, h)
        u_pred = d_g @ ((h[0, tok_idx] - mu_center) / global_rms)
        tv = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean() + (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean()
        (F.mse_loss(u_pred, target_u_mid) + 0.18 * tv + 0.025 * (spec_u ** 2).mean()).backward()
        opt_u.step()
    with torch.no_grad():
        sc = torch.view_as_complex(spec_u) * scale_base
        rgb = torch.sigmoid(torch.einsum("cd,bdhw->bchw", color_mat, torch.fft.irfft2(sc, s=(224, 224), norm="ortho")) * 2.2)
        h = _embed_pixels(vit, (rgb - img_mean) / img_std)
        for blk in enc_layers[:layer]:
            h = _run_block(blk, h)
        unconstrained_ood = float(
            mahalanobis_ood_score((h[0, tok_idx] - mu_center) / global_rms, mu_real, eigvecs, inv_var_norm).item()
        )

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # ------------------------------------------------------------------
    # Plot crisp 3-row x 6-col side-by-side comparison + left 3D & anchor column
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(17.5, 8.8))
    gs = fig.add_gridspec(3, 7, width_ratios=[1.65, 1, 1, 1, 1, 1, 1], wspace=0.12, hspace=0.26)

    # Top-left (rows 0..1): 3D manifold scatter
    ax3d = fig.add_subplot(gs[0:2, 0], projection="3d")
    cmap = "hsv" if geom_class == "Closed Ring (S1)" else "viridis"
    ax3d.scatter(pca[:, 0], pca[:, 1], pca[:, 2], c=coord, cmap=cmap, s=16, alpha=0.55)
    ax3d.scatter(pca[chosen_local, 0], pca[chosen_local, 1], pca[chosen_local, 2], c="black", s=65, depthshade=False)
    for k_i, loc_i in enumerate(chosen_local):
        ax3d.text(pca[loc_i, 0], pca[loc_i, 1], pca[loc_i, 2], f" {k_i+1}", fontsize=8.5, fontweight="bold")
    ax3d.view_init(elev=35, azim=-55)
    ax3d.set_xlabel("PC1", fontsize=7.5)
    ax3d.set_ylabel("PC2", fontsize=7.5)
    ax3d.set_zlabel("PC3", fontsize=7.5)
    ax3d.set_title(
        f"{model_key.upper()} L{layer} Blk {block_id}\n[{geom_class}]\n"
        f"Unconstrained OOD={unconstrained_ood:.2f} (Real=1.0)",
        fontsize=8.8,
    )

    # Bottom-left (row 2): Untouched anchor photo used for Row 2 counterfactuals
    ax_anc = fig.add_subplot(gs[2, 0])
    ax_anc.imshow(anchor_crop)
    bx, by, bw, bh = anchor_box
    ax_anc.add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="#ffeb3b", linewidth=1.6, linestyle="--"))
    ax_anc.set_title(f"Row 2 Start Photo (untouched)\nOOD={anchor_ood:.2f} (box = target patch)", fontsize=8.0)
    ax_anc.axis("off")

    row_titles = [
        "Row 1: Closest Real Photos\n(100% In-Distribution)",
        "Row 2: Real-Photo Counterfactual\n(Off-Block + L2 Anchored)",
        "Row 3: MACO + Natural Prior\n(From-Scratch, Phase-Only)",
    ]

    for k_i in range(n_targets):
        # Row 1: Real NN
        ax1 = fig.add_subplot(gs[0, 1 + k_i])
        ax1.imshow(real_crops[k_i])
        bx, by, bw, bh = real_boxes[k_i]
        ax1.add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="#ffeb3b", linewidth=1.5, linestyle="--"))
        ax1.set_title(f"{tile_labels[k_i]}\nReal NN (OOD~1.0)", fontsize=8.0)
        if k_i == 0:
            ax1.set_ylabel(row_titles[0], fontsize=8.5, fontweight="bold")
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Row 2: Real-Photo Counterfactual
        ax2 = fig.add_subplot(gs[1, 1 + k_i])
        ax2.imshow(cf_crops[k_i])
        ax2.set_title(f"err={cf_errs[k_i]:.2f} | OOD={cf_oods[k_i]:.2f}", fontsize=8.0)
        if k_i == 0:
            ax2.set_ylabel(row_titles[1], fontsize=8.5, fontweight="bold")
        ax2.set_xticks([])
        ax2.set_yticks([])

        # Row 3: MACO + Natural Prior
        ax3 = fig.add_subplot(gs[2, 1 + k_i])
        ax3.imshow(maco_crops[k_i])
        ax3.set_title(f"err={maco_errs[k_i]:.2f} | OOD={maco_oods[k_i]:.2f}", fontsize=8.0)
        if k_i == 0:
            ax3.set_ylabel(row_titles[2], fontsize=8.5, fontweight="bold")
        ax3.set_xticks([])
        ax3.set_yticks([])

    fig.suptitle(
        f"In-Distribution Manifold Visualization: {model_key.upper()} L{layer} Blk {block_id} — {subtitle} "
        f"(OOD: Unconstrained={unconstrained_ood:.2f} -> Counterfactual={np.mean(cf_oods):.2f}, MACO={np.mean(maco_oods):.2f})",
        fontsize=11.0,
    )
    out_path = out_dir / f"{model_key}_L{layer}_blk{block_id}_indist.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    dt = time.time() - t0
    res = {
        "model": model_key,
        "layer": layer,
        "block_id": block_id,
        "geom_class": geom_class,
        "file": out_path.name,
        "real_ood_baseline": 1.0,
        "anchor_photo_ood": round(anchor_ood, 2),
        "unconstrained_fourier_ood": round(unconstrained_ood, 2),
        "counterfactual_mean_err": round(float(np.mean(cf_errs)), 3),
        "counterfactual_mean_ood": round(float(np.mean(cf_oods)), 2),
        "counterfactual_mean_orth_drift": round(float(np.mean(cf_orth_drifts)), 3),
        "maco_mean_err": round(float(np.mean(maco_errs)), 3),
        "maco_mean_ood": round(float(np.mean(maco_oods)), 2),
        "cf_errs": cf_errs,
        "cf_oods": cf_oods,
        "maco_errs": maco_errs,
        "maco_oods": maco_oods,
        "elapsed_s": round(dt, 1),
    }
    print(
        f"  Saved {out_path.name} in {dt:.1f}s | OOD: Unconstrained={unconstrained_ood:.2f} -> "
        f"CF={res['counterfactual_mean_ood']:.2f} (err={res['counterfactual_mean_err']:.3f}), "
        f"MACO={res['maco_mean_ood']:.2f} (err={res['maco_mean_err']:.3f})",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "manifold_viz_indist"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[InDistViz] Loading Imagenette-320 subset (n=3000) & empirical Fourier amplitude spectrum...", flush=True)
    data = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    nat_amp = compute_natural_amplitude_spectrum(data["image_paths"], n_samples=256, device=device)

    targets = [
        ("vit_sup", 7, 57, "Curved Arc", "ViT-Sup L7 Gothic-to-Sky Arc"),
        ("clip", 7, 151, "Closed Ring (S1)", "CLIP L7 Causal Ring (3.1x Curve/Chord)"),
        ("clip", 11, 235, "Helix / 3D Curve", "CLIP L11 3D Curve (Deep Stress Test)"),
    ]

    results = []
    for m_key, L, blk_id, cls, subtitle in targets:
        res = run_indist_comparison(
            model_key=m_key,
            layer=L,
            block_id=blk_id,
            geom_class=cls,
            subtitle=subtitle,
            image_paths=data["image_paths"],
            nat_amp=nat_amp,
            cache_dir=cache_dir,
            out_dir=out_dir,
        )
        results.append(res)

    json_path = out_dir / "indist_metrics.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL 3 IN-DISTRIBUTION COMPARISONS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved metrics: {json_path}", flush=True)


if __name__ == "__main__":
    main()
