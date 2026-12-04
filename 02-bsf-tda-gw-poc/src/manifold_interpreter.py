"""General In-Distribution Manifold Interpreter (YCbCr-MACO + Empirical Mahalanobis Prior).

A general-purpose tool to visually interpret ANY blindly-discovered geometric
structure (`Closed Ring (S1)`, `Curved Arc`, `Helix / 3D Curve`, `2D Sheet / Disk`,
`Discrete Clusters`, `Branching / Starburst`) across DINOv2, CLIP, and Supervised ViT,
producing optimized inputs that stay genuinely on the natural-image distribution.

Why YCbCr-MACO + Empirical Layer-L Mahalanobis Prior?
    1. **YCbCr-MACO (Luminance-Chrominance Natural Spectrum Lock):**
       Natural images carry sharp edges in luminance (Y) while chrominance (Cb, Cr)
       is much lower-amplitude and smoother. Locking the empirical Imagenette Fourier
       amplitude spectra separately in Y, Cb, and Cr eliminates the rainbow/pastel
       color fringing of independent-RGB MACO while preserving vivid true colors
       when a manifold genuinely encodes hue (e.g., DINOv2 L3 Blk 41 Color Wheel).
    2. **Layer-L Empirical Mahalanobis Prior:**
       Fits the exact 768x768 empirical natural-activation covariance of Layer L from
       cached Imagenette activations and penalizes OOD drift across ALL 768 dims
       (keeping OOD ~ 1.0 = real photos) while matching the 3D manifold target `u*`.
    3. **Geometry-Aware Layouts:**
       - 1D / Curve / Ring / Cluster / Branching: 2-row comparison (Row 1 = Closest
         Real Natural Photos, Row 2 = YCbCr-MACO + Natural Prior Optimized Inputs).
       - 2D Sheet / Disk: Side-by-side 3x3 Real NN grid and 3x3 YCbCr-MACO grid
         across the exact same (PC1, PC2) intrinsic coordinates.

Usage:
    # Run the 5-manifold cross-architecture showcase:
    python src/manifold_interpreter.py --all-showcase

    # Or interpret any specific cached manifold:
    python src/manifold_interpreter.py --model clip --layer 11 --block 235 --geom "Helix / 3D Curve"
"""

from __future__ import annotations

import argparse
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
from src.manifold_viz_batch import _jitter_and_scale
from src.manifold_viz_in_dist import (
    _crop_around_patch,
    compute_natural_mahalanobis_stats,
    mahalanobis_ood_score,
)
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import preprocess_cloud


# Exact BT.601 RGB <-> YCbCr conversion matrices (with Y centered by -0.5 for FFT)
_RGB_TO_YCBCR = np.array(
    [
        [0.299000, 0.587000, 0.114000],
        [-0.168736, -0.331264, 0.500000],
        [0.500000, -0.418688, -0.081312],
    ],
    dtype=np.float32,
)
_YCBCR_TO_RGB = np.array(
    [
        [1.000000, 0.000000, 1.402000],
        [1.000000, -0.344136, -0.714136],
        [1.000000, 1.772000, 0.000000],
    ],
    dtype=np.float32,
)


def compute_natural_ycbcr_spectrum(
    image_paths: List[Path],
    n_samples: int = 256,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute the empirical mean 2D Fourier amplitude spectrum in BT.601 YCbCr space.

    Returns tensor of shape (1, 3, 224, 113) for [Y - 0.5, Cb, Cr].
    """
    m = torch.as_tensor(_RGB_TO_YCBCR, dtype=torch.float32)
    step = max(1, len(image_paths) // n_samples)
    chosen = image_paths[::step][:n_samples]
    acc = None
    for p in chosen:
        im = np.asarray(load_center_cropped_224(p, size=224), dtype=np.float32) / 255.0
        rgb = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 224, 224)
        ycbcr = torch.einsum("cd,bdhw->bchw", m, rgb)
        ycbcr[:, 0:1] = ycbcr[:, 0:1] - 0.5  # center luminance around 0
        mag = torch.abs(torch.fft.rfft2(ycbcr, norm="ortho"))
        acc = mag if acc is None else (acc + mag)
    amp = (acc / float(len(chosen))).to(device)
    return amp


def _ycbcr_maco_to_rgb(
    phase: torch.Tensor,
    dc_offset: torch.Tensor,
    lowfreq_gain: torch.Tensor,
    lowfreq_mask: torch.Tensor,
    nat_amp_ycbcr: torch.Tensor,
    ycbcr_to_rgb: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize natural-color RGB via YCbCr phase-locked MACO.

    - Non-DC mid/high frequencies are strictly locked to natural Imagenette (Y, Cb, Cr) amplitudes.
    - Very low spatial frequencies (broad lighting/shapes) have mild bounded modulation so
      flat backgrounds (sky, studio walls) or solid color patches can smoothly attenuate contrast.
    - DC (0, 0) adapts within natural Y/Cb/Cr bounds.
    """
    # Gentle low-frequency amplitude modulation in [0.45x, 1.55x]; mid/high freqs fixed at 1.0x
    mod = torch.exp(0.55 * torch.tanh(lowfreq_gain) * lowfreq_mask)
    amp = nat_amp_ycbcr * mod

    spec = torch.complex(amp * torch.cos(phase), amp * torch.sin(phase))
    # Bounded DC shifts: Y in [-0.38, +0.38], Cb & Cr in [-0.30, +0.30]
    dc_limits = torch.tensor([0.38, 0.30, 0.30], device=phase.device).view(1, 3, 1)
    dc_val = 224.0 * dc_limits * torch.tanh(dc_offset)
    spec = spec.clone()
    spec[:, :, 0, 0] = torch.complex(dc_val[:, :, 0], torch.zeros_like(dc_val[:, :, 0]))

    ycbcr = torch.fft.irfft2(spec, s=(224, 224), norm="ortho")
    ycbcr_shifted = ycbcr.clone()
    ycbcr_shifted[:, 0:1] = ycbcr_shifted[:, 0:1] + 0.5

    rgb_raw = torch.einsum("cd,bdhw->bchw", ycbcr_to_rgb, ycbcr_shifted)
    rgb_clamped = torch.clamp(rgb_raw, 0.0, 1.0)
    return rgb_clamped, rgb_raw, ycbcr


def _select_manifold_targets(
    pts_norm: np.ndarray,
    fps_raw_u: np.ndarray,
    geom_class: str,
    n_1d: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], bool]:
    """Select representative target coordinates across any manifold geometry."""
    c = pts_norm - pts_norm.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    is_sheet = geom_class == "2D Sheet / Disk"
    tile_labels: List[str] = []

    if is_sheet:
        pc1, pc2 = pca[:, 0], pca[:, 1]
        xs = np.linspace(np.percentile(pc1, 10), np.percentile(pc1, 90), 3)
        ys = np.linspace(np.percentile(pc2, 90), np.percentile(pc2, 10), 3)
        used = set()
        chosen_local = []
        for r_i, y_t in enumerate(ys):
            for c_i, x_t in enumerate(xs):
                d2 = (pc1 - x_t) ** 2 + (pc2 - y_t) ** 2
                for cand in np.argsort(d2):
                    if int(cand) not in used:
                        used.add(int(cand))
                        chosen_local.append(int(cand))
                        tile_labels.append(f"({c_i+1},{r_i+1})")
                        break
        chosen_local_arr = np.array(chosen_local, dtype=int)
        coord = pc1
    elif geom_class in ("Discrete Clusters", "Branching / Starburst"):
        # Spread targets across farthest-point modes / branch tips
        order, coord = _order_points_along_manifold(pts_norm, "Curved Arc")
        pick_pos = np.linspace(0, len(order) - 1, n_1d, endpoint=True, dtype=int)
        chosen_local_arr = order[pick_pos]
        tile_labels = [f"#{k+1} (t={coord[loc]:.2f})" for k, loc in enumerate(chosen_local_arr)]
    else:
        order, coord = _order_points_along_manifold(pts_norm, geom_class)
        pick_pos = np.linspace(0, len(order) - 1, n_1d, endpoint=(geom_class != "Closed Ring (S1)"), dtype=int)
        chosen_local_arr = order[pick_pos]
        tile_labels = [f"#{k+1} (t={coord[loc]:.2f})" for k, loc in enumerate(chosen_local_arr)]

    return pca, coord, chosen_local_arr, tile_labels, is_sheet


def interpret_manifold(
    model_key: str,
    layer: int,
    block_id: int,
    geom_class: str,
    subtitle: str,
    image_paths: List[Path],
    nat_amp_ycbcr: torch.Tensor,
    cache_dir: Path,
    out_dir: Path,
    n_steps: int = 140,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run general YCbCr-MACO + Layer-L Mahalanobis interpretation on any cached manifold."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Interpreter] {model_key.upper()} L{layer} Blk {block_id} ({geom_class} — {subtitle})...", flush=True)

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

    # Load cached activations & fit empirical Layer-L Mahalanobis OOD ellipsoid
    norm_arr = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy")
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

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

    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(raw_pts, axis=1)
    keep_mask = norms >= np.percentile(norms, 5.0)
    cut_pts = raw_pts[keep_mask]
    cut_flat_idx = active_flat_idx[keep_mask]

    pts_norm, sub_i = preprocess_cloud(cut_pts, n_fps=200, rng=rng)
    fps_raw_u = cut_pts[sub_i]

    pca, coord, chosen_local, tile_labels, is_sheet = _select_manifold_targets(
        pts_norm, fps_raw_u, geom_class, n_1d=6
    )
    target_us = fps_raw_u[chosen_local]
    n_targets = len(target_us)

    # ------------------------------------------------------------------
    # Closest Real Natural Dataset Photos (100% In-Distribution)
    # ------------------------------------------------------------------
    real_crops, real_boxes = [], []
    used_imgs = set()
    crop_sz = 160 if layer >= 7 else 144
    for k_i in range(n_targets):
        dists = np.linalg.norm(cut_pts - target_us[k_i][None, :], axis=1)
        order_nn = np.argsort(dists)
        best_j = int(order_nn[0])
        for cand in order_nn[:60]:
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
        crop, box = _crop_around_patch(im_np, p_grid, grid_size, crop_size=crop_sz)
        real_crops.append(crop)
        real_boxes.append(box)

    # ------------------------------------------------------------------
    # YCbCr-MACO + Empirical Layer-L Mahalanobis Prior Synthesis
    # ------------------------------------------------------------------
    processor, vit = _load_vision_model(model_key, device=device)
    for p in vit.parameters():
        p.requires_grad_(False)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    tok_idx = n_prefix + target_patch_grid_idx

    img_mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    d_g = torch.as_tensor(d_g_np, dtype=torch.float32, device=device)
    ycbcr_to_rgb = torch.as_tensor(_YCBCR_TO_RGB, dtype=torch.float32, device=device)

    # Smooth Gaussian mask selecting only very low spatial frequencies for mild contrast adaptation
    fy = torch.fft.fftfreq(224, device=device)[:, None]
    fx = torch.fft.rfftfreq(224, device=device)[None, :]
    freqs = torch.sqrt(fx * fx + fy * fy)
    lowfreq_mask = torch.exp(-((freqs / 0.06) ** 2)).view(1, 1, 224, 113)
    # Also gently attenuate ultra-high-frequency Cb/Cr energy (mirrors natural chroma smoothness)
    chroma_lpf = torch.ones(1, 3, 224, 113, device=device)
    chroma_lpf[:, 1:, :, :] = torch.exp(-((freqs / 0.22) ** 2)).view(1, 1, 224, 113)
    nat_amp_clean = nat_amp_ycbcr * chroma_lpf

    synth_crops, synth_errs, synth_oods = [], [], []
    for k_i in range(n_targets):
        torch.manual_seed(seed + 700 + k_i * 31)
        target_u = torch.as_tensor(target_us[k_i], dtype=torch.float32, device=device)

        phase = torch.nn.Parameter(torch.empty(1, 3, 224, 113, device=device).uniform_(-np.pi, np.pi))
        dc_offset = torch.nn.Parameter(torch.zeros(1, 3, 1, device=device))
        lowfreq_gain = torch.nn.Parameter(torch.zeros(1, 3, 224, 113, device=device))
        opt = torch.optim.Adam([
            {"params": [phase, dc_offset], "lr": 0.13},
            {"params": [lowfreq_gain], "lr": 0.05},
        ])

        for step_i in range(n_steps):
            opt.zero_grad()
            rgb, rgb_raw, ycbcr = _ycbcr_maco_to_rgb(
                phase, dc_offset, lowfreq_gain, lowfreq_mask, nat_amp_clean, ycbcr_to_rgb
            )
            rgb_in = _jitter_and_scale(rgb) if step_i < n_steps - 15 else rgb

            h = _embed_pixels(vit, (rgb_in - img_mean) / img_std)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)

            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_pred = d_g @ x_norm

            loss_u = F.mse_loss(u_pred, target_u)
            ood_cur = mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm)
            loss_ood = F.relu(ood_cur - 1.20)

            # Luminance TV (gentle) + stronger Chrominance TV (keeps colors cohesive, zero rainbow!)
            y_ch = ycbcr[:, 0:1]
            c_ch = ycbcr[:, 1:3]
            tv_y = (y_ch[:, :, :, 1:] - y_ch[:, :, :, :-1]).abs().mean() + (y_ch[:, :, 1:, :] - y_ch[:, :, :-1, :]).abs().mean()
            tv_c = (c_ch[:, :, :, 1:] - c_ch[:, :, :, :-1]).abs().mean() + (c_ch[:, :, 1:, :] - c_ch[:, :, :-1, :]).abs().mean()
            sat_pen = F.relu((rgb_raw - 0.5).abs() - 0.48).pow(2).mean()
            gain_pen = (lowfreq_gain * lowfreq_mask).pow(2).mean()

            loss = loss_u + 0.60 * loss_ood + 0.10 * tv_y + 0.35 * tv_c + 4.0 * sat_pen + 0.05 * gain_pen
            loss.backward()
            opt.step()

        with torch.no_grad():
            rgb_f, _, _ = _ycbcr_maco_to_rgb(
                phase, dc_offset, lowfreq_gain, lowfreq_mask, nat_amp_clean, ycbcr_to_rgb
            )
            h = _embed_pixels(vit, (rgb_f - img_mean) / img_std)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_f = d_g @ x_norm
            err = float(torch.linalg.norm(u_f - target_u).item() / max(float(torch.linalg.norm(target_u).item()), 1e-6))
            ood_val = float(mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm).item())
            synth_errs.append(round(err, 3))
            synth_oods.append(round(ood_val, 2))

            im_np = rgb_f[0].permute(1, 2, 0).cpu().numpy()
            crop, _ = _crop_around_patch(im_np, target_patch_grid_idx, grid_size, crop_size=crop_sz)
            synth_crops.append(crop)

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # ------------------------------------------------------------------
    # Geometry-Aware Publication Plot
    # ------------------------------------------------------------------
    if is_sheet:
        # 3D scatter on left + 3x3 Real NN grid + 3x3 YCbCr-MACO Natural Synthesis grid
        fig = plt.figure(figsize=(18.5, 7.2))
        gs = fig.add_gridspec(3, 7, width_ratios=[1.8, 1, 1, 1, 1, 1, 1], wspace=0.14, hspace=0.26)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax3d.scatter(pca[:, 0], pca[:, 1], pca[:, 2], c=pca[:, 0], cmap="viridis", s=16, alpha=0.55)
        ax3d.scatter(pca[chosen_local, 0], pca[chosen_local, 1], pca[chosen_local, 2], c="black", s=65, depthshade=False)
        for k_i, loc_i in enumerate(chosen_local):
            ax3d.text(pca[loc_i, 0], pca[loc_i, 1], pca[loc_i, 2], f" {tile_labels[k_i]}", fontsize=7.5, fontweight="bold")
        ax3d.view_init(elev=55, azim=-70)
        ax3d.set_xlabel("PC1 (cols ->)", fontsize=8)
        ax3d.set_ylabel("PC2 (rows ^)", fontsize=8)
        ax3d.set_zlabel("PC3", fontsize=8)
        ax3d.set_title(
            f"{model_key.upper()} L{layer} Blk {block_id}\n[{geom_class}]\n"
            f"Mean OOD={np.mean(synth_oods):.2f} (Real=1.0)\nMean err={np.mean(synth_errs):.3f}",
            fontsize=9.0,
        )

        for k_i in range(9):
            r_i, c_i = k_i // 3, k_i % 3
            ax_r = fig.add_subplot(gs[r_i, 1 + c_i])
            ax_r.imshow(real_crops[k_i])
            bx, by, bw, bh = real_boxes[k_i]
            ax_r.add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="#ffeb3b", linewidth=1.4, linestyle="--"))
            ax_r.set_title(f"Real {tile_labels[k_i]}", fontsize=8.0)
            ax_r.axis("off")

            ax_s = fig.add_subplot(gs[r_i, 4 + c_i])
            ax_s.imshow(synth_crops[k_i])
            ax_s.set_title(f"Opt {tile_labels[k_i]} (e={synth_errs[k_i]:.2f}, o={synth_oods[k_i]:.2f})", fontsize=7.5)
            ax_s.axis("off")

        fig.text(0.41, 0.935, "Closest Real Photos (3x3 across PC1, PC2)", ha="center", fontsize=10, fontweight="bold")
        fig.text(0.76, 0.935, "YCbCr-MACO + Natural Prior Optimized Inputs (3x3)", ha="center", fontsize=10, fontweight="bold")
    else:
        fig = plt.figure(figsize=(17.5, 6.2))
        gs = fig.add_gridspec(2, 7, width_ratios=[1.7, 1, 1, 1, 1, 1, 1], wspace=0.12, hspace=0.25)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        cmap = "hsv" if geom_class == "Closed Ring (S1)" else "viridis"
        ax3d.scatter(pca[:, 0], pca[:, 1], pca[:, 2], c=coord, cmap=cmap, s=16, alpha=0.55)
        ax3d.scatter(pca[chosen_local, 0], pca[chosen_local, 1], pca[chosen_local, 2], c="black", s=65, depthshade=False)
        for k_i, loc_i in enumerate(chosen_local):
            ax3d.text(pca[loc_i, 0], pca[loc_i, 1], pca[loc_i, 2], f" {k_i+1}", fontsize=8.5, fontweight="bold")
        ax3d.view_init(elev=35, azim=-55)
        ax3d.set_xlabel("PC1", fontsize=8)
        ax3d.set_ylabel("PC2", fontsize=8)
        ax3d.set_zlabel("PC3", fontsize=8)
        ax3d.set_title(
            f"{model_key.upper()} L{layer} Blk {block_id}\n[{geom_class}]\n"
            f"Mean OOD={np.mean(synth_oods):.2f} (Real=1.0)\nMean err={np.mean(synth_errs):.3f}",
            fontsize=9.0,
        )

        for k_i in range(n_targets):
            ax1 = fig.add_subplot(gs[0, 1 + k_i])
            ax1.imshow(real_crops[k_i])
            bx, by, bw, bh = real_boxes[k_i]
            ax1.add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="#ffeb3b", linewidth=1.4, linestyle="--"))
            ax1.set_title(f"{tile_labels[k_i]}\nReal NN (OOD~1.0)", fontsize=8.0)
            if k_i == 0:
                ax1.set_ylabel("Row 1: Closest Real Photos\n(100% In-Distribution)", fontsize=8.5, fontweight="bold")
            ax1.set_xticks([])
            ax1.set_yticks([])

            ax2 = fig.add_subplot(gs[1, 1 + k_i])
            ax2.imshow(synth_crops[k_i])
            ax2.set_title(f"err={synth_errs[k_i]:.2f} | OOD={synth_oods[k_i]:.2f}", fontsize=8.0)
            if k_i == 0:
                ax2.set_ylabel("Row 2: YCbCr-MACO + NatPrior\n(In-Dist Optimized Input)", fontsize=8.5, fontweight="bold")
            ax2.set_xticks([])
            ax2.set_yticks([])

    fig.suptitle(
        f"General In-Distribution Manifold Interpreter (YCbCr-MACO + Mahalanobis Prior): "
        f"{model_key.upper()} L{layer} Blk {block_id} — {subtitle}",
        fontsize=11.0,
    )
    out_path = out_dir / f"{model_key}_L{layer}_blk{block_id}_ycbcr_maco.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    dt = time.time() - t0
    res = {
        "model": model_key,
        "layer": layer,
        "block_id": block_id,
        "geom_class": geom_class,
        "subtitle": subtitle,
        "file": out_path.name,
        "mean_err": round(float(np.mean(synth_errs)), 3),
        "mean_ood": round(float(np.mean(synth_oods)), 2),
        "errs": synth_errs,
        "oods": synth_oods,
        "elapsed_s": round(dt, 1),
    }
    print(
        f"  Saved {out_path.name} in {dt:.1f}s | mean err={res['mean_err']:.3f} | mean OOD={res['mean_ood']:.2f} (Real=1.0)",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="General In-Distribution Manifold Interpreter (YCbCr-MACO)")
    parser.add_argument("--all-showcase", action="store_true", help="Run the 5-manifold cross-architecture showcase")
    parser.add_argument("--model", type=str, default="clip", choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--layer", type=int, default=11)
    parser.add_argument("--block", type=int, default=235)
    parser.add_argument("--geom", type=str, default="Helix / 3D Curve")
    parser.add_argument("--subtitle", type=str, default="Custom Target Manifold")
    parser.add_argument("--steps", type=int, default=140)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "manifold_interpreter_gallery"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("[Interpreter] Loading Imagenette-320 subset (n=3000) & empirical YCbCr Fourier spectrum...", flush=True)
    data = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    nat_amp_ycbcr = compute_natural_ycbcr_spectrum(data["image_paths"], n_samples=256, device=device)

    if args.all_showcase:
        targets = [
            ("dinov2", 3, 41, "Closed Ring (S1)", "DINOv2 L3 Color Wheel (Hue Sanity Check)"),
            ("vit_sup", 7, 57, "Curved Arc", "ViT-Sup L7 Gothic Arches <-> White Studio"),
            ("clip", 7, 151, "Closed Ring (S1)", "CLIP L7 Causal Contrast Ring (3.1x Curve/Chord)"),
            ("clip", 11, 235, "Helix / 3D Curve", "CLIP L11 People/Dogs <-> Churches 3D Curve"),
            ("dinov2", 11, 6, "2D Sheet / Disk", "DINOv2 L11 2D Texture/Object Simplex"),
        ]
    else:
        targets = [(args.model, args.layer, args.block, args.geom, args.subtitle)]

    results = []
    for m_key, L, blk_id, cls, subtitle in targets:
        res = interpret_manifold(
            model_key=m_key,
            layer=L,
            block_id=blk_id,
            geom_class=cls,
            subtitle=subtitle,
            image_paths=data["image_paths"],
            nat_amp_ycbcr=nat_amp_ycbcr,
            cache_dir=cache_dir,
            out_dir=out_dir,
            n_steps=args.steps,
        )
        results.append(res)

    json_path = out_dir / "interpreter_metrics.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== INTERPRETER COMPLETE ({len(results)} manifolds) in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved gallery: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
