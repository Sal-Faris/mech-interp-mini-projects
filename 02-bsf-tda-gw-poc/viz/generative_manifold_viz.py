"""Generative-Prior Manifold Visualizer (Pretrained SD-VAE Latent Space + Mahalanobis Prior).

Replaces pixel/Fourier optimization with optimization inside the learned natural-image
latent manifold of a pretrained Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`,
`1 x 4 x 28 x 28` latent -> crisp `224 x 224` natural RGB), paired with:
    1. **Latent Natural-Distribution Prior:** Regularizes each `(4, 28, 28)` latent
       tensor toward the empirical mean/variance of real encoded photos so the VAE
       decoder stays strictly on the natural-photograph manifold (eliminating Fourier
       haze and monochrome color casts!).
    2. **Layer-L Empirical Mahalanobis Prior:** Keeps all 768 activation dims inside
       the real-dataset ellipsoid (`OOD ~ 1.0`) while hitting the target manifold
       coordinate `u*` (works for ANY adaptive block rank `r in {2..6}`!).
    3. **Universal 1D Walk & 2D Slice Support:** Visualizes 1D curves/rings as a
       6-point strip alongside closest real photos, and 2D/higher-dim manifolds
       (`2D Sheet`, `Curved 2D Surface`, `S^2`, `T^2`) as a side-by-side 3x3
       Real-vs-Generated slice across `(PC1, PC2)`.

Requires `diffusers` (`pip install diffusers accelerate` — pre-configured in
`colab_stage3.ipynb` for fast L4/A100 execution).

Usage:
    python src/generative_manifold_viz.py \\
        --model dinov2 --layer 11 --block 6 \\
        --ckpt outputs/unified_dinov2_v3_coco_g512_r6/checkpoints/adaptive_bsf_dinov2_l11_g512_r6.pt \\
        --dataset folder:/content/data/val2017 --n-images 5000 --geom "Flat 2D Sheet / Disk"
"""

from __future__ import annotations

import argparse
import gc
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
from src.adaptive_bsf import DynamicAdaptiveBSF, encode_dynamic_adaptive
from src.bsf_train import GrassmannianBSF, encode_blocks
from viz.manifold_viz_batch import _jitter_and_scale
from viz.manifold_viz_in_dist import (
    _crop_around_patch,
    compute_natural_mahalanobis_stats,
    mahalanobis_ood_score,
)
from src.natural_data import load_center_cropped_224, load_image_dataset
from src.tda_filter import preprocess_cloud


def _load_sd_vae(vae_id: str, device: str):
    """Load pretrained Stable Diffusion AutoencoderKL (frozen) as a natural-image prior."""
    try:
        from diffusers import AutoencoderKL
    except ImportError as exc:
        raise ImportError(
            "Generative manifold visualization requires `diffusers`. "
            "Install it via `pip install diffusers accelerate` (or run on Colab Pro via `colab_stage3.ipynb`)."
        ) from exc

    vae = AutoencoderKL.from_pretrained(vae_id).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


def _estimate_vae_latent_stats(
    vae,
    image_paths: List[Path],
    n_samples: int = 48,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Measure empirical per-channel (mean, std) of real 224x224 photos in SD-VAE latent space."""
    step = max(1, len(image_paths) // n_samples)
    chosen = image_paths[::step][:n_samples]
    latents = []
    with torch.no_grad():
        for start in range(0, len(chosen), 8):
            imgs = []
            for p in chosen[start : start + 8]:
                im = np.asarray(load_center_cropped_224(p, size=224), dtype=np.float32) / 255.0
                imgs.append(im * 2.0 - 1.0)  # [-1, 1] for SD-VAE
            batch = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device)
            z = vae.encode(batch).latent_dist.mean  # (B, 4, 28, 28)
            latents.append(z)
    z_all = torch.cat(latents, dim=0)  # (N, 4, 28, 28)
    z_mean = z_all.mean(dim=(0, 2, 3), keepdim=True).detach()
    z_std = z_all.std(dim=(0, 2, 3), keepdim=True).clamp_min(0.25).detach()
    return z_mean, z_std


def _decode_vae_to_rgb01(vae, z: torch.Tensor) -> torch.Tensor:
    """Decode SD-VAE latent (1, 4, 28, 28) -> [0, 1] RGB tensor (1, 3, 224, 224)."""
    img_m11 = vae.decode(z).sample
    return ((img_m11 + 1.0) * 0.5).clamp(0.0, 1.0)


def _load_block_decoder_and_cloud(
    ckpt_path: Path,
    flat_acts: np.ndarray,
    block_id: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Load either an Adaptive (1D..6D) or Fixed (3D) BSF checkpoint cleanly."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    d_in = int(ckpt["d_in"])
    n_groups = int(ckpt["n_groups"])
    l0 = int(ckpt["l0"])

    if "max_rank" in ckpt:
        max_rank = int(ckpt["max_rank"])
        bsf = DynamicAdaptiveBSF(d_in, n_groups, max_rank=max_rank, l0=l0).to(device)
        bsf.load_state_dict(ckpt["model"])
        r_g = int(bsf.active_ranks()[block_id])
        d_g_np = bsf.decoder[block_id, :r_g].detach().cpu().numpy()
        z_all, mask_all = encode_dynamic_adaptive(bsf, flat_acts, batch_size=4096)
        act_idx = np.flatnonzero(mask_all[:, block_id])
        raw_pts = z_all[act_idx, block_id, :r_g]
    else:
        b = int(ckpt.get("group_size", 3))
        bsf = GrassmannianBSF(d_in, n_groups, b, l0).to(device)
        bsf.load_state_dict(ckpt["model"])
        r_g = b
        d_g_np = bsf.decoder[block_id].detach().cpu().numpy()
        enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
        act_idx = np.flatnonzero(enc["active_mask"][:, block_id])
        raw_pts = enc["z"][act_idx, block_id, :]

    del bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return d_g_np, raw_pts, act_idx, r_g


def visualize_manifold_sdvae(
    model_key: str,
    layer: int,
    block_id: int,
    geom_class: str,
    ckpt_path: Path,
    norm_path: Path,
    stats_path: Path,
    image_paths: List[Path],
    out_path: Path,
    vae_id: str = "stabilityai/sd-vae-ft-mse",
    n_steps: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    """Optimize natural-looking images in SD-VAE latent space along any 2D..6D manifold."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[SD-VAE Viz] {model_key.upper()} L{layer} Blk {block_id} ({geom_class})...", flush=True)

    stats = np.load(stats_path)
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

    norm_arr = np.load(norm_path)
    flat_acts = norm_arr.reshape(-1, norm_arr.shape[-1])
    del norm_arr

    mu_real, eigvecs, inv_var_norm, _ = compute_natural_mahalanobis_stats(
        flat_acts, n_sample=12000, reg_frac=0.02, seed=seed, device=device
    )
    d_g_np, raw_pts, active_flat_idx, r_g = _load_block_decoder_and_cloud(ckpt_path, flat_acts, block_id, device)
    del flat_acts

    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(raw_pts, axis=1)
    keep = norms >= np.percentile(norms, 5.0)
    cut_pts = raw_pts[keep]
    cut_flat_idx = active_flat_idx[keep]

    pts_norm, sub_i = preprocess_cloud(cut_pts, n_fps=200, rng=rng)
    fps_raw_u = cut_pts[sub_i]

    c = pts_norm - pts_norm.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    is_2d_slice = any(tok in geom_class for tok in ("2D", "Torus", "Sphere", "3D+"))
    tile_labels: List[str] = []
    if is_2d_slice:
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
    else:
        order_cls = "Closed Ring (S1)" if "Ring" in geom_class else "Curved Arc"
        order, coord = _order_points_along_manifold(pts_norm, order_cls)
        pick_pos = np.linspace(0, len(order) - 1, 6, endpoint=(order_cls != "Closed Ring (S1)"), dtype=int)
        chosen_local_arr = order[pick_pos]
        tile_labels = [f"#{k+1} (t={coord[loc]:.2f})" for k, loc in enumerate(chosen_local_arr)]

    target_us = fps_raw_u[chosen_local_arr]
    n_targets = len(target_us)

    # Real nearest-neighbor photos for side-by-side verification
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
        img_i, pos_i = f_idx // n_sel, f_idx % n_sel
        im_np = np.asarray(load_center_cropped_224(image_paths[img_i], size=224), dtype=np.float32) / 255.0
        crop, box = _crop_around_patch(im_np, int(sel_indices[pos_i]), grid_size, crop_size=crop_sz)
        real_crops.append(crop)
        real_boxes.append(box)

    # Load SD-VAE + frozen ViT
    vae = _load_sd_vae(vae_id, device=device)
    z_mean, z_std = _estimate_vae_latent_stats(vae, image_paths, n_samples=48, device=device)

    processor, vit = _load_vision_model(model_key, device=device)
    for p in vit.parameters():
        p.requires_grad_(False)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    tok_idx = n_prefix + target_patch_grid_idx

    img_mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    d_g = torch.as_tensor(d_g_np, dtype=torch.float32, device=device)  # (r_g, 768)

    synth_crops, synth_errs, synth_oods = [], [], []
    for k_i in range(n_targets):
        torch.manual_seed(seed + 1000 + k_i * 37)
        target_u = torch.as_tensor(target_us[k_i], dtype=torch.float32, device=device)
        # Initialize strictly on the empirical natural-image VAE latent distribution!
        z_param = torch.nn.Parameter(z_mean + 0.5 * z_std * torch.randn(1, 4, 28, 28, device=device))
        opt = torch.optim.Adam([z_param], lr=0.08)

        for step_i in range(n_steps):
            opt.zero_grad()
            rgb = _decode_vae_to_rgb01(vae, z_param)
            rgb_in = _jitter_and_scale(rgb) if step_i < n_steps - 15 else rgb

            h = _embed_pixels(vit, (rgb_in - img_mean) / img_std)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)

            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_pred = d_g @ x_norm

            loss_u = F.mse_loss(u_pred, target_u)
            ood_cur = mahalanobis_ood_score(x_norm, mu_real, eigvecs, inv_var_norm)
            loss_ood = F.relu(ood_cur - 1.25)

            # Gaussian natural-image VAE latent prior + gentle latent smoothness
            z_normed = (z_param - z_mean) / z_std
            loss_z_prior = F.relu(z_normed.pow(2).mean() - 1.05) + 0.04 * z_normed.pow(2).mean()
            z_tv = (z_param[:, :, :, 1:] - z_param[:, :, :, :-1]).abs().mean() + (z_param[:, :, 1:, :] - z_param[:, :, :-1, :]).abs().mean()

            loss = loss_u + 0.50 * loss_ood + 0.65 * loss_z_prior + 0.05 * z_tv
            loss.backward()
            opt.step()

        with torch.no_grad():
            rgb_f = _decode_vae_to_rgb01(vae, z_param)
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

    del vit, vae
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Plot figure (3x3 grid for 2D/Higher-Dim slices; 2x6 strip for 1D walks)
    if is_2d_slice:
        fig = plt.figure(figsize=(18.5, 7.2))
        gs = fig.add_gridspec(3, 7, width_ratios=[1.8, 1, 1, 1, 1, 1, 1], wspace=0.14, hspace=0.26)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        z3 = pca[:, 2] if pca.shape[1] >= 3 else np.zeros(len(pca))
        ax3d.scatter(pca[:, 0], pca[:, 1], z3, c=pca[:, 0], cmap="viridis", s=16, alpha=0.55)
        ax3d.scatter(pca[chosen_local_arr, 0], pca[chosen_local_arr, 1], z3[chosen_local_arr], c="black", s=65, depthshade=False)
        for k_i, loc_i in enumerate(chosen_local_arr):
            ax3d.text(pca[loc_i, 0], pca[loc_i, 1], z3[loc_i], f" {tile_labels[k_i]}", fontsize=7.5, fontweight="bold")
        ax3d.set_title(f"{model_key.upper()} L{layer} Blk {block_id} ({r_g}D)\n[{geom_class}]\nMean OOD={np.mean(synth_oods):.2f}, Err={np.mean(synth_errs):.3f}", fontsize=8.8)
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
            ax_s.set_title(f"SD-VAE {tile_labels[k_i]} (e={synth_errs[k_i]:.2f}, o={synth_oods[k_i]:.2f})", fontsize=7.3)
            ax_s.axis("off")
    else:
        fig = plt.figure(figsize=(17.5, 6.2))
        gs = fig.add_gridspec(2, 7, width_ratios=[1.7, 1, 1, 1, 1, 1, 1], wspace=0.12, hspace=0.25)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        z3 = pca[:, 2] if pca.shape[1] >= 3 else np.zeros(len(pca))
        cmap = "hsv" if "Ring" in geom_class else "viridis"
        ax3d.scatter(pca[:, 0], pca[:, 1], z3, c=coord, cmap=cmap, s=16, alpha=0.55)
        ax3d.scatter(pca[chosen_local_arr, 0], pca[chosen_local_arr, 1], z3[chosen_local_arr], c="black", s=65, depthshade=False)
        for k_i, loc_i in enumerate(chosen_local_arr):
            ax3d.text(pca[loc_i, 0], pca[loc_i, 1], z3[loc_i], f" {k_i+1}", fontsize=8.5, fontweight="bold")
        ax3d.set_title(f"{model_key.upper()} L{layer} Blk {block_id} ({r_g}D)\n[{geom_class}]\nMean OOD={np.mean(synth_oods):.2f}, Err={np.mean(synth_errs):.3f}", fontsize=8.8)
        for k_i in range(n_targets):
            ax1 = fig.add_subplot(gs[0, 1 + k_i])
            ax1.imshow(real_crops[k_i])
            bx, by, bw, bh = real_boxes[k_i]
            ax1.add_patch(mpatches.Rectangle((bx, by), bw, bh, fill=False, edgecolor="#ffeb3b", linewidth=1.4, linestyle="--"))
            ax1.set_title(f"{tile_labels[k_i]}\nReal NN", fontsize=8.0)
            ax1.axis("off")

            ax2 = fig.add_subplot(gs[1, 1 + k_i])
            ax2.imshow(synth_crops[k_i])
            ax2.set_title(f"SD-VAE (err={synth_errs[k_i]:.2f}, OOD={synth_oods[k_i]:.2f})", fontsize=7.8)
            ax2.axis("off")

    fig.suptitle(f"SD-VAE Generative-Prior Manifold Visualization: {model_key.upper()} L{layer} Blk {block_id} ({r_g}D — {geom_class})", fontsize=11.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    dt = time.time() - t0
    print(f"  Saved {out_path.name} in {dt:.1f}s | mean err={np.mean(synth_errs):.3f} | mean OOD={np.mean(synth_oods):.2f}", flush=True)
    return {"file": out_path.name, "mean_err": round(float(np.mean(synth_errs)), 3), "mean_ood": round(float(np.mean(synth_oods)), 2)}


def main() -> None:
    p = argparse.ArgumentParser(description="SD-VAE Learned Natural-Image Prior Manifold Visualizer")
    p.add_argument("--model", type=str, required=True, choices=list(MODEL_SPECS.keys()))
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--geom", type=str, default="Curved Arc")
    p.add_argument("--ckpt", type=str, required=True, help="Path to adaptive or fixed BSF .pt checkpoint")
    p.add_argument("--norm-path", type=str, required=True, help="Path to cached Layer-L *_norm.npy")
    p.add_argument("--stats-path", type=str, required=True, help="Path to cached Layer-L *_stats.npz")
    p.add_argument("--dataset", type=str, default="imagenette")
    p.add_argument("--n-images", type=int, default=3000)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    data = load_image_dataset(args.dataset, cache_dir=root / "outputs" / "cache", n_images=args.n_images, seed=args.seed)
    visualize_manifold_sdvae(
        model_key=args.model,
        layer=args.layer,
        block_id=args.block,
        geom_class=args.geom,
        ckpt_path=Path(args.ckpt),
        norm_path=Path(args.norm_path),
        stats_path=Path(args.stats_path),
        image_paths=data["image_paths"],
        out_path=Path(args.out),
        n_steps=args.steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
