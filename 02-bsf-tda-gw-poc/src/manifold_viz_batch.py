"""Upgraded Batch Manifold Feature Visualization (Lucent-Style Color Decorrelation + Multi-Scale Jitter).

Visualizes 6 standout blindly-discovered vision manifolds across DINOv2, CLIP,
and Supervised ViT-B/16:

    1. CLIP L3 Blk 24         — Closed Ring (S1)    (is CLIP's L3 ring also a Color Wheel?)
    2. CLIP L7 Blk 151        — Closed Ring (S1)    (3.1x causal curve-over-chord champion!)
    3. DINOv2 L11 Blk 6       — 2D Sheet / Disk     (3x3 2D semantic simplex dream grid!)
    4. Supervised ViT L7 Blk 57 — Curved Arc        (causally verified Gothic arches -> sky)
    5. DINOv2 L7 Blk 197      — Curved Arc          (top DINOv2 L7 curved arc)
    6. CLIP L11 Blk 235       — Helix / 3D Curve    (late-layer 3D curve)

Upgrades over raw RGB Fourier optimization:
    - **Olah/Lucent ImageNet Color-Correlation Preconditioning:** Optimizes in
      decorrelated color space and maps to natural RGB correlations, eliminating
      harsh neon magenta/cyan saturation.
    - **Multi-Scale + Shift Robustness:** Random +-6 px shift + gentle random
      scale (0.94x - 1.06x) per step so Layer 7 & Layer 11 features look crisp
      and spatially coherent instead of overfitting to one patch boundary.
    - **True 3x3 2D Grid Mode** for `2D Sheet / Disk` manifolds so both axes
      (PC1 & PC2) can be read directly.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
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
from src.tda_filter import preprocess_cloud


# Empirical ImageNet RGB correlation Cholesky matrix (Olah et al., Distill 2017)
_COLOR_CORR_SVD_SQRT = np.array(
    [
        [0.26, 0.09, 0.02],
        [0.27, 0.00, -0.05],
        [0.27, -0.09, 0.03],
    ],
    dtype=np.float32,
)
_COLOR_CORR_NORM = _COLOR_CORR_SVD_SQRT / np.max(np.linalg.norm(_COLOR_CORR_SVD_SQRT, axis=0))


def _fourier_decorrelated_to_rgb(
    spectrum: torch.Tensor,
    scale: torch.Tensor,
    color_mat: torch.Tensor,
) -> torch.Tensor:
    """Convert decorrelated 2D Fourier parameters -> natural-color [0, 1] RGB (1, 3, 224, 224)."""
    spec_c = torch.view_as_complex(spectrum) * scale
    raw_chw = torch.fft.irfft2(spec_c, s=(224, 224), norm="ortho")  # (1, 3, 224, 224)
    # Apply natural ImageNet RGB color correlation matrix across channel dim
    corr_chw = torch.einsum("cd,bdhw->bchw", color_mat, raw_chw)
    return torch.sigmoid(corr_chw * 2.2)


def _jitter_and_scale(rgb: torch.Tensor) -> torch.Tensor:
    """Apply random spatial shift (+-6 px) + gentle zoom (0.94x - 1.06x) for natural features."""
    dx = int(torch.randint(-6, 7, (1,)).item())
    dy = int(torch.randint(-6, 7, (1,)).item())
    out = torch.roll(rgb, shifts=(dy, dx), dims=(2, 3))

    # Gentle random resize + center crop/pad back to 224x224
    s = float(0.94 + 0.12 * torch.rand(1).item())
    new_sz = max(208, min(240, int(round(224 * s))))
    if new_sz != 224:
        resized = F.interpolate(out, size=(new_sz, new_sz), mode="bilinear", align_corners=False)
        if new_sz > 224:
            off = (new_sz - 224) // 2
            out = resized[:, :, off : off + 224, off : off + 224]
        else:
            pad = 224 - new_sz
            p0 = pad // 2
            out = F.pad(resized, (p0, pad - p0, p0, pad - p0), mode="reflect")
    return out


def visualize_manifold_upgraded(
    model_key: str,
    layer: int,
    block_id: int,
    geom_class: str,
    subtitle: str,
    cache_dir: Path,
    out_path: Path,
    n_steps: int = 150,
    seed: int = 42,
) -> Dict[str, Any]:
    """Optimize natural-color images walking across a discovered Ring, Arc, Helix, or 2D Sheet."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_sheet = geom_class == "2D Sheet / Disk"
    n_targets = 9 if is_sheet else 8
    print(
        f"\n[VizBatch] {model_key.upper()} L{layer} Blk {block_id} ({geom_class} — {subtitle}) [{n_targets} targets]...",
        flush=True,
    )

    stats = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz")
    mu_pos = stats["mu_pos"]
    global_rms = float(stats["global_rms"])
    sel_indices = stats["patch_indices"]

    grid_size = int(MODEL_SPECS[model_key]["grid_size"])
    center_r, center_c = grid_size // 2, grid_size // 2
    sel_pos_i = int(np.argmin([
        (int(p // grid_size) - center_r) ** 2 + (int(p % grid_size) - center_c) ** 2
        for p in sel_indices
    ]))
    target_patch_grid_idx = int(sel_indices[sel_pos_i])
    mu_center = torch.as_tensor(mu_pos[sel_pos_i], dtype=torch.float32, device=device)

    # Load BSF decoder & real active cloud
    norm_arr = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy")
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    ckpt = torch.load(
        cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt",
        map_location=device,
        weights_only=False,
    )
    bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf.load_state_dict(ckpt["model"])
    d_g_np = bsf.decoder[block_id].detach().cpu().numpy()

    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    idx = np.flatnonzero(enc["active_mask"][:, block_id])
    raw_pts = enc["z"][idx, block_id, :]
    del enc, flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(raw_pts, axis=1)
    cut_pts = raw_pts[norms >= np.percentile(norms, 5.0)]
    pts_norm, sub_i = preprocess_cloud(cut_pts, n_fps=200, rng=rng)
    fps_raw_u = cut_pts[sub_i]

    c = pts_norm - pts_norm.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    tile_labels: List[str] = []
    if is_sheet:
        # 3 (PC2) x 3 (PC1) true 2D grid across the sheet!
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
        chosen_local = np.array(chosen_local, dtype=int)
        coord = pc1
    else:
        order, coord = _order_points_along_manifold(pts_norm, geom_class)
        pick_pos = np.linspace(0, len(order) - 1, n_targets, endpoint=(geom_class != "Closed Ring (S1)"), dtype=int)
        chosen_local = order[pick_pos]
        tile_labels = [f"#{k+1} (t={coord[loc]:.2f})" for k, loc in enumerate(chosen_local)]

    target_us = fps_raw_u[chosen_local]

    # Load frozen ViT
    processor, vit = _load_vision_model(model_key, device=device)
    for p in vit.parameters():
        p.requires_grad_(False)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    tok_idx = n_prefix + target_patch_grid_idx

    img_mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    d_g = torch.as_tensor(d_g_np, dtype=torch.float32, device=device)
    color_mat = torch.as_tensor(_COLOR_CORR_NORM, dtype=torch.float32, device=device)

    fy = torch.fft.fftfreq(224, device=device)[:, None]
    fx = torch.fft.rfftfreq(224, device=device)[None, :]
    freqs = torch.sqrt(fx * fx + fy * fy)
    scale = 1.0 / torch.clamp(freqs, min=1.0 / 224.0) ** 1.25
    scale = (scale / scale.mean()).view(1, 1, 224, 113)

    synth_imgs = []
    final_errs = []

    for k_i in range(n_targets):
        torch.manual_seed(seed + k_i * 23)
        target_u = torch.as_tensor(target_us[k_i], dtype=torch.float32, device=device)
        spec_param = torch.nn.Parameter(torch.randn(1, 3, 224, 113, 2, device=device) * 0.08)
        opt = torch.optim.Adam([spec_param], lr=0.075)

        for _ in range(n_steps):
            opt.zero_grad()
            rgb = _fourier_decorrelated_to_rgb(spec_param, scale, color_mat)
            rgb_aug = _jitter_and_scale(rgb)

            pv = (rgb_aug - img_mean) / img_std
            h = _embed_pixels(vit, pv)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)

            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_pred = d_g @ x_norm

            loss_u = F.mse_loss(u_pred, target_u)
            tv = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean() + (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean()
            l2 = (spec_param ** 2).mean()
            loss = loss_u + 0.18 * tv + 0.025 * l2
            loss.backward()
            opt.step()

        with torch.no_grad():
            rgb_final = _fourier_decorrelated_to_rgb(spec_param, scale, color_mat)
            pv = (rgb_final - img_mean) / img_std
            h = _embed_pixels(vit, pv)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            u_final = d_g @ ((h[0, tok_idx] - mu_center) / global_rms)
            err = float(torch.linalg.norm(u_final - target_u).item() / max(float(torch.linalg.norm(target_u).item()), 1e-6))
            final_errs.append(round(err, 3))
            img_np = rgb_final[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            # Wider 144x144 center view for deep L7/L11 receptive fields, 128x128 for L3
            pad = 40 if layer >= 7 else 48
            synth_imgs.append(img_np[pad : 224 - pad, pad : 224 - pad])

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Plot figure (3x3 grid for 2D Sheet; 2x4 strip for Rings/Arcs/Helices)
    if is_sheet:
        fig = plt.figure(figsize=(13.5, 6.8))
        gs = fig.add_gridspec(3, 4, width_ratios=[1.85, 1, 1, 1], wspace=0.16, hspace=0.25)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax3d.scatter(pca[:, 0], pca[:, 1], pca[:, 2], c=pca[:, 0], cmap="viridis", s=16, alpha=0.55)
        ax3d.scatter(pca[chosen_local, 0], pca[chosen_local, 1], pca[chosen_local, 2], c="black", s=65, depthshade=False)
        for k_i, loc_i in enumerate(chosen_local):
            ax3d.text(pca[loc_i, 0], pca[loc_i, 1], pca[loc_i, 2], f" {tile_labels[k_i]}", fontsize=7.5, fontweight="bold")
        ax3d.view_init(elev=55, azim=-70)
        ax3d.set_xlabel("PC1 (cols ->)", fontsize=8)
        ax3d.set_ylabel("PC2 (rows ^)", fontsize=8)
        ax3d.set_zlabel("PC3", fontsize=8)
        ax3d.set_title(f"{model_key.upper()} L{layer} Blk {block_id}\n[{geom_class}]", fontsize=9.5)

        for k_i in range(9):
            ax = fig.add_subplot(gs[k_i // 3, 1 + (k_i % 3)])
            ax.imshow(synth_imgs[k_i])
            ax.set_title(f"PC1,2={tile_labels[k_i]} (err={final_errs[k_i]:.2f})", fontsize=8)
            ax.axis("off")
    else:
        fig = plt.figure(figsize=(15.5, 5.8))
        gs = fig.add_gridspec(2, 5, width_ratios=[1.8, 1, 1, 1, 1], wspace=0.16, hspace=0.25)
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
        ax3d.set_title(f"{model_key.upper()} L{layer} Blk {block_id}\n[{geom_class}]", fontsize=9.5)

        for k_i in range(8):
            ax = fig.add_subplot(gs[k_i // 4, 1 + (k_i % 4)])
            ax.imshow(synth_imgs[k_i])
            ax.set_title(f"{tile_labels[k_i]} (err={final_errs[k_i]:.2f})", fontsize=8)
            ax.axis("off")

    fig.suptitle(
        f"Manifold Feature Visualization (Color-Decorrelated + Multi-Scale): {model_key.upper()} L{layer} Blk {block_id} — {subtitle}",
        fontsize=11.0,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    dt = time.time() - t0
    print(f"  Saved {out_path.name} in {dt:.1f}s | mean rel err={np.mean(final_errs):.3f}", flush=True)
    return {"file": out_path.name, "mean_rel_err": round(float(np.mean(final_errs)), 3), "errors": final_errs}


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "manifold_viz_gallery"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("clip", 3, 24, "Closed Ring (S1)", "CLIP L3 Blind Closed Ring"),
        ("clip", 7, 151, "Closed Ring (S1)", "CLIP L7 Causal Ring (3.1x Curve/Chord)"),
        ("dinov2", 11, 6, "2D Sheet / Disk", "DINOv2 L11 2D Semantic Simplex"),
        ("vit_sup", 7, 57, "Curved Arc", "ViT-Sup L7 Causal Gothic-to-Sky Arc"),
        ("dinov2", 7, 197, "Curved Arc", "DINOv2 L7 Top Curved Arc"),
        ("clip", 11, 235, "Helix / 3D Curve", "CLIP L11 3D Curve"),
    ]

    for m_key, L, blk_id, cls, subtitle in targets:
        slug = f"{m_key}_L{L}_blk{blk_id}.png"
        visualize_manifold_upgraded(
            model_key=m_key,
            layer=L,
            block_id=blk_id,
            geom_class=cls,
            subtitle=subtitle,
            cache_dir=cache_dir,
            out_path=out_dir / slug,
        )

    print(f"\n=== ALL 6 MANIFOLD FEATURE VISUALIZATIONS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved gallery folder: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
