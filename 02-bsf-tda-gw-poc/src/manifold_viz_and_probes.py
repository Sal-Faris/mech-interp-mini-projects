"""Manifold Feature Visualization + GPT-2 Calendar-Circle & Task-Loss Ablation Probes.

Three focused, high-insight experiments directly answering open questions:

    1. **Manifold Feature Visualization (Regularized Fourier Activation Maximization):**
       Optimizes natural-looking 224x224 RGB images (parameterized in 2D Fourier
       frequency space with 1/f spectral decay + random spatial jitter + TV/L2
       regularization so they stay smooth and in-distribution!) to hit 8 evenly
       spaced target coordinates walking smoothly:
           (a) around DINOv2's blind Closed S^1 Ring (`L3 Blk 41`)
           (b) along CLIP's OCR/Text Curved Arc (`L7 Blk 98`)
       Outputs:
           - `outputs/manifold_viz_dinov2_l3_blk41_ring.png`
           - `outputs/manifold_viz_clip_l7_blk98_arc.png`

    2. **GPT-2 Calendar-Circle Probe (`Monday..Sunday` & `January..December`):**
       Directly checks whether weekdays and months form genuine 2D circular loops
       in GPT-2's raw 768D residual stream across Layers 1..11 (and checks which
       of our 256 BSF blocks absorbed them at Layer 3 & Layer 7!).
       Outputs:
           - `outputs/gpt2_calendar_circles.png`

    3. **GPT-2 Layer 7 Task-Loss Ablation (Testing the CLT Hypothesis!):**
       Zeroes out (ablates) individual Layer 7 BSF blocks on real WikiText-2 text
       and measures actual **next-token cross-entropy loss increase (`dLoss`)**,
       comparing `Unstructured / Null-Matched` vs. `Packed Linear (LRH)` vs.
       `Nonlinear Curved/Branching` blocks (both raw and normalized by variance
       explained!) to test whether the residual Gaussian-like blocks truly carry
       task-critical CLT-averaged signal or lower-importance background slack.
       Outputs:
           - `outputs/gpt2_calendar_and_ablation.json`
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
from transformers import AutoTokenizer

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _order_points_along_manifold,
    _run_block,
)
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.tda_filter import preprocess_cloud


# ---------------------------------------------------------------------------
# 1. Regularized Fourier-Space Manifold Feature Visualization
# ---------------------------------------------------------------------------

def _fourier_to_rgb(spectrum: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Convert complex Fourier parameters -> smooth [0, 1] RGB image (1, 3, 224, 224)."""
    # spectrum: (1, 3, 224, 113, 2) real/imag -> irfft2 with 1/f spectral decay
    spec_c = torch.view_as_complex(spectrum) * scale
    spatial = torch.fft.irfft2(spec_c, s=(224, 224), norm="ortho")
    return torch.sigmoid(spatial * 2.5)


def visualize_vision_manifold(
    model_key: str,
    layer: int,
    block_id: int,
    geom_class: str,
    cache_dir: Path,
    out_path: Path,
    n_targets: int = 8,
    n_steps: int = 140,
    seed: int = 42,
) -> Dict[str, Any]:
    """Optimize 8 regularized images walking along a discovered 3D manifold block."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[ManifoldViz] Optimizing {n_targets} regularized targets for {model_key.upper()} L{layer} Blk {block_id} ({geom_class})...", flush=True)

    stats = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz")
    mu_pos = stats["mu_pos"]         # (n_sel, 768)
    global_rms = float(stats["global_rms"])
    sel_indices = stats["patch_indices"]

    # Pick the center-most spatial patch in the stride-2 grid so full receptive field sees our image!
    grid_size = int(MODEL_SPECS[model_key]["grid_size"])
    center_r, center_c = grid_size // 2, grid_size // 2
    sel_pos_i = int(np.argmin([
        (int(p // grid_size) - center_r) ** 2 + (int(p % grid_size) - center_c) ** 2
        for p in sel_indices
    ]))
    target_patch_grid_idx = int(sel_indices[sel_pos_i])
    mu_center = torch.as_tensor(mu_pos[sel_pos_i], dtype=torch.float32, device=device)

    # Load BSF decoder & compute actual empirical target coordinates along the manifold
    norm_arr = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy")
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    ckpt = torch.load(cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf.load_state_dict(ckpt["model"])
    d_g_np = bsf.decoder[block_id].detach().cpu().numpy()  # (3, 768)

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
    fps_raw_u = cut_pts[sub_i]  # Unnormalized real 3D coordinates inside the block!

    order, coord = _order_points_along_manifold(pts_norm, geom_class)
    pick_pos = np.linspace(0, len(order) - 1, n_targets, endpoint=(geom_class != "Closed Ring (S1)"), dtype=int)
    chosen_local = order[pick_pos]
    target_us = fps_raw_u[chosen_local]  # (n_targets, 3)

    # Load frozen ViT + exact image normalization constants
    processor, vit = _load_vision_model(model_key, device=device)
    for p in vit.parameters():
        p.requires_grad_(False)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    tok_idx = n_prefix + target_patch_grid_idx

    img_mean = torch.tensor(processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img_std = torch.tensor(processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    d_g = torch.as_tensor(d_g_np, dtype=torch.float32, device=device)  # (3, 768)

    # Build 1/f^1.2 spectral decay mask so optimized images look smooth & natural (no adversarial static!)
    fy = torch.fft.fftfreq(224, device=device)[:, None]
    fx = torch.fft.rfftfreq(224, device=device)[None, :]
    freqs = torch.sqrt(fx * fx + fy * fy)
    scale = (1.0 / torch.clamp(freqs, min=1.0 / 224.0) ** 1.15)
    scale = (scale / scale.mean()).view(1, 1, 224, 113)

    synth_imgs = []
    final_errs = []

    for k_i in range(n_targets):
        torch.manual_seed(seed + k_i * 17)
        target_u = torch.as_tensor(target_us[k_i], dtype=torch.float32, device=device)
        spec_param = torch.nn.Parameter(torch.randn(1, 3, 224, 113, 2, device=device) * 0.08)
        opt = torch.optim.Adam([spec_param], lr=0.08)

        for step in range(n_steps):
            opt.zero_grad()
            rgb = _fourier_to_rgb(spec_param, scale)
            # Random spatial jitter (+-6 px) for shift-robust natural features
            dx = int(torch.randint(-6, 7, (1,)).item())
            dy = int(torch.randint(-6, 7, (1,)).item())
            rgb_jit = torch.roll(rgb, shifts=(dy, dx), dims=(2, 3))

            pv = (rgb_jit - img_mean) / img_std
            h = _embed_pixels(vit, pv)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)

            # Match exact normalized 3D block coordinate u = ((h_center - mu_center)/rms) @ D_g^T
            # Plus encourage center patch + its immediate neighborhood to align cleanly
            x_norm = (h[0, tok_idx] - mu_center) / global_rms
            u_pred = d_g @ x_norm

            # Target MSE + gentle Total Variation + L2 spectrum decay
            loss_u = F.mse_loss(u_pred, target_u)
            tv = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean() + (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean()
            l2 = (spec_param ** 2).mean()
            loss = loss_u + 0.15 * tv + 0.02 * l2
            loss.backward()
            opt.step()

        with torch.no_grad():
            rgb_final = _fourier_to_rgb(spec_param, scale)
            pv = (rgb_final - img_mean) / img_std
            h = _embed_pixels(vit, pv)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            u_final = d_g @ ((h[0, tok_idx] - mu_center) / global_rms)
            err = float(torch.linalg.norm(u_final - target_u).item() / max(float(torch.linalg.norm(target_u).item()), 1e-6))
            final_errs.append(round(err, 3))
            # Center crop 112x112 around target patch receptive field for crisp display
            img_np = rgb_final[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            synth_imgs.append(img_np[44:180, 44:180])

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Plot 3D cloud with numbered targets on left + 2x4 optimized image strip on right
    c = pts_norm - pts_norm.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    fig = plt.figure(figsize=(15.5, 5.8))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.8, 1, 1, 1, 1], wspace=0.16, hspace=0.25)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    cmap = "hsv" if geom_class == "Closed Ring (S1)" else "viridis"
    ax3d.scatter(pca[:, 0], pca[:, 1], pca[:, 2], c=coord, cmap=cmap, s=16, alpha=0.55)
    ax3d.scatter(pca[chosen_local, 0], pca[chosen_local, 1], pca[chosen_local, 2], c="black", s=65, depthshade=False)
    for k_i, loc_i in enumerate(chosen_local):
        ax3d.text(pca[loc_i, 0], pca[loc_i, 1], pca[loc_i, 2], f" {k_i+1}", fontsize=8.5, fontweight="bold")
    ax3d.set_xlabel("PC1", fontsize=8)
    ax3d.set_ylabel("PC2", fontsize=8)
    ax3d.set_zlabel("PC3", fontsize=8)
    ax3d.view_init(elev=35, azim=-55)
    ax3d.set_title(f"{model_key.upper()} L{layer} Blk {block_id}\n[{geom_class}]", fontsize=9.5)

    for k_i in range(n_targets):
        ax = fig.add_subplot(gs[k_i // 4, 1 + (k_i % 4)])
        ax.imshow(synth_imgs[k_i])
        ax.set_title(f"#{k_i+1} (t={coord[chosen_local[k_i]]:.2f}, err={final_errs[k_i]:.2f})", fontsize=8)
        ax.axis("off")

    fig.suptitle(
        f"Manifold Feature Visualization (Fourier-Regularized Activation Maximization): {model_key.upper()} L{layer} Blk {block_id}",
        fontsize=11.5,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved ManifoldViz: {out_path} | mean rel err={np.mean(final_errs):.3f}", flush=True)
    return {"model": model_key, "layer": layer, "block_id": block_id, "rel_target_errors": final_errs}


# ---------------------------------------------------------------------------
# 2. GPT-2 Calendar-Circle Probe (Weekdays & Months in Raw 768D + BSF Blocks)
# ---------------------------------------------------------------------------

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
TEMPLATES = [
    "The meeting was scheduled for {item} morning in the main hall.",
    "Every year in {item} the weather changes noticeably across the valley.",
    "They agreed to postpone the final release until {item} next week.",
    "Reports published during {item} highlighted steady growth in the region.",
    "On {item} the local museum opens its doors earlier than usual.",
    "The festival usually begins around {item} and attracts many visitors.",
]


def _circular_order_score(pts_2d: np.ndarray) -> float:
    """Measure how cleanly ordered items sit around a 2D circle in [0, 1].

    Computes complex coherence |mean(exp(i*(theta_obs - s*theta_true)))| over
    both clockwise and counter-clockwise orientations (1.0 = exact regular polygon).
    """
    c = pts_2d - pts_2d.mean(axis=0, keepdims=True)
    obs = np.arctan2(c[:, 1], c[:, 0]) % (2.0 * np.pi)
    true_ang = np.linspace(0.0, 2.0 * np.pi, len(pts_2d), endpoint=False)
    r_pos = float(np.abs(np.mean(np.exp(1j * (obs - true_ang)))))
    r_neg = float(np.abs(np.mean(np.exp(1j * (obs + true_ang)))))
    return max(r_pos, r_neg)


@torch.no_grad()
def run_gpt2_calendar_probe(cache_dir: Path, out_plot: Path) -> Dict[str, Any]:
    """Check if weekdays & months form circles in GPT-2 raw 768D and which BSF blocks absorb them."""
    print("\n[CalendarProbe] Testing Monday..Sunday & January..December across GPT-2 Layers 1..11...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, lm = _load_llm("gpt2", device=device)

    def _collect_mean_vecs(items: List[str]) -> Dict[int, np.ndarray]:
        by_layer = {L: [] for L in range(1, 12)}
        for item in items:
            item_vecs = {L: [] for L in range(1, 12)}
            item_ids = tok.encode(" " + item, add_special_tokens=False)
            target_id = item_ids[0]
            for tmpl in TEMPLATES:
                text = tmpl.format(item=item)
                ids = tok.encode(text, return_tensors="pt").to(device)
                # Find the exact token position of `item`
                matches = (ids[0] == target_id).nonzero(as_tuple=True)[0]
                if len(matches) == 0:
                    continue
                pos = int(matches[0].item())
                out = lm(input_ids=ids, output_hidden_states=True, use_cache=False)
                for L in range(1, 12):
                    item_vecs[L].append(out.hidden_states[L][0, pos].cpu().numpy())
            for L in range(1, 12):
                by_layer[L].append(np.mean(item_vecs[L], axis=0))
        return {L: np.stack(v, axis=0) for L, v in by_layer.items()}

    wd_vecs = _collect_mean_vecs(WEEKDAYS)
    mo_vecs = _collect_mean_vecs(MONTHS)

    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Measure PCA 2D circular coherence across all layers 1..11
    wd_scores, mo_scores = {}, {}
    best_wd_L, best_mo_L = 1, 1
    for L in range(1, 12):
        for vecs, store in [(wd_vecs[L], wd_scores), (mo_vecs[L], mo_scores)]:
            c = vecs - vecs.mean(axis=0, keepdims=True)
            _, s, vh = np.linalg.svd(c, full_matrices=False)
            p2 = c @ vh[:2].T
            var2 = float((s[0]**2 + s[1]**2) / max(float(np.sum(s**2)), 1e-12))
            store[L] = {"circ_coherence": round(_circular_order_score(p2), 4), "pc12_var": round(var2, 4)}
    best_wd_L = max(wd_scores, key=lambda L: wd_scores[L]["circ_coherence"])
    best_mo_L = max(mo_scores, key=lambda L: mo_scores[L]["circ_coherence"])

    # Check which of our 256 BSF blocks at Layer 3 & Layer 7 absorb weekdays and months!
    census = json.load(open(cache_dir.parent / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json", encoding="utf-8"))
    bsf_routing = {}
    for L in (3, 7):
        ckpt = torch.load(cache_dir / f"atlas_llm_bsf_gpt2_l{L}_n1600_g256_b3_k6_ep120.pt", map_location="cpu", weights_only=False)
        stats = np.load(cache_dir / f"atlas_llm_gpt2_l{L}_n1600_stats.npz")
        mu_mean = stats["mu_pos"].mean(axis=0)
        rms = float(stats["global_rms"])
        dec = ckpt["model"]["decoder"].numpy()  # (256, 3, 768)
        cls_map = {int(b["block_id"]): b["geometry_class"] for b in census["layers"][str(L)]["blocks"]}

        layer_route = {}
        for name, vecs in [("weekdays", wd_vecs[L]), ("months", mo_vecs[L])]:
            x_n = (vecs - mu_mean[None, :]) / rms
            # Block energy ||x_n D_g^T||^2 across all 256 blocks
            proj = np.einsum("nd,gbd->ngb", x_n, dec)
            energy = np.mean(np.sum(proj ** 2, axis=-1), axis=0)  # (256,)
            top3 = np.argsort(energy)[::-1][:3]
            layer_route[name] = [
                {"block_id": int(g), "class": cls_map.get(int(g), "unknown"), "mean_energy": round(float(energy[g]), 3)}
                for g in top3
            ]
        bsf_routing[str(L)] = layer_route

    # Also check how many times weekdays & months actually appear in our 192k WikiText-2 tokens!
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=1600, seq_len=128, seed=42)
    flat_ids = token_seqs[:, 8:].ravel()
    wd_count = sum(int(np.sum(flat_ids == tok.encode(" " + w, add_special_tokens=False)[0])) for w in WEEKDAYS)
    mo_count = sum(int(np.sum(flat_ids == tok.encode(" " + m, add_special_tokens=False)[0])) for m in MONTHS)

    # Plot best-layer 2D PCA projections of Weekdays & Months + depth coherence curve
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, items, vecs, L_best, title in [
        (axes[0], WEEKDAYS, wd_vecs[best_wd_L], best_wd_L, f"GPT-2 Raw 768D: Weekdays (Best L{best_wd_L})"),
        (axes[1], MONTHS, mo_vecs[best_mo_L], best_mo_L, f"GPT-2 Raw 768D: Months (Best L{best_mo_L})"),
    ]:
        c = vecs - vecs.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(c, full_matrices=False)
        p2 = c @ vh[:2].T
        loop = np.vstack([p2, p2[0]])
        ax.plot(loop[:, 0], loop[:, 1], "--", color="gray", alpha=0.6)
        cols = plt.cm.hsv(np.linspace(0, 0.9, len(items)))
        ax.scatter(p2[:, 0], p2[:, 1], c=cols, s=70, zorder=3)
        for i, lbl in enumerate(items):
            ax.text(p2[i, 0], p2[i, 1], f"  {lbl[:3]}", fontsize=8.5, fontweight="bold")
        sc = _circular_order_score(p2)
        ax.set_title(f"{title}\nCircular Order Coherence = {sc:.3f}", fontsize=9.8)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.25)

    Ls = list(range(1, 12))
    axes[2].plot(Ls, [wd_scores[L]["circ_coherence"] for L in Ls], "o-", lw=2.2, color="#2b6cb0", label="Weekdays (7)")
    axes[2].plot(Ls, [mo_scores[L]["circ_coherence"] for L in Ls], "s--", lw=2.2, color="#e53e3e", label="Months (12)")
    axes[2].set_xticks(Ls)
    axes[2].set_xlabel("GPT-2 Layer")
    axes[2].set_ylabel("2D PCA Circular Order Coherence")
    axes[2].set_title(f"Calendar Circularity Across Depth\n(WikiText freq: wd={wd_count} [{100*wd_count/len(flat_ids):.2f}%], mo={mo_count} [{100*mo_count/len(flat_ids):.2f}%])", fontsize=9.2)
    axes[2].set_ylim(0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_plot, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"  Weekdays: best L{best_wd_L} R_circ={wd_scores[best_wd_L]['circ_coherence']:.3f} (freq={wd_count}/192k = {100*wd_count/len(flat_ids):.2f}%) | "
        f"Months: best L{best_mo_L} R_circ={mo_scores[best_mo_L]['circ_coherence']:.3f} (freq={mo_count}/192k = {100*mo_count/len(flat_ids):.2f}%)",
        flush=True,
    )
    return {
        "wikitext_192k_counts": {
            "weekdays_total": wd_count,
            "weekdays_pct": round(100.0 * wd_count / len(flat_ids), 3),
            "months_total": mo_count,
            "months_pct": round(100.0 * mo_count / len(flat_ids), 3),
        },
        "best_weekday_layer": best_wd_L,
        "best_weekday_coherence": wd_scores[best_wd_L]["circ_coherence"],
        "best_month_layer": best_mo_L,
        "best_month_coherence": mo_scores[best_mo_L]["circ_coherence"],
        "by_layer_weekdays": {str(k): v for k, v in wd_scores.items()},
        "by_layer_months": {str(k): v for k, v in mo_scores.items()},
        "bsf_block_routing": bsf_routing,
    }


# ---------------------------------------------------------------------------
# 3. GPT-2 Layer 7 Task-Loss Ablation (Testing the CLT Hypothesis!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_gpt2_task_loss_ablation(cache_dir: Path, layer: int = 7, seed: int = 42) -> Dict[str, Any]:
    """Compare actual next-token cross-entropy loss increase when ablating each class."""
    print("\n[TaskAblation] Measuring GPT-2 next-token loss delta when zeroing L7 blocks by geometry class...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, lm = _load_llm("gpt2", device=device)
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)

    census = json.load(open(cache_dir.parent / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json", encoding="utf-8"))
    l_blocks = census["layers"][str(layer)]["blocks"]

    # Pick ALL 5 Unstructured blocks, plus 8 Packed Linear & 8 Nonlinear blocks (random seed=42)
    rng = np.random.default_rng(seed)
    unstruct = [b for b in l_blocks if b["geometry_class"] == "Unstructured / Null-Matched"]
    lrh = [b for b in l_blocks if b["geometry_class"] == "Packed Linear (LRH)"]
    nonlin = [b for b in l_blocks if b["geometry_class"] in ("Curved Arc", "Branching / Starburst", "2D Sheet / Disk", "Helix / 3D Curve")]

    groups = {
        "Unstructured / Null-Matched": unstruct,
        "Packed Linear (LRH)": [lrh[int(i)] for i in sorted(rng.choice(len(lrh), size=min(8, len(lrh)), replace=False))],
        "Nonlinear Manifolds": [nonlin[int(i)] for i in sorted(rng.choice(len(nonlin), size=min(8, len(nonlin)), replace=False))],
    }

    ckpt = torch.load(cache_dir / f"atlas_llm_bsf_gpt2_l{layer}_n1600_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
    stats = np.load(cache_dir / f"atlas_llm_gpt2_l{layer}_n1600_stats.npz")
    mu_pos = torch.as_tensor(stats["mu_pos"], dtype=torch.float32, device=device)  # (120, 768)
    dec_all = ckpt["model"]["decoder"].to(device)  # (256, 3, 768)

    # Evaluate on 64 real WikiText-2 sequences (64 * 119 = 7,616 next-token predictions!)
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=1600, seq_len=128, seed=42)
    eval_seqs = torch.as_tensor(token_seqs[:64], dtype=torch.long, device=device)

    # Precompute clean Layer 7 hidden states + baseline next-token CE loss
    h7_batches, targets_batches = [], []
    base_losses = []
    for start in range(0, 64, 16):
        inp = eval_seqs[start : start + 16]
        out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
        h7 = out.hidden_states[layer].detach()
        logits = out.logits[:, 8:-1, :]
        targs = inp[:, 9:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targs.reshape(-1))
        base_losses.append(float(loss.item()))
        h7_batches.append(h7)
        targets_batches.append(targs)
    base_loss = float(np.mean(base_losses))

    def _ablate_subspace_loss(d_g: torch.Tensor) -> Tuple[float, float]:
        """Project out centered 3D subspace d_g from positions 8..127 and measure dLoss & removed energy."""
        losses, energies = [], []
        for h7, targs in zip(h7_batches, targets_batches):
            h_mod = h7.clone()
            # Subtract projection of (h - mu_pos) onto 3D orthonormal frame d_g (3, 768)
            centered = h_mod[:, 8:, :] - mu_pos[None, :, :]
            proj_coords = torch.matmul(centered, d_g.T)        # (B, 120, 3)
            proj_vec = torch.matmul(proj_coords, d_g)          # (B, 120, 768)
            energies.append(float(torch.mean(torch.sum(proj_vec ** 2, dim=-1)).item()))
            h_mod[:, 8:, :] -= proj_vec

            h = h_mod
            for blk in blocks[layer:]:
                out_b = blk(h)
                h = out_b[0] if isinstance(out_b, tuple) else out_b
            h_f = backbone.ln_f(h)
            logits = lm.lm_head(h_f[:, 8:-1, :])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targs.reshape(-1))
            losses.append(float(loss.item()))
        return float(np.mean(losses)) - base_loss, float(np.mean(energies))

    # Also test 6 random 3D orthonormal subspaces as a baseline!
    rand_dlosses, rand_dloss_per_e = [], []
    for r_i in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(768, 3)))
        d_rand = torch.as_tensor(q.T.astype(np.float32), device=device)
        dl, en = _ablate_subspace_loss(d_rand)
        rand_dlosses.append(dl)
        rand_dloss_per_e.append(dl / max(en, 1e-8))

    summary: Dict[str, Any] = {
        "baseline_ce_loss": round(base_loss, 4),
        "random_3d_subspace": {
            "mean_dloss": round(float(np.mean(rand_dlosses)), 5),
            "mean_dloss_per_energy": round(float(np.mean(rand_dloss_per_e)), 6),
        },
        "by_class": {},
    }
    print(f"  Baseline CE loss = {base_loss:.4f} | Random 3D ablation dLoss = {np.mean(rand_dlosses):+.5f}", flush=True)

    for cname, blks in groups.items():
        rows = []
        for b in blks:
            g = int(b["block_id"])
            dl, en = _ablate_subspace_loss(dec_all[g])
            rows.append({
                "block_id": g,
                "n_active": int(b["n_active"]),
                "dloss": round(dl, 5),
                "removed_energy": round(en, 3),
                "dloss_per_energy": round(dl / max(en, 1e-8), 6),
            })
        m_dl = float(np.mean([r["dloss"] for r in rows]))
        m_en = float(np.mean([r["removed_energy"] for r in rows]))
        m_dpe = float(np.mean([r["dloss_per_energy"] for r in rows]))
        summary["by_class"][cname] = {
            "n_blocks": len(rows),
            "mean_dloss": round(m_dl, 5),
            "ratio_vs_random_dloss": round(m_dl / max(float(np.mean(rand_dlosses)), 1e-8), 2),
            "mean_removed_energy": round(m_en, 3),
            "mean_dloss_per_energy": round(m_dpe, 6),
            "ratio_vs_random_per_energy": round(m_dpe / max(float(np.mean(rand_dloss_per_e)), 1e-8), 2),
            "blocks": rows,
        }
        print(
            f"  [{cname:<28}] mean dLoss={m_dl:+.5f} ({m_dl/max(np.mean(rand_dlosses),1e-8):.2f}x rand) | "
            f"energy={m_en:.2f} | dLoss/energy={m_dpe:.6f} ({m_dpe/max(np.mean(rand_dloss_per_e),1e-8):.2f}x rand)",
            flush=True,
        )

    del lm, h7_batches, targets_batches
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    return summary


def run_all() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    # 1. Manifold Feature Visualization on our 2 headline vision manifolds!
    viz_dino = visualize_vision_manifold(
        model_key="dinov2",
        layer=3,
        block_id=41,
        geom_class="Closed Ring (S1)",
        cache_dir=cache_dir,
        out_path=outputs_dir / "manifold_viz_dinov2_l3_blk41_ring.png",
    )
    viz_clip = visualize_vision_manifold(
        model_key="clip",
        layer=7,
        block_id=98,
        geom_class="Curved Arc",
        cache_dir=cache_dir,
        out_path=outputs_dir / "manifold_viz_clip_l7_blk98_arc.png",
    )

    # 2. GPT-2 Calendar-Circle Probe
    cal = run_gpt2_calendar_probe(cache_dir, outputs_dir / "gpt2_calendar_circles.png")

    # 3. GPT-2 Layer 7 Task-Loss Ablation (Testing the CLT Hypothesis!)
    abl = run_gpt2_task_loss_ablation(cache_dir, layer=7)

    report = {
        "manifold_viz": {"dinov2_l3_blk41": viz_dino, "clip_l7_blk98": viz_clip},
        "gpt2_calendar_probe": cal,
        "gpt2_l7_task_loss_ablation": abl,
        "runtime_sec": round(time.time() - t0, 2),
    }
    json_path = outputs_dir / "gpt2_calendar_and_ablation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== MANIFOLD VIZ + CALENDAR + ABLATION COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON: {json_path}", flush=True)


if __name__ == "__main__":
    run_all()
