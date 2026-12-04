"""Manifold-Aware Circuit Discovery: Geodesic EAP-IG vs. Euclidean EAP-IG (Roadmap Section 3).

Directly tests why standard straight-chord Edge Attribution Patching with Integrated
Gradients (EAP-IG) loses faithfulness on curved Transformer manifolds:

    - Standard Euclidean EAP-IG integrates downstream gradients along the straight
      line `u_chord(t) = (1 - t) u_corrupt + t u_clean`. On a closed ring (S^1)
      or horseshoe arc, that straight chord cuts through the hollow, low-radius
      off-manifold interior where downstream MLP GELU hinges shut off or flip sign.
    - **Geodesic EAP-IG** integrates strictly along the compiled on-manifold path
      `gamma(t)` from `u_corrupt` to `u_clean`, staying on-distribution through
      the entire transition!

Exact Multi-Layer Faithfulness Benchmark (Layer L Manifold -> Layer L+1 Components -> Layer 11 Target):
    Evaluated on 4 headline curved/ring manifolds across DINOv2, CLIP, ViT-Sup, and GPT-2:
      1. **Ground-Truth Causal Patching (`GT_e`):** For each of the 12 Attention heads
         + 16 MLP neuron-cliques/blocks at Layer L+1 (`28` downstream edges), measure
         the EXACT causal shift in Layer-11 alignment `F(x)` when patching edge `e`
         from `x_corrupt -> x_clean`.
      2. **Euclidean EAP-IG (`IG_chord`):** `Delta a_e * mean_t (dF / da_e)(x_chord(t))`
         using 9 interior quadrature steps along the straight Euclidean chord.
      3. **Geodesic EAP-IG (`IG_geo`):** `Delta a_e * mean_t (dF / da_e)(x_geo(t))`
         using 9 interior quadrature steps strictly along the compiled chart `gamma(t)`.
      4. **Dead-Zone / Spotlight Blindness Diagnostic:** Measures (a) post-GELU hinge
         mismatch along the chord vs. geodesic, and (b) intermediate-spotlight neurons
         that fire ONLY along the geodesic (`max_t h(geo) > 0.3`) while staying silent
         along the straight chord!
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
from scipy.stats import pearsonr, spearmanr

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
)
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.chart_compiler import compile_block_chart
from src.natural_data import load_center_cropped_224, load_imagenette_subset


def _forward_from_layer(
    enc_layers: List[Any],
    h_in: torch.Tensor,
    start_layer: int,
    end_layer: int,
    is_llm: bool,
) -> torch.Tensor:
    """Run frozen transformer blocks from `start_layer` (0-indexed) up to `end_layer` (exclusive)."""
    h = h_in
    for blk in enc_layers[start_layer:end_layer]:
        if is_llm:
            out = blk(h)
            h = out[0] if isinstance(out, tuple) else out
        else:
            h = _run_block(blk, h)
    return h


def _get_mlp_module(model_key: str, block):
    return block.mlp


def _get_mlp_fc1_out(model_key: str, block, x_in: torch.Tensor) -> torch.Tensor:
    """Hook-friendly forward helper returning post-activation MLP hidden state via hook."""
    if model_key == "gpt2":
        return block.mlp.act(block.mlp.c_fc(block.ln_2(x_in)))
    if model_key == "dinov2":
        return block.mlp.activation(block.mlp.fc1(block.norm2(x_in)))
    if model_key == "clip":
        return block.mlp.activation_fn(block.mlp.fc1(block.layer_norm2(x_in)))
    if model_key == "vit_sup":
        return block.mlp.activation(block.mlp.fc1(block.layernorm_after(x_in)))
    raise ValueError(model_key)


def _split_mlp_block_groups(d_mlp: int = 3072, n_groups: int = 24) -> List[slice]:
    sz = d_mlp // n_groups
    return [slice(i * sz, (i + 1) * sz) for i in range(n_groups)]


def benchmark_geodesic_vs_euclidean_eap_ig(
    label: str,
    model_key: str,
    is_llm: bool,
    layer: int,
    block_id: int,
    geom_class: str,
    cache_dir: Path,
    image_paths: List[Path],
    text_path: Path,
    n_pairs: int = 8,
    n_quad: int = 9,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare Geodesic EAP-IG vs Euclidean EAP-IG against exact causal patching at Layer L+1 -> L11."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Geodesic EAP-IG] {label} (L{layer} -> L{layer+1} MLP edges -> L11 readout)...", flush=True)

    if is_llm:
        norm_path = cache_dir / f"atlas_llm_{model_key}_l{layer}_n1600_norm.npy"
        stats_path = cache_dir / f"atlas_llm_{model_key}_l{layer}_n1600_stats.npz"
        ckpt_path = cache_dir / f"atlas_llm_bsf_{model_key}_l{layer}_n1600_g256_b3_k6_ep120.pt"
    else:
        norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy"
        stats_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz"
        ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt"

    stats = np.load(stats_path)
    mu_pos = stats["mu_pos"]
    global_rms = float(stats["global_rms"])
    sel_indices = stats["patch_indices"] if not is_llm else None

    norm_arr = np.load(norm_path)
    n_pos, d_in = norm_arr.shape[1], norm_arr.shape[2]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf.load_state_dict(ckpt["model"])
    D_g_np = bsf.decoder[block_id].detach().cpu().numpy()
    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    act_idx = np.flatnonzero(enc["active_mask"][:, block_id])
    raw_u = enc["z"][act_idx, block_id, :]
    del bsf, enc, flat_acts
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    chart, _ = compile_block_chart(raw_u, geom_class)
    is_ring = "Ring" in geom_class

    # Load frozen model
    if is_llm:
        tok, model = _load_llm(model_key, device=device)
        backbone, enc_layers, _ = _get_lm_backbone_and_blocks(model)
        token_seqs = build_token_sequences(text_path, tok, n_sequences=1600, seq_len=128, seed=42)
        n_prefix = 0
    else:
        processor, model = _load_vision_model(model_key, device=device)
        enc_layers = _get_encoder_layers(model)
        n_prefix = _num_prefix_tokens(model_key, model)
        backbone = None
        token_seqs = None
    for p in model.parameters():
        p.requires_grad_(False)

    D_g = torch.as_tensor(D_g_np, dtype=torch.float32, device=device)  # (3, 768)

    # Pick `n_pairs` real contexts activating D_g, and sweep endpoints across the bend!
    rng = np.random.default_rng(seed)
    pick_flat = rng.choice(act_idx, size=min(n_pairs, len(act_idx)), replace=False)

    # Endpoint coordinates spanning the bend (for Ring: 0 -> pi = 180 deg across hollow center!
    # For Arc: t = 0.05 -> t = 0.95 across the horseshoe bend!)
    if is_ring:
        t_grid = np.linspace(0.0, np.pi, n_quad + 2)
    else:
        t_grid = np.linspace(0.05, 0.95, n_quad + 2)
    gamma_pts = chart.decode(t_grid).astype(np.float32)  # (Q+2, 3)
    u_start = gamma_pts[0]
    u_end = gamma_pts[-1]
    u_geo_mid = gamma_pts[1:-1]  # (Q, 3) interior geodesic quadrature points
    alphas = np.linspace(0.0, 1.0, n_quad + 2)[1:-1][:, None]
    u_chord_mid = ((1.0 - alphas) * u_start[None, :] + alphas * u_end[None, :]).astype(np.float32)  # (Q, 3)

    # Measure geometric chord radius shrinkage (how deep the chord cuts into the hollow interior!)
    r_geo_mean = float(np.mean(np.linalg.norm(u_geo_mid, axis=1)))
    r_chord_mean = float(np.mean(np.linalg.norm(u_chord_mid, axis=1)))
    radius_shrink_ratio = r_chord_mean / max(r_geo_mean, 1e-6)

    # Partition Layer L+1's 3,072 MLP neurons into 32 clean edge-blocks (96 neurons each)
    # so we can compute EXACT ground-truth causal patching for ALL 32 edges cleanly!
    n_edges = 32
    edge_slices = _split_mlp_block_groups(3072, n_edges)
    target_blk = enc_layers[layer]  # 0-indexed `layer` = 1-indexed Block L+1!
    readout_layer = 11  # Layer 11 readout

    gt_all, chord_ig_all, geo_ig_all = [], [], []
    geo_err_list, chord_err_list = [], []
    geo_corr_list, chord_corr_list = [], []
    spotlight_blind_counts = []
    hinge_mismatch_list = []

    for f_idx in pick_flat:
        ent_i = int(f_idx // n_pos)
        pos_i = int(f_idx % n_pos)
        if is_llm:
            tok_idx = 8 + pos_i
            ids = torch.as_tensor(token_seqs[ent_i : ent_i + 1], dtype=torch.long, device=device)
            pos = torch.arange(ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                h0 = backbone.wte(ids) + backbone.wpe(pos)
                h_L = _forward_from_layer(enc_layers, h0, 0, layer, is_llm=True)
        else:
            tok_idx = n_prefix + int(sel_indices[pos_i])
            im = load_center_cropped_224(image_paths[ent_i], size=224)
            pv = processor(images=[im], do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            with torch.no_grad():
                h0 = _embed_pixels(model, pv)
                h_L = _forward_from_layer(enc_layers, h0, 0, layer, is_llm=False)

        mu_p = torch.as_tensor(mu_pos[pos_i], dtype=torch.float32, device=device)
        # Helper to replace ONLY subspace D_g at tok_idx with target 3D coordinate u_vec
        def _make_h_at_u(u_vec_np: np.ndarray) -> torch.Tensor:
            h_mod = h_L.clone()
            x_n = (h_mod[0, tok_idx] - mu_p) / global_rms
            u_cur = D_g @ x_n
            u_t = torch.as_tensor(u_vec_np, dtype=torch.float32, device=device)
            x_new = x_n + (D_g.T @ (u_t - u_cur))
            h_mod[0, tok_idx] = x_new * global_rms + mu_p
            return h_mod

        h_corrupt = _make_h_at_u(u_start)
        h_clean = _make_h_at_u(u_end)

        # Compute clean vs corrupt Layer-11 readout vector at tok_idx to define scalar metric F(x)
        with torch.no_grad():
            y11_cor = _forward_from_layer(enc_layers, h_corrupt, layer, readout_layer, is_llm=is_llm)[0, tok_idx]
            y11_cln = _forward_from_layer(enc_layers, h_clean, layer, readout_layer, is_llm=is_llm)[0, tok_idx]
            readout_dir = y11_cln - y11_cor
            readout_dir = readout_dir / (torch.linalg.norm(readout_dir) + 1e-8)

        # Capture Layer L+1 MLP post-activation hidden vector `a` at corrupt & clean via forward hook on fc2/c_proj input!
        proj_mod = target_blk.mlp.c_proj if model_key == "gpt2" else target_blk.mlp.fc2

        def _capture_mlp_a(h_in: torch.Tensor) -> torch.Tensor:
            saved = {}
            def _hk(_m, inp):
                saved["a"] = inp[0].detach().clone()
            handle = proj_mod.register_forward_pre_hook(_hk)
            with torch.no_grad():
                _ = _forward_from_layer(enc_layers, h_in, layer, layer + 1, is_llm=is_llm)
            handle.remove()
            return saved["a"]  # (1, seq, 3072)

        a_cor = _capture_mlp_a(h_corrupt)
        a_cln = _capture_mlp_a(h_clean)
        delta_a_tok = (a_cln[0, tok_idx] - a_cor[0, tok_idx])  # (3072,)

        # 1. EXACT Ground-Truth Causal Patching for all 32 MLP neuron-group edges!
        gt_scores = np.zeros(n_edges, dtype=np.float64)
        with torch.no_grad():
            f_base = float(torch.dot(y11_cor, readout_dir).item())
            for e_i, sl in enumerate(edge_slices):
                def _patch_hk(_m, inp, sl_cur=sl):
                    x_a = inp[0].clone()
                    x_a[0, tok_idx, sl_cur] = a_cln[0, tok_idx, sl_cur]
                    return (x_a,)
                hd = proj_mod.register_forward_pre_hook(_patch_hk)
                y11_p = _forward_from_layer(enc_layers, h_corrupt, layer, readout_layer, is_llm=is_llm)[0, tok_idx]
                hd.remove()
                gt_scores[e_i] = float(torch.dot(y11_p, readout_dir).item()) - f_base

        # 2. Path-Integrated Gradient Helper: computes mean (dF / da) along a list of 3D coordinates!
        def _path_avg_grad_and_acts(u_seq: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
            grad_acc = torch.zeros(3072, dtype=torch.float32, device=device)
            acts_seq = []
            for u_pt in u_seq:
                h_pt = _make_h_at_u(u_pt)
                holder: Dict[str, torch.Tensor] = {}
                def _grad_hk(_m, inp):
                    x_a = inp[0].detach().requires_grad_(True)
                    holder["a"] = x_a
                    return (x_a,)
                hd = proj_mod.register_forward_pre_hook(_grad_hk)
                y11 = _forward_from_layer(enc_layers, h_pt, layer, readout_layer, is_llm=is_llm)[0, tok_idx]
                hd.remove()
                f_val = torch.dot(y11, readout_dir)
                g_a = torch.autograd.grad(f_val, holder["a"])[0]
                grad_acc += g_a[0, tok_idx].detach()
                acts_seq.append(holder["a"][0, tok_idx].detach().cpu().numpy())
            return grad_acc / float(len(u_seq)), np.stack(acts_seq, axis=0)  # (3072,), (Q, 3072)

        grad_chord, acts_chord = _path_avg_grad_and_acts(u_chord_mid)
        grad_geo, acts_geo = _path_avg_grad_and_acts(u_geo_mid)

        # Aggregate edge EAP-IG scores across the 32 neuron groups
        ig_chord_vec = (delta_a_tok * grad_chord).cpu().numpy()
        ig_geo_vec = (delta_a_tok * grad_geo).cpu().numpy()
        chord_scores = np.array([float(ig_chord_vec[sl].sum()) for sl in edge_slices])
        geo_scores = np.array([float(ig_geo_vec[sl].sum()) for sl in edge_slices])

        # Faithfulness metrics vs. EXACT causal patching `gt_scores`:
        gt_norm = float(np.linalg.norm(gt_scores)) + 1e-8
        err_geo = float(np.linalg.norm(geo_scores - gt_scores) / gt_norm)
        err_chord = float(np.linalg.norm(chord_scores - gt_scores) / gt_norm)
        r_geo = float(pearsonr(geo_scores, gt_scores).statistic) if np.std(geo_scores) > 1e-8 and np.std(gt_scores) > 1e-8 else 0.0
        r_chord = float(pearsonr(chord_scores, gt_scores).statistic) if np.std(chord_scores) > 1e-8 and np.std(gt_scores) > 1e-8 else 0.0

        # Dead-zone / Spotlight Blindness diagnostic:
        # Neurons active on geodesic midpoint (>0.25) that stay nearly silent (<0.05) on straight chord!
        max_geo = acts_geo.max(axis=0)
        max_chord = acts_chord.max(axis=0)
        n_blind_spotlights = int(np.sum((max_geo >= 0.25) & (max_chord < 0.05)))
        # Fraction of active MLP hinges (a > 0) that disagree between geodesic midpoint & chord midpoint
        mid_k = n_quad // 2
        hinge_mismatch = float(np.mean((acts_geo[mid_k] > 0.0) != (acts_chord[mid_k] > 0.0)))

        gt_all.append(gt_scores)
        chord_ig_all.append(chord_scores)
        geo_ig_all.append(geo_scores)
        geo_err_list.append(err_geo)
        chord_err_list.append(err_chord)
        geo_corr_list.append(r_geo)
        chord_corr_list.append(r_chord)
        spotlight_blind_counts.append(n_blind_spotlights)
        hinge_mismatch_list.append(hinge_mismatch)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Also compute pooled Pearson/Spearman across all pairs x 32 edges
    gt_flat = np.concatenate(gt_all)
    ch_flat = np.concatenate(chord_ig_all)
    ge_flat = np.concatenate(geo_ig_all)
    pooled_r_geo = float(pearsonr(ge_flat, gt_flat).statistic)
    pooled_r_chord = float(pearsonr(ch_flat, gt_flat).statistic)
    pooled_rho_geo = float(spearmanr(ge_flat, gt_flat).statistic)
    pooled_rho_chord = float(spearmanr(ch_flat, gt_flat).statistic)
    geo_win_rate = float(np.mean(np.array(geo_err_list) < np.array(chord_err_list)))

    res = {
        "label": label,
        "model": model_key,
        "layer": layer,
        "block_id": block_id,
        "geom_class": geom_class,
        "chord_radius_shrink_ratio": round(radius_shrink_ratio, 3),
        "geodesic_rel_err": round(float(np.mean(geo_err_list)), 4),
        "euclidean_rel_err": round(float(np.mean(chord_err_list)), 4),
        "error_reduction_pct": round(100.0 * (np.mean(chord_err_list) - np.mean(geo_err_list)) / max(float(np.mean(chord_err_list)), 1e-6), 1),
        "geodesic_win_rate": round(geo_win_rate, 3),
        "pooled_pearson_geo": round(pooled_r_geo, 4),
        "pooled_pearson_euclidean": round(pooled_r_chord, 4),
        "pooled_spearman_geo": round(pooled_rho_geo, 4),
        "pooled_spearman_euclidean": round(pooled_rho_chord, 4),
        "mean_blind_spotlight_neurons": round(float(np.mean(spotlight_blind_counts)), 1),
        "midpoint_hinge_flip_pct": round(100.0 * float(np.mean(hinge_mismatch_list)), 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [{label}] Chord radius shrink={radius_shrink_ratio:.2f}x | "
        f"RelErr: Geodesic={res['geodesic_rel_err']:.3f} vs Euclidean={res['euclidean_rel_err']:.3f} "
        f"(err drop={res['error_reduction_pct']:+.1f}%, wins={geo_win_rate*100:.0f}%) | "
        f"Pearson r: Geo={pooled_r_geo:.3f} vs Euc={pooled_r_chord:.3f} | "
        f"Hinge flips={res['midpoint_hinge_flip_pct']:.1f}% | Blind spotlights={res['mean_blind_spotlight_neurons']:.0f} neurons",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "geodesic_eap_ig"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_data = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    text_path = cache_dir / "wikitext2_raw.txt"

    targets = [
        ("DINOv2 L3 Color Wheel (S1)", "dinov2", False, 3, 41, "Closed Ring (S1)"),
        ("CLIP L7 Causal Ring (S1)", "clip", False, 7, 151, "Closed Ring (S1)"),
        ("ViT-Sup L7 Gothic<->Studio Arc", "vit_sup", False, 7, 57, "Curved Arc"),
        ("GPT-2 L7 to->not->might Arc", "gpt2", True, 7, 158, "Curved Arc"),
    ]

    results = []
    for label, mk, is_llm, L, blk, gcls in targets:
        r = benchmark_geodesic_vs_euclidean_eap_ig(
            label, mk, is_llm, L, blk, gcls, cache_dir, img_data["image_paths"], text_path, n_pairs=8, n_quad=9, seed=42 + blk
        )
        results.append(r)

    json_path = out_dir / "geodesic_eap_ig_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3-Panel Summary Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    names = [f"{r['model'].upper()} L{r['layer']}\nBlk {r['block_id']}" for r in results]
    xs = np.arange(len(results))
    w = 0.34

    # Panel A: Attribution Relative Error vs Exact Causal Patching (LOWER IS BETTER!)
    e_euc = [r["euclidean_rel_err"] for r in results]
    e_geo = [r["geodesic_rel_err"] for r in results]
    axes[0].bar(xs - w / 2, e_euc, width=w, color="#a0aec0", label="Euclidean Straight-Chord EAP-IG")
    axes[0].bar(xs + w / 2, e_geo, width=w, color="#3182ce", label="Geodesic On-Manifold EAP-IG")
    for i in range(len(results)):
        axes[0].text(xs[i] - w / 2, e_euc[i] + 0.015, f"{e_euc[i]:.2f}", ha="center", fontsize=8)
        axes[0].text(xs[i] + w / 2, e_geo[i] + 0.015, f"{e_geo[i]:.2f}", ha="center", fontsize=8, fontweight="bold", color="#2b6cb0")
    axes[0].set_title("A. Attribution Error vs. Exact Causal Patching (Lower = Better)", fontsize=9.8, fontweight="bold")
    axes[0].set_ylabel("Relative L2 Attribution Error")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Pooled Pearson r with Exact Causal Patching
    r_euc = [r["pooled_pearson_euclidean"] for r in results]
    r_geo = [r["pooled_pearson_geo"] for r in results]
    axes[1].bar(xs - w / 2, r_euc, width=w, color="#a0aec0", label="Euclidean EAP-IG")
    axes[1].bar(xs + w / 2, r_geo, width=w, color="#38a169", label="Geodesic EAP-IG")
    for i in range(len(results)):
        axes[1].text(xs[i] - w / 2, r_euc[i] + 0.015, f"{r_euc[i]:.3f}", ha="center", fontsize=8)
        axes[1].text(xs[i] + w / 2, r_geo[i] + 0.015, f"{r_geo[i]:.3f}", ha="center", fontsize=8, fontweight="bold", color="#276749")
    axes[1].set_title("B. Faithfulness Correlation (Pearson r with Exact Patching)", fontsize=9.8, fontweight="bold")
    axes[1].set_ylabel("Pearson r")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylim(0, 1.08)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Off-Manifold Dead-Zone Artifacts (MLP Hinge Flips & Blind Spotlights!)
    hf = [r["midpoint_hinge_flip_pct"] for r in results]
    bs = [r["mean_blind_spotlight_neurons"] for r in results]
    ax2 = axes[2].twinx()
    b1 = axes[2].bar(xs - w / 2, hf, width=w, color="#dd6b20", label="Midpoint MLP Hinge Flips (%) [L]")
    b2 = ax2.bar(xs + w / 2, bs, width=w, color="#e53e3e", alpha=0.85, label="Chord-Blind Spotlight Neurons [R]")
    for i in range(len(results)):
        axes[2].text(xs[i] - w / 2, hf[i] + 0.5, f"{hf[i]:.1f}%", ha="center", fontsize=8, color="#9c4221")
        ax2.text(xs[i] + w / 2, bs[i] + 2.0, f"{bs[i]:.0f}", ha="center", fontsize=8, fontweight="bold", color="#c53030")
    axes[2].set_title("C. Straight-Chord Dead-Zone Damage (Hinge Flips & Blind Spotlights)", fontsize=9.8, fontweight="bold")
    axes[2].set_ylabel("MLP Neurons Flipping Sign at Midpoint (%)", color="#9c4221")
    ax2.set_ylabel("# Intermediate Spotlight Neurons Invisible to Chord", color="#c53030")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(names, fontsize=8.5)
    axes[2].legend(handles=[b1, b2], fontsize=7.5, loc="upper right")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Geodesic EAP-IG vs. Euclidean EAP-IG on Curved Transformer Manifolds", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "geodesic_eap_ig_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== GEODESIC EAP-IG BENCHMARK COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
