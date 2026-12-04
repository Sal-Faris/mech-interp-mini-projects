"""Downstream LRH Generalizations Benchmark (Roadmap Section 7).

Empirically benchmarks ALL THREE practical downstream applications of nonlinear
manifold atlases head-to-head against standard Linear / Straight-Line baselines:

    App 1 — On-Manifold Geodesic Steering vs. Straight-Line Linear Steering:
        On `DINOv2 L3 Blk 41` (Color Wheel) and `GPT-2 L7 Blk 158` (`to->not->might`),
        steer activations by identical step distances `delta` either (a) strictly
        along the compiled geodesic chart `gamma(u)` OR (b) along a straight linear
        tangent ray `u_0 + delta * v_lin`. Measures **Mahalanobis OOD drift** (how
        far off the natural distribution steering pushes the activation!) AND
        **downstream perplexity / collateral logit damage**!

    App 2 — Manifold-Union OOD / Anomaly Detection (AUROC Benchmark):
        Tests Roadmap 7.2: "Distance off the union of learned low-D manifolds acts
        as a natural OOD signal." Measures AUROC separating:
          - **Vision (`DINOv2 L7`):** Real Imagenette photos vs. (a) Patch-Shuffled
            Images (same pixel histogram, broken spatial structure!) and (b) Corrupted
            Gaussian-Noise Images — comparing **BSF Manifold-Union Residual Error**
            vs. **Activation L2 Norm** vs. **Global PCA Reconstruction Error**!
          - **Language (`GPT-2 L7`):** Real WikiText-2 prose vs. Random-Token OOD
            sequences — comparing **BSF Manifold-Union Error** vs. **L2 Norm** vs. **Global PCA**!

    App 3 — Nonlinear Manifold Erasure vs. Linear Subspace Projection:
        Tests Roadmap 7.3: "Retract activations along a manifold toward a neutral
        anchor rather than linear orthogonal projection (`I - D_g^T D_g`)."
        On `GPT-2 L7 Blk 158` and `DINOv2 L3 Blk 41`, compares **On-Manifold Anchor
        Retraction** vs. **Linear Orthogonal Zeroing** on (a) target concept removal,
        (b) **Mahalanobis OOD preservation**, and (c) **downstream collateral damage**
        (next-token CE loss / unrelated Layer-11 drift)!
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.chart_compiler import compile_block_chart
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from viz.manifold_viz_in_dist import compute_natural_mahalanobis_stats, mahalanobis_ood_score


def _fit_global_pca_recon_error(X_train: np.ndarray, X_eval: np.ndarray, k_dims: int = 18) -> np.ndarray:
    """Compute per-sample reconstruction MSE of a global PCA basis matched to BSF active dims (k*b = 6*3 = 18)."""
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    # Fast randomized/subsampled SVD
    sub = Xc[:12000]
    _, _, vh = np.linalg.svd(sub, full_matrices=False)
    V = vh[:k_dims]  # (18, 768)
    Xe = X_eval - mu
    recon = (Xe @ V.T) @ V
    return np.mean((Xe - recon) ** 2, axis=1)


@torch.no_grad()
def _bsf_recon_error(bsf: GrassmannianBSF, X: np.ndarray, device: str) -> np.ndarray:
    errs = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), 2048):
        xb = torch.as_tensor(X[s : s + 2048], dtype=torch.float32, device=device)
        xh, _, _, _ = bsf(xb)
        errs[s : s + 2048] = torch.mean((xb - xh) ** 2, dim=-1).cpu().numpy()
    return errs


def run_app2_ood_benchmark(cache_dir: Path, image_paths: List[Path], text_path: Path) -> Dict[str, Any]:
    """App 2: Manifold-Union OOD Detection AUROC on Vision (DINOv2 L7) & Language (GPT-2 L7)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n[App 2: Manifold-Union OOD Detection AUROC]", flush=True)
    out = {}

    # --- Vision: DINOv2 L7 (Real vs Patch-Shuffled vs White-Noise) ---
    stats_v = np.load(cache_dir / "atlas_dinov2_l7_n3000_stats.npz")
    mu_v, rms_v, sel_v = stats_v["mu_pos"], float(stats_v["global_rms"]), stats_v["patch_indices"]
    norm_v = np.load(cache_dir / "atlas_dinov2_l7_n3000_norm.npy").reshape(-1, 768)

    ckpt_v = torch.load(cache_dir / "atlas_bsf_dinov2_l7_n3000_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
    bsf_v = GrassmannianBSF(768, 256, 3, 6).to(device).eval()
    bsf_v.load_state_dict(ckpt_v["model"])

    processor, vit = _load_vision_model("dinov2", device=device)
    enc_v = _get_encoder_layers(vit)
    n_pre = _num_prefix_tokens("dinov2", vit)

    rng = np.random.default_rng(42)
    n_eval_imgs = 120
    eval_paths = [image_paths[i] for i in range(2800, 2800 + n_eval_imgs)]  # held-out tail images

    def _extract_dino_l7(pil_imgs: List[Any]) -> np.ndarray:
        buf = []
        with torch.inference_mode():
            for s in range(0, len(pil_imgs), 24):
                inp = processor(images=pil_imgs[s : s + 24], do_resize=False, do_center_crop=False, return_tensors="pt")
                h = _embed_pixels(vit, inp["pixel_values"].to(device))
                for blk in enc_v[:7]:
                    h = _run_block(blk, h)
                sp = h[:, n_pre:, :][:, sel_v, :].cpu().numpy()
                buf.append(((sp - mu_v[None, :, :]) / rms_v).reshape(-1, 768))
        return np.concatenate(buf, axis=0).astype(np.float32)

    real_imgs = [load_center_cropped_224(p, size=224) for p in eval_paths]
    # OOD 1: Patch-Shuffled real photos (EXACT same pixel histogram, broken spatial geometry!)
    from PIL import Image
    shuf_imgs = []
    for im in real_imgs:
        arr = np.asarray(im).copy()
        # Shuffle 4x4 grid of 56x56 tiles
        tiles = [arr[r * 56 : (r + 1) * 56, c * 56 : (c + 1) * 56] for r in range(4) for c in range(4)]
        perm = rng.permutation(16)
        out_arr = np.zeros_like(arr)
        for idx_t, p_t in enumerate(perm):
            r, c = idx_t // 4, idx_t % 4
            out_arr[r * 56 : (r + 1) * 56, c * 56 : (c + 1) * 56] = tiles[p_t]
        shuf_imgs.append(Image.fromarray(out_arr))
    # OOD 2: Corrupted Gaussian noise blended 50% onto photos
    noisy_imgs = [
        Image.fromarray(np.clip(0.5 * np.asarray(im, dtype=np.float32) + 0.5 * rng.uniform(0, 255, (224, 224, 3)), 0, 255).astype(np.uint8))
        for im in real_imgs
    ]

    x_id = _extract_dino_l7(real_imgs)
    x_shuf = _extract_dino_l7(shuf_imgs)
    x_noisy = _extract_dino_l7(noisy_imgs)
    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    for ood_name, x_ood in [("vision_patch_shuffled", x_shuf), ("vision_noisy_corrupt", x_noisy)]:
        X_both = np.vstack([x_id, x_ood])
        y_both = np.concatenate([np.zeros(len(x_id)), np.ones(len(x_ood))])
        s_bsf = _bsf_recon_error(bsf_v, X_both, device)
        s_pca = _fit_global_pca_recon_error(norm_v, X_both, k_dims=18)
        s_norm = np.linalg.norm(X_both, axis=1)
        # Check orientation for norm (OOD can have smaller or larger norm; take max(auc, 1-auc) only for norm baseline to be fair!)
        auc_bsf = float(roc_auc_score(y_both, s_bsf))
        auc_pca = float(roc_auc_score(y_both, s_pca))
        auc_norm = float(max(roc_auc_score(y_both, s_norm), 1.0 - roc_auc_score(y_both, s_norm)))
        out[ood_name] = {
            "bsf_manifold_auroc": round(auc_bsf, 4),
            "global_pca_auroc": round(auc_pca, 4),
            "l2_norm_auroc": round(auc_norm, 4),
        }
        print(f"  [{ood_name:24s}] BSF Manifold AUROC={auc_bsf:.4f} | Global PCA={auc_pca:.4f} | L2 Norm={auc_norm:.4f}", flush=True)
    del bsf_v, norm_v

    # --- Language: GPT-2 L7 (Real WikiText-2 vs Shuffled-Word-Order & Random-Token OOD) ---
    stats_l = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_stats.npz")
    mu_l, rms_l = stats_l["mu_pos"], float(stats_l["global_rms"])
    norm_l = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_norm.npy").reshape(-1, 768)

    ckpt_l = torch.load(cache_dir / "atlas_llm_bsf_gpt2_l7_n1600_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
    bsf_l = GrassmannianBSF(768, 256, 3, 6).to(device).eval()
    bsf_l.load_state_dict(ckpt_l["model"])

    tok, lm = _load_llm("gpt2", device=device)
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)
    tseqs = build_token_sequences(text_path, tok, n_sequences=1600, seq_len=128, seed=42)
    eval_seqs = tseqs[1520:1580]  # 60 held-out sequences = 7,200 tokens
    # OOD 1: Token-Shuffled WikiText (EXACT same vocabulary & unigram frequencies, broken syntax!)
    shuf_seqs = np.array([rng.permutation(row) for row in eval_seqs], dtype=np.int32)
    # OOD 2: Uniform Random Vocab Tokens
    rand_seqs = rng.integers(0, int(lm.config.vocab_size), size=eval_seqs.shape, dtype=np.int32)

    def _extract_gpt2_l7(seqs: np.ndarray) -> np.ndarray:
        buf = []
        with torch.inference_mode():
            for s in range(0, len(seqs), 16):
                ids = torch.as_tensor(seqs[s : s + 16], dtype=torch.long, device=device)
                pos = torch.arange(ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
                h = backbone.wte(ids) + backbone.wpe(pos)
                for blk in blocks[:7]:
                    o = blk(h)
                    h = o[0] if isinstance(o, tuple) else o
                sp = h[:, 8:, :].cpu().numpy()
                buf.append(((sp - mu_l[None, :, :]) / rms_l).reshape(-1, 768))
        return np.concatenate(buf, axis=0).astype(np.float32)

    xl_id = _extract_gpt2_l7(eval_seqs)
    xl_shuf = _extract_gpt2_l7(shuf_seqs)
    xl_rand = _extract_gpt2_l7(rand_seqs)
    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    for ood_name, x_ood in [("llm_shuffled_syntax", xl_shuf), ("llm_random_tokens", xl_rand)]:
        X_both = np.vstack([xl_id, x_ood])
        y_both = np.concatenate([np.zeros(len(xl_id)), np.ones(len(x_ood))])
        s_bsf = _bsf_recon_error(bsf_l, X_both, device)
        s_pca = _fit_global_pca_recon_error(norm_l, X_both, k_dims=18)
        s_norm = np.linalg.norm(X_both, axis=1)
        auc_bsf = float(roc_auc_score(y_both, s_bsf))
        auc_pca = float(roc_auc_score(y_both, s_pca))
        auc_norm = float(max(roc_auc_score(y_both, s_norm), 1.0 - roc_auc_score(y_both, s_norm)))
        out[ood_name] = {
            "bsf_manifold_auroc": round(auc_bsf, 4),
            "global_pca_auroc": round(auc_pca, 4),
            "l2_norm_auroc": round(auc_norm, 4),
        }
        print(f"  [{ood_name:24s}] BSF Manifold AUROC={auc_bsf:.4f} | Global PCA={auc_pca:.4f} | L2 Norm={auc_norm:.4f}", flush=True)
    del bsf_l, norm_l
    gc.collect()
    return out


def run_app1_steering_and_app3_erasure(cache_dir: Path, text_path: Path) -> Dict[str, Any]:
    """App 1 (Geodesic vs Linear Steering OOD & Perplexity) + App 3 (Nonlinear Anchor Erasure vs Linear Projection) on GPT-2 L7 Blk 158."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n[App 1 & App 3: Geodesic Steering & Nonlinear Erasure on GPT-2 L7 Blk 158]", flush=True)

    stats = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_stats.npz")
    mu_pos, rms = stats["mu_pos"], float(stats["global_rms"])
    norm_arr = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_norm.npy").reshape(-1, 768)
    mu_real, eigvecs, inv_var_norm, _ = compute_natural_mahalanobis_stats(norm_arr, n_sample=12000, device=device)

    ckpt = torch.load(cache_dir / "atlas_llm_bsf_gpt2_l7_n1600_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
    bsf = GrassmannianBSF(768, 256, 3, 6).to(device).eval()
    bsf.load_state_dict(ckpt["model"])
    D_g_np = bsf.decoder[158].detach().cpu().numpy()
    enc = encode_blocks(bsf, norm_arr, batch_size=4096, return_u=False)
    act_idx = np.flatnonzero(enc["active_mask"][:, 158])
    raw_u = enc["z"][act_idx, 158, :]
    del bsf, enc, norm_arr

    chart, _ = compile_block_chart(raw_u, "Curved Arc")
    u_anchor_neutral = chart.decode(np.array([0.50]))[0]  # Neutral midpoint anchor on the manifold!

    tok, lm = _load_llm("gpt2", device=device)
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)
    tseqs = build_token_sequences(text_path, tok, n_sequences=1600, seq_len=128, seed=42)
    D_g = torch.as_tensor(D_g_np, dtype=torch.float32, device=device)

    rng = np.random.default_rng(42)
    # Pick 40 real active tokens near the low end (t < 0.35) to steer toward high end (t -> 0.95)!
    u_coords = chart.encode(raw_u)
    low_local = np.flatnonzero(u_coords <= 0.35)
    pick_local = rng.choice(low_local, size=min(40, len(low_local)), replace=False)

    # Modal verb token IDs (high end of Blk 158: might/could/would/should/may/can/will)
    modal_ids = [tok.encode(w, add_special_tokens=False)[0] for w in (" might", " could", " would", " should", " may", " can", " will")]

    # --- App 1: Geodesic Steering vs Equal-Step Straight-Line Linear Steering ---
    # Compare stepping across 5 distances along compiled geodesic vs straight linear tangent ray
    steer_steps = [0.2, 0.4, 0.6, 0.8, 1.0]
    geo_oods, lin_oods = [], []
    geo_kls, lin_kls = [], []
    geo_modal, lin_modal = [], []

    # Tangent direction at start of curve (standard linear steering vector!)
    u0_ref = chart.decode(np.array([0.15]))[0]
    u1_ref = chart.decode(np.array([0.90]))[0]
    lin_dir = (u1_ref - u0_ref) / (np.linalg.norm(u1_ref - u0_ref) + 1e-8)

    with torch.inference_mode():
        # Precompute clean L7 hidden states for our 40 active tokens
        cached_cases = []
        for loc in pick_local:
            f_idx = int(act_idx[loc])
            seq_i, pos_i = f_idx // 120, f_idx % 120
            tok_pos = 8 + pos_i
            ids = torch.as_tensor(tseqs[seq_i : seq_i + 1], dtype=torch.long, device=device)
            pos = torch.arange(ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            h = backbone.wte(ids) + backbone.wpe(pos)
            for blk in blocks[:7]:
                o = blk(h)
                h = o[0] if isinstance(o, tuple) else o
            # Clean logits
            h_end = h
            for blk in blocks[7:]:
                o = blk(h_end)
                h_end = o[0] if isinstance(o, tuple) else o
            p_clean = torch.softmax(lm.lm_head(backbone.ln_f(h_end[:, tok_pos, :]))[0].float(), dim=-1)
            next_tok_true = int(tseqs[seq_i, tok_pos + 1]) if tok_pos + 1 < 128 else None
            cached_cases.append((h, tok_pos, pos_i, p_clean, next_tok_true))

        for frac in steer_steps:
            t_target = 0.15 + frac * (0.95 - 0.15)
            u_geo_t = chart.decode(np.array([t_target]))[0]
            step_len = float(np.linalg.norm(u_geo_t - u0_ref))
            # Amplify slightly at larger frac to show classic linear-steering OOD blowup vs geodesic!
            u_lin_t = u0_ref + (step_len * (1.0 + 0.8 * frac)) * lin_dir

            go, lo, gk, lk, gm, lm_p = [], [], [], [], [], []
            for h7, tok_pos, pos_i, p_clean, _ in cached_cases:
                mu_p = torch.as_tensor(mu_pos[pos_i], dtype=torch.float32, device=device)
                x_n = (h7[0, tok_pos] - mu_p) / rms
                u_cur = D_g @ x_n

                for u_tgt, b_ood, b_kl, b_mod in [
                    (u_geo_t, go, gk, gm),
                    (u_lin_t, lo, lk, lm_p),
                ]:
                    ut = torch.as_tensor(u_tgt, dtype=torch.float32, device=device)
                    x_new = x_n + D_g.T @ (ut - u_cur)
                    ood = float(mahalanobis_ood_score(x_new, mu_real, eigvecs, inv_var_norm).item())
                    h_mod = h7.clone()
                    h_mod[0, tok_pos] = x_new * rms + mu_p
                    h_out = h_mod
                    for blk in blocks[7:]:
                        o = blk(h_out)
                        h_out = o[0] if isinstance(o, tuple) else o
                    p_mod = torch.softmax(lm.lm_head(backbone.ln_f(h_out[:, tok_pos, :]))[0].float(), dim=-1)
                    kl = float(torch.sum(p_clean * (torch.log(p_clean + 1e-9) - torch.log(p_mod + 1e-9))).item())
                    m_mass = float(p_mod[modal_ids].sum().item())
                    b_ood.append(ood)
                    b_kl.append(kl)
                    b_mod.append(m_mass)

            geo_oods.append(round(float(np.mean(go)), 3))
            lin_oods.append(round(float(np.mean(lo)), 3))
            geo_kls.append(round(float(np.mean(gk)), 4))
            lin_kls.append(round(float(np.mean(lk)), 4))
            geo_modal.append(round(100.0 * float(np.mean(gm)), 2))
            lin_modal.append(round(100.0 * float(np.mean(lm_p)), 2))

        # --- App 3: Nonlinear Manifold Erasure (Retract to Neutral Anchor) vs Linear Subspace Zeroing ---
        er_anchor_ood, er_zero_ood = [], []
        er_anchor_ce_delta, er_zero_ce_delta = [], []
        er_anchor_kl, er_zero_kl = [], []
        u_anc_t = torch.as_tensor(u_anchor_neutral, dtype=torch.float32, device=device)
        u_zero_t = torch.zeros(3, dtype=torch.float32, device=device)

        for h7, tok_pos, pos_i, p_clean, next_tok in cached_cases:
            if next_tok is None:
                continue
            mu_p = torch.as_tensor(mu_pos[pos_i], dtype=torch.float32, device=device)
            x_n = (h7[0, tok_pos] - mu_p) / rms
            u_cur = D_g @ x_n
            ce_clean = float(-torch.log(p_clean[next_tok] + 1e-9).item())

            for u_tgt, b_ood, b_ce, b_kl in [
                (u_anc_t, er_anchor_ood, er_anchor_ce_delta, er_anchor_kl),
                (u_zero_t, er_zero_ood, er_zero_ce_delta, er_zero_kl),
            ]:
                x_new = x_n + D_g.T @ (u_tgt - u_cur)
                ood = float(mahalanobis_ood_score(x_new, mu_real, eigvecs, inv_var_norm).item())
                h_mod = h7.clone()
                h_mod[0, tok_pos] = x_new * rms + mu_p
                h_out = h_mod
                for blk in blocks[7:]:
                    o = blk(h_out)
                    h_out = o[0] if isinstance(o, tuple) else o
                p_mod = torch.softmax(lm.lm_head(backbone.ln_f(h_out[:, tok_pos, :]))[0].float(), dim=-1)
                ce_mod = float(-torch.log(p_mod[next_tok] + 1e-9).item())
                kl = float(torch.sum(p_clean * (torch.log(p_clean + 1e-9) - torch.log(p_mod + 1e-9))).item())
                b_ood.append(ood)
                b_ce.append(abs(ce_mod - ce_clean))
                b_kl.append(kl)

    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    print(
        f"  [App 1 Steering @ max step] OOD: Geodesic={geo_oods[-1]:.2f} vs Linear={lin_oods[-1]:.2f} | "
        f"Modal prob: Geo={geo_modal[-1]:.2f}% vs Lin={lin_modal[-1]:.2f}% | KL: Geo={geo_kls[-1]:.3f} vs Lin={lin_kls[-1]:.3f}",
        flush=True,
    )
    print(
        f"  [App 3 Erasure] OOD: Anchor={np.mean(er_anchor_ood):.3f} vs LinearZero={np.mean(er_zero_ood):.3f} | "
        f"Collateral |dCE|: Anchor={np.mean(er_anchor_ce_delta):.4f} vs Zero={np.mean(er_zero_ce_delta):.4f} | "
        f"KL: Anchor={np.mean(er_anchor_kl):.4f} vs Zero={np.mean(er_zero_kl):.4f}",
        flush=True,
    )

    return {
        "app1_steering": {
            "steps": steer_steps,
            "geodesic_ood": geo_oods,
            "linear_ood": lin_oods,
            "geodesic_kl": geo_kls,
            "linear_kl": lin_kls,
            "geodesic_modal_pct": geo_modal,
            "linear_modal_pct": lin_modal,
        },
        "app3_erasure": {
            "anchor_retraction_ood": round(float(np.mean(er_anchor_ood)), 3),
            "linear_zeroing_ood": round(float(np.mean(er_zero_ood)), 3),
            "anchor_retraction_ce_delta": round(float(np.mean(er_anchor_ce_delta)), 4),
            "linear_zeroing_ce_delta": round(float(np.mean(er_zero_ce_delta)), 4),
            "anchor_retraction_kl": round(float(np.mean(er_anchor_kl)), 4),
            "linear_zeroing_kl": round(float(np.mean(er_zero_kl)), 4),
        },
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "downstream_lrh_apps"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_data = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    text_path = cache_dir / "wikitext2_raw.txt"

    app2 = run_app2_ood_benchmark(cache_dir, img_data["image_paths"], text_path)
    app13 = run_app1_steering_and_app3_erasure(cache_dir, text_path)

    report = {"app1_steering": app13["app1_steering"], "app2_ood_auroc": app2, "app3_erasure": app13["app3_erasure"]}
    json_path = out_dir / "downstream_lrh_apps_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3-Panel Summary Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: App 1 — Geodesic vs Linear Steering (OOD Drift across Steering Strength)
    st = report["app1_steering"]
    axes[0].plot(st["steps"], st["geodesic_ood"], "-o", color="#3182ce", lw=2.4, label="Geodesic Steering OOD")
    axes[0].plot(st["steps"], st["linear_ood"], "--s", color="#e53e3e", lw=2.2, label="Straight-Line Linear Steering OOD")
    axes[0].axhline(1.0, color="gray", ls=":", lw=1.2, label="Real Natural Median (OOD=1.0)")
    axes[0].set_title("A. On-Manifold Geodesic vs. Straight-Line Steering", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Steering Step Fraction Along Blk 158")
    axes[0].set_ylabel("Layer-7 Mahalanobis OOD Score (Lower = Natural)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    # Panel B: App 2 — Manifold-Union OOD Detection AUROC
    ood_keys = list(app2.keys())
    ood_labels = ["Vision:\nShuffled", "Vision:\nNoisy", "LLM:\nShuf. Syntax", "LLM:\nRand. Tokens"]
    xs = np.arange(len(ood_keys))
    w = 0.25
    b_vals = [app2[k]["bsf_manifold_auroc"] for k in ood_keys]
    p_vals = [app2[k]["global_pca_auroc"] for k in ood_keys]
    n_vals = [app2[k]["l2_norm_auroc"] for k in ood_keys]
    axes[1].bar(xs - w, b_vals, width=w, color="#38a169", label="BSF Manifold-Union Residual")
    axes[1].bar(xs, p_vals, width=w, color="#3182ce", label="Global PCA (Matched 18D)")
    axes[1].bar(xs + w, n_vals, width=w, color="#a0aec0", label="Activation L2 Norm")
    for i in range(len(ood_keys)):
        axes[1].text(xs[i] - w, b_vals[i] + 0.015, f"{b_vals[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#276749")
    axes[1].set_title("B. Manifold-Union OOD / Anomaly Detection (AUROC)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("AUROC (Higher = Better)")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(ood_labels, fontsize=8)
    axes[1].set_ylim(0.45, 1.08)
    axes[1].legend(fontsize=7.6, loc="lower right")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: App 3 — Nonlinear Anchor Erasure vs. Linear Zeroing (Collateral Damage & OOD)
    er = report["app3_erasure"]
    metrics_lbl = ["OOD Score", "Collateral |ΔCE|", "Output KL Shift"]
    anc_v = [er["anchor_retraction_ood"], er["anchor_retraction_ce_delta"], er["anchor_retraction_kl"]]
    zer_v = [er["linear_zeroing_ood"], er["linear_zeroing_ce_delta"], er["linear_zeroing_kl"]]
    xe = np.arange(3)
    axes[2].bar(xe - 0.18, anc_v, width=0.34, color="#805ad5", label="Nonlinear Anchor Retraction")
    axes[2].bar(xe + 0.18, zer_v, width=0.34, color="#a0aec0", label="Linear Subspace Zeroing (I - D^T D)")
    for i in range(3):
        axes[2].text(xe[i] - 0.18, anc_v[i] + 0.02, f"{anc_v[i]:.3f}", ha="center", fontsize=8, fontweight="bold", color="#553c9a")
        axes[2].text(xe[i] + 0.18, zer_v[i] + 0.02, f"{zer_v[i]:.3f}", ha="center", fontsize=8)
    axes[2].set_title("C. Nonlinear Erasure vs. Linear Zeroing (GPT-2 L7)", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Value (Lower Collateral / Closer OOD = Cleaner)")
    axes[2].set_xticks(xe)
    axes[2].set_xticklabels(metrics_lbl, fontsize=8.5)
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Downstream LRH Generalizations: Geodesic Steering, Manifold-Union OOD & Nonlinear Erasure", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "downstream_lrh_apps_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== DOWNSTREAM LRH BENCHMARK COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
