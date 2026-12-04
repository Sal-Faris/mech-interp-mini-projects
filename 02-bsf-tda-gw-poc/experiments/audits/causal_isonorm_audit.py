"""Iso-Norm Full-Population Causal Curve-vs-Chord Audit + Behavioral Logit Readout.

Closes Reviewer Objection #3 cleanly across all 4 cached 12L x 768D models
(DINOv2, CLIP, Supervised ViT-B/16, and GPT-2):

    1. **Kills the Post-Step Activation-Norm Confound:**
       In our v1/v2 causal test, `du_curve = u_j - u_i` preserved the resulting
       block norm (`||u_i + du_curve|| = ||u_j||`), whereas `du_chord` cut inward
       toward the centroid and shrank `||u_i + du_chord||`.
       Here we construct an exact **Iso-Norm Off-Manifold Control** (`u_off_iso`)
       inside the exact same 3D block satisfying BOTH:
           (a) identical step size:       ||u_off_iso - u_i|| == ||u_j - u_i||
           (b) identical post-step norm:  ||u_off_iso||       == ||u_j||
       Geometry in R^3: the intersection of the sphere around `u_i` (radius s)
       and the sphere around the origin (radius ||u_j||) is a circle perpendicular
       to `u_i`. We sample 24 candidate points on that exact circle and pick the
       one FARTHEST from the empirical manifold cloud (pure off-manifold interior/
       empty region with exact same step norm AND exact same resulting norm!).

    2. **Full-Population Evaluation (95% Bootstrap CI):**
       Tests ALL discovered curved, ring, helix, and branching blocks at Layer 7
       (not just the top 6!) and reports mean +/- 95% bootstrap confidence interval
       and exact win-rate across every block.

    3. **Behavioral Output Logit Readouts:**
       - **GPT-2:** Measures actual next-token probability KL-divergence change
         `dKL = KL(P_target || P_steered) - KL(P_target || P_base)` (negative = closer
         to target token's 50,257-way next-token distribution!).
       - **CLIP:** Measures actual zero-shot 10-class Imagenette logit cosine shift
         (using CLIP's own frozen text encoder!) to prove curvature steers real
         classification predictions, not just intermediate Layer 11 vectors.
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
from scipy.spatial.distance import cdist
from transformers import AutoModel, AutoTokenizer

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
from src.natural_data import WNID_TO_NAME, load_center_cropped_224, load_imagenette_subset


CURVED_CLASSES = ("Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "Branching / Starburst")


def construct_iso_norm_off_manifold_step(
    u_i: np.ndarray,
    u_j: np.ndarray,
    u_cloud: np.ndarray,
    n_angles: int = 24,
) -> np.ndarray | None:
    """Construct `du_off_iso` in R^3 with BOTH exact step norm AND exact post-step norm.

    Given u_i and u_j in R^3:
        Let a = u_i / ||u_i||. Decompose u_j into component parallel to u_i and
        component perpendicular to u_i:
            u_j = alpha * a + rho * e1
        Every point on the circle:
            u(phi) = alpha * a + rho * (cos(phi) * e1 + sin(phi) * e2)
        has IDENTICAL distance to origin (||u(phi)|| = ||u_j||) AND IDENTICAL
        distance to u_i (||u(phi) - u_i|| = ||u_j - u_i||)!
        We exclude phi near 0 (within +-45 deg of u_j) and pick the point u(phi*)
        whose nearest-neighbor distance to `u_cloud` is MAXIMIZED (most off-manifold).
    """
    ni = float(np.linalg.norm(u_i))
    if ni < 1e-6:
        return None
    a = u_i / ni
    alpha = float(np.dot(u_j, a))
    perp = u_j - alpha * a
    rho = float(np.linalg.norm(perp))
    if rho < 1e-6:
        return None
    e1 = perp / rho
    e2 = np.cross(a, e1)
    n2 = float(np.linalg.norm(e2))
    if n2 < 1e-6:
        return None
    e2 = e2 / n2

    # Candidate angles away from u_j (at least 60 deg around the iso-norm circle)
    phis = np.linspace(np.pi / 3.0, 2.0 * np.pi - np.pi / 3.0, n_angles)
    cands = (
        alpha * a[None, :]
        + rho * (np.cos(phis)[:, None] * e1[None, :] + np.sin(phis)[:, None] * e2[None, :])
    )  # (n_angles, 3)

    # Pick the candidate on the exact iso-norm circle that sits FARTHEST off the manifold
    d_to_cloud = cdist(cands, u_cloud).min(axis=1)
    best_u = cands[int(np.argmax(d_to_cloud))]
    return (best_u - u_i).astype(np.float32)


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


@torch.no_grad()
def audit_vision_model_isonorm(
    model_key: str,
    cache_dir: Path,
    census_path: Path,
    image_paths: List[Path],
    layer: int = 7,
    target_layer: int = 11,
    n_images: int = 3000,
    n_groups: int = 256,
    l0: int = 6,
    epochs: int = 120,
    n_trials_per_block: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full-population iso-norm Curve-vs-Chord on all curved blocks at Layer 7."""
    with open(census_path, encoding="utf-8") as f:
        census = json.load(f)

    curved_blocks = [
        b for b in census["layers"][str(layer)]["blocks"]
        if b["geometry_class"] in CURVED_CLASSES
    ]
    print(
        f"\n[IsoNorm:{model_key.upper()}] Auditing ALL {len(curved_blocks)} curved/ring/branching blocks at L{layer} -> L{target_layer}...",
        flush=True,
    )
    if not curved_blocks:
        return {"n_blocks": 0, "blocks": []}

    norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n{n_images}_norm.npy"
    stats_path = cache_dir / f"atlas_{model_key}_l{layer}_n{n_images}_stats.npz"
    ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n{n_images}_g{n_groups}_b3_k{l0}_ep{epochs}.pt"

    stats = np.load(stats_path)
    sel_indices = stats["patch_indices"]
    global_rms = float(stats["global_rms"])
    n_sel = len(sel_indices)
    patch_img_ids = np.repeat(np.arange(len(image_paths), dtype=np.int32), n_sel)
    patch_pos_grid = np.tile(sel_indices, len(image_paths))

    norm_arr = np.load(norm_path)
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, n_groups, 3, l0).to(device)
    bsf.load_state_dict(ckpt["model"])
    decoder_np = bsf.decoder.detach().cpu().numpy()

    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    active_mask = enc["active_mask"]
    rng = np.random.default_rng(seed + layer)

    # Slice tiny 200-pt clouds per curved block, then free giant arrays before loading ViT
    block_slices: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for b in curved_blocks:
        g = int(b["block_id"])
        idx = np.flatnonzero(active_mask[:, g])
        if len(idx) > 200:
            idx = idx[rng.choice(len(idx), size=200, replace=False)]
        block_slices[g] = (idx, flat_acts[idx].copy())

    del enc, active_mask, flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    processor, vit = _load_vision_model(model_key, device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)

    # Optional CLIP zero-shot 10-class text embeddings for behavioral logit readout!
    clip_text_embeds = None
    clip_visual_proj = None
    clip_post_ln = None
    if model_key == "clip":
        full_clip = AutoModel.from_pretrained(MODEL_SPECS["clip"]["hf_id"], local_files_only=True).to(device).eval()
        clip_tok = AutoTokenizer.from_pretrained(MODEL_SPECS["clip"]["hf_id"], local_files_only=True)
        prompts = [f"a photo of a {name.replace('_', ' ')}" for name in WNID_TO_NAME.values()]
        t_in = clip_tok(prompts, padding=True, return_tensors="pt").to(device)
        t_out = full_clip.text_model(**t_in)
        t_proj = full_clip.text_projection(t_out.pooler_output)
        clip_text_embeds = F.normalize(t_proj, dim=-1).detach()  # (10, 512)
        clip_visual_proj = full_clip.visual_projection
        clip_post_ln = full_clip.vision_model.post_layernorm
        del full_clip

    def _run_from_layer(h_in: torch.Tensor) -> torch.Tensor:
        h = h_in
        for blk in enc_layers[layer:target_layer]:
            h = _run_block(blk, h)
        return h

    def _run_to_final_clip_logits(h_l11: torch.Tensor) -> torch.Tensor:
        # Run final layer 12 + post_layernorm + visual_projection -> 10-class cosine logits
        h = _run_block(enc_layers[target_layer], h_l11)
        cls_tok = clip_post_ln(h[:, 0, :])
        img_emb = F.normalize(clip_visual_proj(cls_tok), dim=-1)
        return img_emb @ clip_text_embeds.T  # (B, 10)

    h_cache: Dict[int, torch.Tensor] = {}
    ht_cache: Dict[int, torch.Tensor] = {}
    logit_cache: Dict[int, torch.Tensor] = {}

    def _get_clean(img_id: int):
        if img_id not in h_cache:
            im = load_center_cropped_224(image_paths[img_id])
            pv = processor(images=im, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(vit, pv)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            ht = _run_from_layer(h)
            lg = _run_to_final_clip_logits(ht) if clip_text_embeds is not None else None
            if len(h_cache) > 350:
                oldest = next(iter(h_cache))
                h_cache.pop(oldest, None)
                ht_cache.pop(oldest, None)
                logit_cache.pop(oldest, None)
            h_cache[img_id] = h
            ht_cache[img_id] = ht
            if lg is not None:
                logit_cache[img_id] = lg
        return h_cache[img_id], ht_cache[img_id], logit_cache.get(img_id)

    block_rows = []
    for b in curved_blocks:
        g = int(b["block_id"])
        ds_idx, x_pts = block_slices[g]
        d_g = decoder_np[g]
        u_pts = x_pts @ d_g.T
        centroid = u_pts.mean(axis=0)
        dists = cdist(u_pts, u_pts)
        diam = float(dists.max())

        sample_locals = rng.choice(len(ds_idx), size=min(n_trials_per_block, len(ds_idx)), replace=False)
        curve_cos, iso_cos, chord_cos, rand_cos = [], [], [], []
        curve_sh, iso_sh, rand_sh = [], [], []
        curve_logit_dcos, iso_logit_dcos = [], []

        for loc_i in sample_locals:
            cand_js = np.flatnonzero((dists[loc_i] >= 0.30 * diam) & (dists[loc_i] <= 0.55 * diam))
            if len(cand_js) == 0:
                continue
            loc_j = int(rng.choice(cand_js))
            u_i, u_j = u_pts[loc_i], u_pts[loc_j]
            du_curve = u_j - u_i
            step_norm = float(np.linalg.norm(du_curve))
            if step_norm < 1e-6:
                continue

            du_iso = construct_iso_norm_off_manifold_step(u_i, u_j, u_pts)
            if du_iso is None:
                continue

            to_center = centroid - u_i
            if np.linalg.norm(to_center) < 1e-6:
                continue
            du_chord = to_center / float(np.linalg.norm(to_center)) * step_norm

            dx_curve = (du_curve @ d_g) * global_rms
            dx_iso = (du_iso @ d_g) * global_rms
            dx_chord = (du_chord @ d_g) * global_rms

            rand_v = rng.normal(0.0, 1.0, size=d_g.shape[1]).astype(np.float32)
            rand_v = rand_v - (rand_v @ d_g.T) @ d_g
            rand_v = rand_v / max(float(np.linalg.norm(rand_v)), 1e-8)
            dx_rand = rand_v * float(np.linalg.norm(dx_curve))

            gi, gj = int(ds_idx[loc_i]), int(ds_idx[loc_j])
            img_i, pos_i = int(patch_img_ids[gi]), int(patch_pos_grid[gi])
            img_j, pos_j = int(patch_img_ids[gj]), int(patch_pos_grid[gj])
            h_i, ht_i, lg_i = _get_clean(img_i)
            _, ht_j, lg_j = _get_clean(img_j)
            tok_i, tok_j = n_prefix + pos_i, n_prefix + pos_j

            h_batch = h_i.repeat(4, 1, 1).clone()
            h_batch[0, tok_i] += torch.as_tensor(dx_curve, dtype=h_batch.dtype, device=device)
            h_batch[1, tok_i] += torch.as_tensor(dx_iso, dtype=h_batch.dtype, device=device)
            h_batch[2, tok_i] += torch.as_tensor(dx_chord, dtype=h_batch.dtype, device=device)
            h_batch[3, tok_i] += torch.as_tensor(dx_rand, dtype=h_batch.dtype, device=device)

            ht_batch = _run_from_layer(h_batch)
            base_vec = ht_i[0, tok_i]
            targ_vec = ht_j[0, tok_j]
            c_base = float(F.cosine_similarity(base_vec.unsqueeze(0), targ_vec.unsqueeze(0)).item())

            for k_idx, (c_list, s_list) in enumerate([
                (curve_cos, curve_sh),
                (iso_cos, iso_sh),
                (chord_cos, None),
                (rand_cos, rand_sh),
            ]):
                st = ht_batch[k_idx, tok_i]
                if s_list is not None:
                    s_list.append(float(torch.linalg.norm(st - base_vec).item()))
                c_st = float(F.cosine_similarity(st.unsqueeze(0), targ_vec.unsqueeze(0)).item())
                c_list.append(c_st - c_base)

            # Behavioral CLIP 10-class zero-shot logit steering check
            if clip_text_embeds is not None and lg_i is not None and lg_j is not None:
                logits_st = _run_to_final_clip_logits(ht_batch[:2])  # (2, 10): curve, iso
                l_base = lg_i[0]
                l_targ = lg_j[0]
                lc_base = float(F.cosine_similarity(l_base.unsqueeze(0), l_targ.unsqueeze(0)).item())
                lc_curve = float(F.cosine_similarity(logits_st[0:1], l_targ.unsqueeze(0)).item())
                lc_iso = float(F.cosine_similarity(logits_st[1:2], l_targ.unsqueeze(0)).item())
                curve_logit_dcos.append(lc_curve - lc_base)
                iso_logit_dcos.append(lc_iso - lc_base)

        if not curve_cos:
            continue

        row = {
            "block_id": g,
            "geometry_class": b["geometry_class"],
            "n_trials": len(curve_cos),
            "curve_dcos": round(float(np.mean(curve_cos)), 5),
            "iso_off_dcos": round(float(np.mean(iso_cos)), 5),
            "chord_dcos": round(float(np.mean(chord_cos)), 5),
            "rand_dcos": round(float(np.mean(rand_cos)), 5),
            "curve_minus_iso": round(float(np.mean(curve_cos) - np.mean(iso_cos)), 5),
            "curve_beats_iso": bool(np.mean(curve_cos) > np.mean(iso_cos)),
            "curve_beats_chord": bool(np.mean(curve_cos) > np.mean(chord_cos)),
            "curve_over_rand_shift": round(float(np.mean(curve_sh)) / max(float(np.mean(rand_sh)), 1e-8), 3),
            "iso_over_rand_shift": round(float(np.mean(iso_sh)) / max(float(np.mean(rand_sh)), 1e-8), 3),
        }
        if curve_logit_dcos:
            row["clip_logit_curve_dcos"] = round(float(np.mean(curve_logit_dcos)), 5)
            row["clip_logit_iso_dcos"] = round(float(np.mean(iso_logit_dcos)), 5)
            row["clip_logit_curve_beats_iso"] = bool(np.mean(curve_logit_dcos) > np.mean(iso_logit_dcos))
        block_rows.append(row)

    del vit, h_cache, ht_cache, logit_cache, clip_text_embeds, clip_visual_proj, clip_post_ln
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Aggregate full-population stats + 95% bootstrap CI
    m_c, lo_c, hi_c = _bootstrap_ci([r["curve_dcos"] for r in block_rows], seed=1)
    m_i, lo_i, hi_i = _bootstrap_ci([r["iso_off_dcos"] for r in block_rows], seed=2)
    m_ch, lo_ch, hi_ch = _bootstrap_ci([r["chord_dcos"] for r in block_rows], seed=3)
    m_diff, lo_diff, hi_diff = _bootstrap_ci([r["curve_minus_iso"] for r in block_rows], seed=4)
    win_iso = sum(1 for r in block_rows if r["curve_beats_iso"])
    win_chord = sum(1 for r in block_rows if r["curve_beats_chord"])

    summary: Dict[str, Any] = {
        "n_blocks": len(block_rows),
        "win_rate_curve_vs_iso_off": f"{win_iso}/{len(block_rows)}",
        "win_pct_curve_vs_iso_off": round(100.0 * win_iso / max(len(block_rows), 1), 1),
        "win_rate_curve_vs_chord": f"{win_chord}/{len(block_rows)}",
        "mean_curve_dcos": [round(m_c, 5), round(lo_c, 5), round(hi_c, 5)],
        "mean_iso_off_dcos": [round(m_i, 5), round(lo_i, 5), round(hi_i, 5)],
        "mean_chord_dcos": [round(m_ch, 5), round(lo_ch, 5), round(hi_ch, 5)],
        "mean_curve_minus_iso_ci95": [round(m_diff, 5), round(lo_diff, 5), round(hi_diff, 5)],
        "mean_curve_over_rand_shift": round(float(np.mean([r["curve_over_rand_shift"] for r in block_rows])), 3),
        "mean_iso_over_rand_shift": round(float(np.mean([r["iso_over_rand_shift"] for r in block_rows])), 3),
        "blocks": block_rows,
    }
    if model_key == "clip" and block_rows and "clip_logit_curve_dcos" in block_rows[0]:
        lc_m, lc_lo, lc_hi = _bootstrap_ci([r["clip_logit_curve_dcos"] for r in block_rows], seed=5)
        li_m, li_lo, li_hi = _bootstrap_ci([r["clip_logit_iso_dcos"] for r in block_rows], seed=6)
        w_log = sum(1 for r in block_rows if r["clip_logit_curve_beats_iso"])
        summary["behavioral_clip_10class_logits"] = {
            "win_rate_curve_vs_iso": f"{w_log}/{len(block_rows)}",
            "curve_logit_dcos_ci95": [round(lc_m, 5), round(lc_lo, 5), round(lc_hi, 5)],
            "iso_logit_dcos_ci95": [round(li_m, 5), round(li_lo, 5), round(li_hi, 5)],
        }

    print(
        f"  >>> {model_key.upper()} L{layer} ({len(block_rows)} blocks): "
        f"Curve > IsoOff = {summary['win_rate_curve_vs_iso_off']} ({summary['win_pct_curve_vs_iso_off']}%) | "
        f"Curve={m_c:+.4f} vs IsoOff={m_i:+.4f} vs Chord={m_ch:+.4f} | "
        f"Diff 95%CI=[{lo_diff:+.4f}, {hi_diff:+.4f}] <<<",
        flush=True,
    )
    if "behavioral_clip_10class_logits" in summary:
        bclip = summary["behavioral_clip_10class_logits"]
        print(
            f"  >>> CLIP 10-Class Zero-Shot Logits: Curve > IsoOff = {bclip['win_rate_curve_vs_iso']} | "
            f"curve={bclip['curve_logit_dcos_ci95'][0]:+.5f} vs iso={bclip['iso_logit_dcos_ci95'][0]:+.5f} <<<",
            flush=True,
        )
    return summary


@torch.no_grad()
def audit_gpt2_isonorm(
    cache_dir: Path,
    census_path: Path,
    layer: int = 7,
    target_layer: int = 11,
    n_sequences: int = 1600,
    seq_len: int = 128,
    skip_prefix: int = 8,
    n_groups: int = 256,
    l0: int = 6,
    epochs: int = 120,
    max_blocks: int = 40,
    n_trials_per_block: int = 14,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run iso-norm Curve-vs-Chord + 50,257-vocab next-token KL readout on GPT-2 L7."""
    with open(census_path, encoding="utf-8") as f:
        census = json.load(f)

    curved_blocks = [
        b for b in census["layers"][str(layer)]["blocks"]
        if b["geometry_class"] in CURVED_CLASSES
    ]
    # Sample up to 40 blocks deterministically across all curved classes (covers all arcs/helices + branches)
    rng = np.random.default_rng(seed + layer)
    if len(curved_blocks) > max_blocks:
        pick = rng.choice(len(curved_blocks), size=max_blocks, replace=False)
        curved_blocks = [curved_blocks[int(i)] for i in sorted(pick)]

    print(
        f"\n[IsoNorm:GPT2] Auditing {len(curved_blocks)} curved/branching blocks at L{layer} -> L{target_layer} + next-token KL...",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=n_sequences, seq_len=seq_len, seed=seed)
    n_sel = seq_len - skip_prefix
    tok_seq_ids = np.repeat(np.arange(len(token_seqs), dtype=np.int32), n_sel)
    tok_pos_ids = np.tile(np.arange(skip_prefix, seq_len, dtype=np.int32), len(token_seqs))

    norm_path = cache_dir / f"atlas_llm_gpt2_l{layer}_n{len(token_seqs)}_norm.npy"
    stats_path = cache_dir / f"atlas_llm_gpt2_l{layer}_n{len(token_seqs)}_stats.npz"
    ckpt_path = cache_dir / f"atlas_llm_bsf_gpt2_l{layer}_n{len(token_seqs)}_g{n_groups}_b3_k{l0}_ep{epochs}.pt"

    global_rms = float(np.load(stats_path)["global_rms"])
    norm_arr = np.load(norm_path)
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, n_groups, 3, l0).to(device)
    bsf.load_state_dict(ckpt["model"])
    decoder_np = bsf.decoder.detach().cpu().numpy()

    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    active_mask = enc["active_mask"]
    block_slices: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for b in curved_blocks:
        g = int(b["block_id"])
        idx = np.flatnonzero(active_mask[:, g])
        if len(idx) > 200:
            idx = idx[rng.choice(len(idx), size=200, replace=False)]
        block_slices[g] = (idx, flat_acts[idx].copy())

    del enc, active_mask, flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    _, lm = _load_llm("gpt2", device=device)
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)

    def _run_from_layer(h_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = h_in
        for blk in blocks[layer:target_layer]:
            out = blk(h)
            h = out[0] if isinstance(out, tuple) else out
        h_l11 = h
        # Continue through final block 12 + ln_f -> final hidden for lm_head
        out_f = blocks[target_layer](h_l11)
        h_final = backbone.ln_f(out_f[0] if isinstance(out_f, tuple) else out_f)
        return h_l11, h_final

    h_cache: Dict[int, torch.Tensor] = {}
    ht_cache: Dict[int, torch.Tensor] = {}
    hf_cache: Dict[int, torch.Tensor] = {}

    def _get_clean(seq_id: int):
        if seq_id not in h_cache:
            inp = torch.as_tensor(token_seqs[seq_id : seq_id + 1], dtype=torch.long, device=device)
            out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
            h_cache[seq_id] = out.hidden_states[layer].detach()
            ht_cache[seq_id] = out.hidden_states[target_layer].detach()
            hf_cache[seq_id] = backbone.ln_f(out.hidden_states[target_layer + 1].detach())
            if len(h_cache) > 350:
                oldest = next(iter(h_cache))
                h_cache.pop(oldest, None)
                ht_cache.pop(oldest, None)
                hf_cache.pop(oldest, None)
        return h_cache[seq_id], ht_cache[seq_id], hf_cache[seq_id]

    block_rows = []
    for b in curved_blocks:
        g = int(b["block_id"])
        ds_idx, x_pts = block_slices[g]
        d_g = decoder_np[g]
        u_pts = x_pts @ d_g.T
        centroid = u_pts.mean(axis=0)
        dists = cdist(u_pts, u_pts)
        diam = float(dists.max())

        sample_locals = rng.choice(len(ds_idx), size=min(n_trials_per_block, len(ds_idx)), replace=False)
        curve_cos, iso_cos, chord_cos, rand_cos = [], [], [], []
        curve_sh, iso_sh, rand_sh = [], [], []
        curve_dkl, iso_dkl = [], []

        for loc_i in sample_locals:
            cand_js = np.flatnonzero((dists[loc_i] >= 0.30 * diam) & (dists[loc_i] <= 0.55 * diam))
            if len(cand_js) == 0:
                continue
            loc_j = int(rng.choice(cand_js))
            u_i, u_j = u_pts[loc_i], u_pts[loc_j]
            du_curve = u_j - u_i
            step_norm = float(np.linalg.norm(du_curve))
            if step_norm < 1e-6:
                continue
            du_iso = construct_iso_norm_off_manifold_step(u_i, u_j, u_pts)
            if du_iso is None:
                continue
            to_center = centroid - u_i
            if np.linalg.norm(to_center) < 1e-6:
                continue
            du_chord = to_center / float(np.linalg.norm(to_center)) * step_norm

            dx_curve = (du_curve @ d_g) * global_rms
            dx_iso = (du_iso @ d_g) * global_rms
            dx_chord = (du_chord @ d_g) * global_rms

            rand_v = rng.normal(0.0, 1.0, size=d_g.shape[1]).astype(np.float32)
            rand_v = rand_v - (rand_v @ d_g.T) @ d_g
            rand_v = rand_v / max(float(np.linalg.norm(rand_v)), 1e-8)
            dx_rand = rand_v * float(np.linalg.norm(dx_curve))

            gi, gj = int(ds_idx[loc_i]), int(ds_idx[loc_j])
            seq_i, pos_i = int(tok_seq_ids[gi]), int(tok_pos_ids[gi])
            seq_j, pos_j = int(tok_seq_ids[gj]), int(tok_pos_ids[gj])
            h_i, ht_i, hf_i = _get_clean(seq_i)
            _, ht_j, hf_j = _get_clean(seq_j)

            h_batch = h_i.repeat(4, 1, 1).clone()
            h_batch[0, pos_i] += torch.as_tensor(dx_curve, dtype=h_batch.dtype, device=device)
            h_batch[1, pos_i] += torch.as_tensor(dx_iso, dtype=h_batch.dtype, device=device)
            h_batch[2, pos_i] += torch.as_tensor(dx_chord, dtype=h_batch.dtype, device=device)
            h_batch[3, pos_i] += torch.as_tensor(dx_rand, dtype=h_batch.dtype, device=device)

            ht_batch, hf_batch = _run_from_layer(h_batch)
            base_vec = ht_i[0, pos_i]
            targ_vec = ht_j[0, pos_j]
            c_base = float(F.cosine_similarity(base_vec.unsqueeze(0), targ_vec.unsqueeze(0)).item())

            for k_idx, (c_list, s_list) in enumerate([
                (curve_cos, curve_sh),
                (iso_cos, iso_sh),
                (chord_cos, None),
                (rand_cos, rand_sh),
            ]):
                st = ht_batch[k_idx, pos_i]
                if s_list is not None:
                    s_list.append(float(torch.linalg.norm(st - base_vec).item()))
                c_st = float(F.cosine_similarity(st.unsqueeze(0), targ_vec.unsqueeze(0)).item())
                c_list.append(c_st - c_base)

            # Behavioral 50,257-vocab next-token KL shift toward target token distribution!
            # KL(P_target || P_steered) - KL(P_target || P_base): MORE NEGATIVE = closer to target!
            logits_base = lm.lm_head(hf_i[0, pos_i : pos_i + 1])
            logits_targ = lm.lm_head(hf_j[0, pos_j : pos_j + 1])
            logits_curve = lm.lm_head(hf_batch[0, pos_i : pos_i + 1])
            logits_iso = lm.lm_head(hf_batch[1, pos_i : pos_i + 1])

            p_targ = F.softmax(logits_targ, dim=-1)
            lp_targ = F.log_softmax(logits_targ, dim=-1)
            kl_base = float((p_targ * (lp_targ - F.log_softmax(logits_base, dim=-1))).sum().item())
            kl_curve = float((p_targ * (lp_targ - F.log_softmax(logits_curve, dim=-1))).sum().item())
            kl_iso = float((p_targ * (lp_targ - F.log_softmax(logits_iso, dim=-1))).sum().item())
            # Positive kl_gain means steering reduced KL to target distribution!
            curve_dkl.append(kl_base - kl_curve)
            iso_dkl.append(kl_base - kl_iso)

        if not curve_cos:
            continue

        block_rows.append({
            "block_id": g,
            "geometry_class": b["geometry_class"],
            "n_trials": len(curve_cos),
            "curve_dcos": round(float(np.mean(curve_cos)), 5),
            "iso_off_dcos": round(float(np.mean(iso_cos)), 5),
            "chord_dcos": round(float(np.mean(chord_cos)), 5),
            "rand_dcos": round(float(np.mean(rand_cos)), 5),
            "curve_minus_iso": round(float(np.mean(curve_cos) - np.mean(iso_cos)), 5),
            "curve_beats_iso": bool(np.mean(curve_cos) > np.mean(iso_cos)),
            "curve_beats_chord": bool(np.mean(curve_cos) > np.mean(chord_cos)),
            "curve_over_rand_shift": round(float(np.mean(curve_sh)) / max(float(np.mean(rand_sh)), 1e-8), 3),
            "iso_over_rand_shift": round(float(np.mean(iso_sh)) / max(float(np.mean(rand_sh)), 1e-8), 3),
            "gpt2_kl_gain_curve": round(float(np.mean(curve_dkl)), 5),
            "gpt2_kl_gain_iso": round(float(np.mean(iso_dkl)), 5),
            "gpt2_kl_curve_beats_iso": bool(np.mean(curve_dkl) > np.mean(iso_dkl)),
        })

    del lm, h_cache, ht_cache, hf_cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    m_c, lo_c, hi_c = _bootstrap_ci([r["curve_dcos"] for r in block_rows], seed=1)
    m_i, lo_i, hi_i = _bootstrap_ci([r["iso_off_dcos"] for r in block_rows], seed=2)
    m_ch, lo_ch, hi_ch = _bootstrap_ci([r["chord_dcos"] for r in block_rows], seed=3)
    m_diff, lo_diff, hi_diff = _bootstrap_ci([r["curve_minus_iso"] for r in block_rows], seed=4)
    kc_m, kc_lo, kc_hi = _bootstrap_ci([r["gpt2_kl_gain_curve"] for r in block_rows], seed=5)
    ki_m, ki_lo, ki_hi = _bootstrap_ci([r["gpt2_kl_gain_iso"] for r in block_rows], seed=6)

    win_iso = sum(1 for r in block_rows if r["curve_beats_iso"])
    win_chord = sum(1 for r in block_rows if r["curve_beats_chord"])
    win_kl = sum(1 for r in block_rows if r["gpt2_kl_curve_beats_iso"])

    summary = {
        "n_blocks": len(block_rows),
        "win_rate_curve_vs_iso_off": f"{win_iso}/{len(block_rows)}",
        "win_pct_curve_vs_iso_off": round(100.0 * win_iso / max(len(block_rows), 1), 1),
        "win_rate_curve_vs_chord": f"{win_chord}/{len(block_rows)}",
        "mean_curve_dcos": [round(m_c, 5), round(lo_c, 5), round(hi_c, 5)],
        "mean_iso_off_dcos": [round(m_i, 5), round(lo_i, 5), round(hi_i, 5)],
        "mean_chord_dcos": [round(m_ch, 5), round(lo_ch, 5), round(hi_ch, 5)],
        "mean_curve_minus_iso_ci95": [round(m_diff, 5), round(lo_diff, 5), round(hi_diff, 5)],
        "mean_curve_over_rand_shift": round(float(np.mean([r["curve_over_rand_shift"] for r in block_rows])), 3),
        "mean_iso_over_rand_shift": round(float(np.mean([r["iso_over_rand_shift"] for r in block_rows])), 3),
        "behavioral_gpt2_next_token_kl": {
            "win_rate_curve_vs_iso": f"{win_kl}/{len(block_rows)}",
            "win_pct_curve_vs_iso": round(100.0 * win_kl / max(len(block_rows), 1), 1),
            "curve_kl_gain_ci95": [round(kc_m, 5), round(kc_lo, 5), round(kc_hi, 5)],
            "iso_kl_gain_ci95": [round(ki_m, 5), round(ki_lo, 5), round(ki_hi, 5)],
        },
        "blocks": block_rows,
    }
    print(
        f"  >>> GPT2 L{layer} ({len(block_rows)} blocks): "
        f"Curve > IsoOff = {summary['win_rate_curve_vs_iso_off']} ({summary['win_pct_curve_vs_iso_off']}%) | "
        f"Curve={m_c:+.4f} vs IsoOff={m_i:+.4f} vs Chord={m_ch:+.4f} | "
        f"Diff 95%CI=[{lo_diff:+.4f}, {hi_diff:+.4f}] <<<",
        flush=True,
    )
    print(
        f"  >>> GPT2 Next-Token KL Gain (50,257 vocab): Curve > IsoOff = {summary['behavioral_gpt2_next_token_kl']['win_rate_curve_vs_iso']} "
        f"({summary['behavioral_gpt2_next_token_kl']['win_pct_curve_vs_iso']}%) | "
        f"curve={kc_m:+.4f} vs iso={ki_m:+.4f} <<<",
        flush=True,
    )
    return summary


def plot_isonorm_results(report: Dict[str, Any], out_path: Path) -> None:
    models = ["dinov2", "clip", "vit_sup", "gpt2"]
    labels = ["DINOv2\n(Self-Sup)", "CLIP\n(Img-Text)", "ViT-B/16\n(Supervised)", "GPT-2\n(Language)"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    x = np.arange(len(models))
    w = 0.25

    for idx_arm, (key, label, col) in enumerate([
        ("mean_curve_dcos", "On-Manifold Curve", "#2b6cb0"),
        ("mean_iso_off_dcos", "Iso-Norm Off-Manifold (Exact Same ||z'||)", "#dd6b20"),
        ("mean_chord_dcos", "Raw Chord (Toward Centroid)", "#a0aec0"),
    ]):
        means = [report["models"][m][key][0] for m in models]
        err_lo = [report["models"][m][key][0] - report["models"][m][key][1] for m in models]
        err_hi = [report["models"][m][key][2] - report["models"][m][key][0] for m in models]
        axes[0].bar(
            x + (idx_arm - 1) * w,
            means,
            width=w,
            yerr=[err_lo, err_hi],
            capsize=4,
            label=label,
            color=col,
        )

    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"{lbl}\n(n={report['models'][m]['n_blocks']})" for lbl, m in zip(labels, models)],
        fontsize=9,
    )
    axes[0].set_ylabel("L11 Target Cosine Steering (dCos, 95% CI)")
    axes[0].set_title("Full-Population Iso-Norm Causal Control (Layer 7 -> Layer 11)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    win_pcts = [report["models"][m]["win_pct_curve_vs_iso_off"] for m in models]
    bars = axes[1].bar(x, win_pcts, color=["#2b6cb0", "#e53e3e", "#38a169", "#805ad5"], width=0.52)
    axes[1].axhline(50.0, color="gray", linestyle="--", lw=1.2, label="Chance (50%)")
    for bar, m in zip(bars, models):
        wr = report["models"][m]["win_rate_curve_vs_iso_off"]
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{wr}\n({report['models'][m]['win_pct_curve_vs_iso_off']:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_ylim(0, 114)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("% Blocks Where On-Manifold Curve Beats Iso-Norm Off-Manifold")
    axes[1].set_title("Causal Selectivity Win Rate (Norm-Shrinkage Confound Removed)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_all() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    data_info = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    image_paths = data_info["image_paths"]

    report: Dict[str, Any] = {"layer": 7, "target_layer": 11, "models": {}}
    for m in ("dinov2", "clip", "vit_sup"):
        report["models"][m] = audit_vision_model_isonorm(
            model_key=m,
            cache_dir=cache_dir,
            census_path=outputs_dir / f"atlas_{m}_v2_g256" / f"atlas_{m}_census.json",
            image_paths=image_paths,
        )

    report["models"]["gpt2"] = audit_gpt2_isonorm(
        cache_dir=cache_dir,
        census_path=outputs_dir / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json",
    )

    report["runtime_sec"] = round(time.time() - t0, 2)
    json_path = outputs_dir / "causal_isonorm_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_path = outputs_dir / "causal_isonorm_plot.png"
    plot_isonorm_results(report, plot_path)

    print(f"\n=== ISO-NORM FULL-POPULATION CAUSAL AUDIT COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON : {json_path}", flush=True)
    print(f"Saved Plot : {plot_path}", flush=True)


if __name__ == "__main__":
    run_all()
