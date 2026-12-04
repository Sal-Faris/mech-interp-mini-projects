"""Manifold Birth & Lifecycle Audit — Testing the "Impossible in 1 Block" Opcode Rules.

Directly tests the theoretical birth & fate rules from `docs/RESEARCH_ROADMAP.md` Section 1
across Vision (`DINOv2`, `CLIP`) and Language (`GPT-2`) at Layers 3 and 7:

    Every transformer block updates the residual stream additively:
        h_L = h_{L-1} + Delta_Attn_L + Delta_MLP_L

    Projecting all terms rigidly into a discovered nonlinear manifold subspace D_g
    (3 x 768, orthonormal) gives exact zero-assumption linear decomposition:
        u_L = u_{L-1} + du_Attn_L + du_MLP_L

    We test three mechanistic predictions across ALL discovered Rings, Curved Arcs,
    2D Sheets, and Packed Linear controls:
    1. **Exact Covariance Variance Share (Full 3D vs. Spine PC1 vs. Bend PC2+PC3):**
       `share(term) = cov(term, u_L) / var(u_L)` (sums identically to 1.000!).
       Separates **Linear Spine (`PC1`)** from **Curvature / Bend (`PC2+PC3`)** to test
       whether **MLP token-local folding** dominates bend creation on 1D Curves (`Rings`/`Arcs`)
       while **Attention OV** contributes more heavily to **2D Sheets** (cross-token blending).
    2. **Geodesic Stretch Creation Across Sub-Steps (`u_{L-1}` -> `u_mid` -> `u_L`):**
       Measures exact geodesic stretch change contributed by Attention (`stretch(u_mid) - stretch(u_{L-1})`)
       vs. MLP (`stretch(u_L) - stretch(u_mid)`).
    3. **Downstream Block L+1 Fate (Cancel / Straighten vs. Read-Only Bypass vs. Amplify):**
       Projects Block `L+1`'s Attention & MLP updates onto the SAME subspace `D_g` and
       measures exact bend-axis reinforcement/cancellation `cov(u_L_bend, du_MLP_{L+1}_bend) / var(u_L_bend)`.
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
from scipy.stats import mannwhitneyu
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from run_llm_atlas import build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.geom_scanner import compute_geodesic_stretch
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import farthest_point_subsample


CURVE_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc"}
SHEET_CLASSES = {"2D Sheet / Disk"}


def _load_bsf_and_blocks(root: Path, model: str, layer: int) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]], GrassmannianBSF]:
    census_path = root / "outputs" / "atlases" / f"atlas_{model}_v2_g256" / f"atlas_{model}_census.json"
    census = json.loads(census_path.read_text(encoding="utf-8"))
    blocks = {int(b["block_id"]): b for b in census["layers"][str(layer)]["blocks"]}

    if model == "gpt2":
        ckpt_path = root / "outputs" / "cache" / f"atlas_llm_bsf_gpt2_l{layer}_n1600_g256_b3_k6_ep120.pt"
    else:
        ckpt_path = root / "outputs" / "cache" / f"atlas_bsf_{model}_l{layer}_n3000_g256_b3_k6_ep120.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(d_in=768, n_groups=256, group_size=3, l0=6)
    bsf.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["model"])
    bsf.eval()
    D = bsf.decoder.detach().cpu().numpy().astype(np.float32)
    return D, blocks, bsf


def _extract_vision_decomp(
    model_key: str,
    target_layers: List[int],
    cache_dir: Path,
    device: str,
    n_images: int = 320,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Extract exact h_{L-1}, d_attn_L, d_mlp_L, h_L, d_attn_{L+1}, d_mlp_{L+1} for vision models."""
    img_data = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
    img_paths = img_data["image_paths"][:n_images]
    sel_indices = _select_patch_indices(int(MODEL_SPECS[model_key]["grid_size"]), all_patches=False)

    processor, vit = _load_vision_model(model_key, device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    max_L = max(target_layers) + 1

    # Register hooks on Attn-output and MLP-output for blocks 1..max_L
    captured: Dict[Tuple[int, str], torch.Tensor] = {}
    handles = []
    for L_idx in range(1, max_L + 1):
        blk = enc_layers[L_idx - 1]
        if model_key == "dinov2":
            m_attn, m_mlp = blk.layer_scale1, blk.layer_scale2
        else:  # clip
            m_attn, m_mlp = blk.self_attn, blk.mlp

        def _make_hook(layer_num: int, tag: str):
            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[(layer_num, tag)] = t.detach()
            return _hook

        handles.append(m_attn.register_forward_hook(_make_hook(L_idx, "attn")))
        handles.append(m_mlp.register_forward_hook(_make_hook(L_idx, "mlp")))

    buf: Dict[int, Dict[str, List[np.ndarray]]] = {
        L: {k: [] for k in ("h_prev", "d_attn", "d_mlp", "h_cur", "d_attn_next", "d_mlp_next")}
        for L in target_layers
    }
    max_recon_err = 0.0

    with torch.inference_mode():
        for start in range(0, len(img_paths), 32):
            batch_imgs = [load_center_cropped_224(p) for p in img_paths[start : start + 32]]
            pv = processor(images=batch_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(vit, pv)
            h_hist: Dict[int, torch.Tensor] = {0: h}
            for L_idx in range(1, max_L + 1):
                h_in = h
                h = _run_block(enc_layers[L_idx - 1], h)
                h_hist[L_idx] = h
                if L_idx in target_layers:
                    err = float((h - (h_in + captured[(L_idx, "attn")] + captured[(L_idx, "mlp")])).abs().max().item())
                    max_recon_err = max(max_recon_err, err)

            idx_t = n_prefix + sel_indices
            for L in target_layers:
                buf[L]["h_prev"].append(h_hist[L - 1][:, idx_t, :].cpu().numpy().astype(np.float32))
                buf[L]["d_attn"].append(captured[(L, "attn")][:, idx_t, :].cpu().numpy().astype(np.float32))
                buf[L]["d_mlp"].append(captured[(L, "mlp")][:, idx_t, :].cpu().numpy().astype(np.float32))
                buf[L]["h_cur"].append(h_hist[L][:, idx_t, :].cpu().numpy().astype(np.float32))
                buf[L]["d_attn_next"].append(captured[(L + 1, "attn")][:, idx_t, :].cpu().numpy().astype(np.float32))
                buf[L]["d_mlp_next"].append(captured[(L + 1, "mlp")][:, idx_t, :].cpu().numpy().astype(np.float32))
            captured.clear()

    for hd in handles:
        hd.remove()
    del vit, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"  [Decomp:{model_key:6s}] exact residual check max|h_L - (h_{{L-1}} + dAttn + dMLP)| = {max_recon_err:.2e}", flush=True)
    out = {}
    for L in target_layers:
        out[L] = {k: np.concatenate(v, axis=0).reshape(-1, 768) for k, v in buf[L].items()}
    return out


def _extract_gpt2_decomp(
    target_layers: List[int],
    cache_dir: Path,
    device: str,
    n_sequences: int = 160,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Extract exact h_{L-1}, d_attn_L, d_mlp_L, h_L, d_attn_{L+1}, d_mlp_{L+1} for GPT-2."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=n_sequences, seq_len=128, seed=42)
    lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
    max_L = max(target_layers) + 1

    captured: Dict[Tuple[int, str], torch.Tensor] = {}
    handles = []
    for L_idx in range(1, max_L + 1):
        blk = lm.transformer.h[L_idx - 1]

        def _make_hook(layer_num: int, tag: str):
            def _hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[(layer_num, tag)] = t.detach()
            return _hook

        handles.append(blk.attn.register_forward_hook(_make_hook(L_idx, "attn")))
        handles.append(blk.mlp.register_forward_hook(_make_hook(L_idx, "mlp")))

    buf: Dict[int, Dict[str, List[np.ndarray]]] = {
        L: {k: [] for k in ("h_prev", "d_attn", "d_mlp", "h_cur", "d_attn_next", "d_mlp_next")}
        for L in target_layers
    }
    max_recon_err = 0.0

    with torch.inference_mode():
        for start in range(0, len(seqs), 16):
            ids = torch.tensor(seqs[start : start + 16], dtype=torch.long, device=device)
            out_m = lm.transformer(input_ids=ids, output_hidden_states=True)
            hs = out_m.hidden_states  # hs[0]=embed, hs[L]=after block L!
            for L in target_layers:
                err = float((hs[L] - (hs[L - 1] + captured[(L, "attn")] + captured[(L, "mlp")])).abs().max().item())
                max_recon_err = max(max_recon_err, err)
                buf[L]["h_prev"].append(hs[L - 1][:, 8:, :].cpu().numpy().astype(np.float32))
                buf[L]["d_attn"].append(captured[(L, "attn")][:, 8:, :].cpu().numpy().astype(np.float32))
                buf[L]["d_mlp"].append(captured[(L, "mlp")][:, 8:, :].cpu().numpy().astype(np.float32))
                buf[L]["h_cur"].append(hs[L][:, 8:, :].cpu().numpy().astype(np.float32))
                buf[L]["d_attn_next"].append(captured[(L + 1, "attn")][:, 8:, :].cpu().numpy().astype(np.float32))
                buf[L]["d_mlp_next"].append(captured[(L + 1, "mlp")][:, 8:, :].cpu().numpy().astype(np.float32))
            captured.clear()

    for hd in handles:
        hd.remove()
    del lm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    print(f"  [Decomp:gpt2  ] exact residual check max|h_L - (h_{{L-1}} + dAttn + dMLP)| = {max_recon_err:.2e}", flush=True)
    out = {}
    for L in target_layers:
        out[L] = {k: np.concatenate(v, axis=0).reshape(-1, 768) for k, v in buf[L].items()}
    return out


def _cov_shares(u_prev: np.ndarray, du_attn: np.ndarray, du_mlp: np.ndarray, u_cur: np.ndarray) -> Tuple[float, float, float]:
    """Exact additive variance shares cov(term, u_cur) / var(u_cur) summing identically to 1.0."""
    p = u_prev - u_prev.mean(axis=0, keepdims=True)
    a = du_attn - du_attn.mean(axis=0, keepdims=True)
    m = du_mlp - du_mlp.mean(axis=0, keepdims=True)
    c = u_cur - u_cur.mean(axis=0, keepdims=True)
    denom = max(float(np.sum(c * c)), 1e-12)
    return (
        float(np.sum(p * c) / denom),
        float(np.sum(a * c) / denom),
        float(np.sum(m * c) / denom),
    )


def _analyze_block(
    D_g: np.ndarray,
    decomp: Dict[str, np.ndarray],
    active_idx: np.ndarray,
    compute_stretch: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute full 3D, spine (PC1), bend (PC2+PC3) birth attribution, stretch delta & L+1 fate."""
    # Rigid linear projection of all terms onto D_g (3 x 768)
    u_prev = (decomp["h_prev"][active_idx] @ D_g.T).astype(np.float64)
    du_attn = (decomp["d_attn"][active_idx] @ D_g.T).astype(np.float64)
    du_mlp = (decomp["d_mlp"][active_idx] @ D_g.T).astype(np.float64)
    u_cur = (decomp["h_cur"][active_idx] @ D_g.T).astype(np.float64)
    du_attn_n = (decomp["d_attn_next"][active_idx] @ D_g.T).astype(np.float64)
    du_mlp_n = (decomp["d_mlp_next"][active_idx] @ D_g.T).astype(np.float64)

    # Rotate into PCA basis of u_cur: PC1 = linear spine, PC2+PC3 = curvature / bend axes!
    c_cur = u_cur - u_cur.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(c_cur, full_matrices=False)  # (3, 3)
    R = vt.T  # columns are PC1, PC2, PC3

    p_r, a_r, m_r, c_r = u_prev @ R, du_attn @ R, du_mlp @ R, u_cur @ R
    an_r, mn_r = du_attn_n @ R, du_mlp_n @ R

    s_all = _cov_shares(p_r, a_r, m_r, c_r)
    s_spine = _cov_shares(p_r[:, :1], a_r[:, :1], m_r[:, :1], c_r[:, :1])
    s_bend = _cov_shares(p_r[:, 1:], a_r[:, 1:], m_r[:, 1:], c_r[:, 1:])

    # Normalized step birth: fraction of NEW energy created at Block L coming from MLP vs Attn
    new_bend_attn = max(s_bend[1], 0.0)
    new_bend_mlp = max(s_bend[2], 0.0)
    mlp_frac_of_new_bend = float(new_bend_mlp / max(new_bend_attn + new_bend_mlp, 1e-8))

    # Block L+1 fate on bend axes (PC2+PC3): <u_L_bend, du_next_bend> / ||u_L_bend||^2
    cb = c_r[:, 1:] - c_r[:, 1:].mean(axis=0, keepdims=True)
    ab_n = an_r[:, 1:] - an_r[:, 1:].mean(axis=0, keepdims=True)
    mb_n = mn_r[:, 1:] - mn_r[:, 1:].mean(axis=0, keepdims=True)
    denom_b = max(float(np.sum(cb * cb)), 1e-12)
    next_attn_bend_ratio = float(np.sum(cb * ab_n) / denom_b)
    next_mlp_bend_ratio = float(np.sum(cb * mb_n) / denom_b)
    next_total_bend_ratio = next_attn_bend_ratio + next_mlp_bend_ratio

    if next_mlp_bend_ratio < -0.15:
        mlp_fate = "Cancel / Straighten"
    elif next_mlp_bend_ratio > 0.15:
        mlp_fate = "Amplify / Fold Further"
    else:
        mlp_fate = "Read-Only / Bypass"

    # Geodesic stretch evolution across substeps: u_{L-1} -> u_mid (=u_{L-1}+du_attn) -> u_L
    st_prev, st_mid, st_cur = 1.0, 1.0, 1.0
    if compute_stretch and len(active_idx) >= 60:
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(active_idx), size=min(1000, len(active_idx)), replace=False)
        _, fps_i = farthest_point_subsample(u_cur[sub].astype(np.float32), n_samples=min(120, len(sub)), rng=rng)
        pts_idx = sub[fps_i]
        u_mid = u_prev + du_attn
        st_prev = float(compute_geodesic_stretch(u_prev[pts_idx]))
        st_mid = float(compute_geodesic_stretch(u_mid[pts_idx]))
        st_cur = float(compute_geodesic_stretch(u_cur[pts_idx]))

    return {
        "n_active": int(len(active_idx)),
        "all_prev": round(s_all[0], 4),
        "all_attn": round(s_all[1], 4),
        "all_mlp": round(s_all[2], 4),
        "spine_prev": round(s_spine[0], 4),
        "spine_attn": round(s_spine[1], 4),
        "spine_mlp": round(s_spine[2], 4),
        "bend_prev": round(s_bend[0], 4),
        "bend_attn": round(s_bend[1], 4),
        "bend_mlp": round(s_bend[2], 4),
        "mlp_frac_of_new_bend": round(mlp_frac_of_new_bend, 4),
        "stretch_prev": round(st_prev, 4),
        "stretch_mid": round(st_mid, 4),
        "stretch_cur": round(st_cur, 4),
        "d_stretch_attn": round(st_mid - st_prev, 4),
        "d_stretch_mlp": round(st_cur - st_mid, 4),
        "next_attn_bend_ratio": round(next_attn_bend_ratio, 4),
        "next_mlp_bend_ratio": round(next_mlp_bend_ratio, 4),
        "next_total_bend_ratio": round(next_total_bend_ratio, 4),
        "mlp_fate": mlp_fate,
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "manifold_birth_and_opcodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("SPRINT 5C: MANIFOLD BIRTH & LIFECYCLE AUDIT ('IMPOSSIBLE IN 1 BLOCK' OPCODE TEST)", flush=True)
    print("=" * 88, flush=True)

    decomps = {
        "dinov2": _extract_vision_decomp("dinov2", [3, 7], cache_dir, device, n_images=320),
        "clip": _extract_vision_decomp("clip", [3, 7], cache_dir, device, n_images=320),
        "gpt2": _extract_gpt2_decomp([3, 7], cache_dir, device, n_sequences=160),
    }

    all_rows: List[Dict[str, Any]] = []
    headline_keys = {
        ("dinov2", 3, 41): "DINOv2 L3 #41 (Color Ring)",
        ("clip", 3, 34): "CLIP L3 #34 (Contrast Ring)",
        ("dinov2", 7, 238): "DINOv2 L7 #238 (Semantic Arc)",
        ("clip", 7, 237): "CLIP L7 #237 (OCR Text Arc)",
        ("clip", 7, 151): "CLIP L7 #151 (Foreground Arc)",
        ("gpt2", 7, 158): "GPT-2 L7 #158 (Neg/Modal Arc)",
        ("gpt2", 3, 13): "GPT-2 L3 #13 (Early Syntax Arc)",
    }

    for model in ("dinov2", "clip", "gpt2"):
        for L in (3, 7):
            D, bmeta, bsf = _load_bsf_and_blocks(root, model, L)
            decomp = decomps[model][L]
            # Normalize h_cur just like BSF training so active_mask matches!
            h_cur = decomp["h_cur"]
            h_norm = h_cur - h_cur.mean(axis=0, keepdims=True)
            rms = float(np.sqrt(np.mean(np.sum(h_norm * h_norm, axis=-1, dtype=np.float64)) / 768.0))
            h_norm = (h_norm / np.float32(max(rms, 1e-8))).astype(np.float32)
            enc = encode_blocks(bsf, h_norm, batch_size=4096, return_u=False)
            active_mask = enc["active_mask"]
            del enc, bsf, h_norm

            # Evaluate ALL Curve & Sheet blocks + 15 Packed Linear controls per (model, L)
            rng = np.random.default_rng(42 + L)
            lin_bids = [bid for bid, b in bmeta.items() if b["geometry_class"] == "Packed Linear (LRH)"]
            lin_pick = set(rng.choice(lin_bids, size=min(15, len(lin_bids)), replace=False).tolist()) if lin_bids else set()

            for bid, b in bmeta.items():
                gcls = b["geometry_class"]
                if gcls in CURVE_CLASSES:
                    family = "1D Curve (Ring/Arc)"
                elif gcls in SHEET_CLASSES:
                    family = "2D Sheet / Disk"
                elif bid in lin_pick:
                    family = "Packed Linear (Control)"
                else:
                    continue

                idx = np.flatnonzero(active_mask[:, bid])
                if len(idx) < 80:
                    continue
                res = _analyze_block(
                    D[bid], decomp, idx,
                    compute_stretch=(family != "Packed Linear (Control)"),
                    seed=42 + bid,
                )
                res.update({
                    "model": model,
                    "layer": L,
                    "block_id": int(bid),
                    "geometry_class": gcls,
                    "family": family,
                    "headline": headline_keys.get((model, L, int(bid)), ""),
                })
                all_rows.append(res)

    # Aggregate statistics comparing 1D Curves vs. 2D Sheets vs. Packed Linear
    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"count": 0}
        fates = {}
        for r in rows:
            fates[r["mlp_fate"]] = fates.get(r["mlp_fate"], 0) + 1
        return {
            "count": len(rows),
            "median_bend_prev": round(float(np.median([r["bend_prev"] for r in rows])), 4),
            "median_bend_attn": round(float(np.median([r["bend_attn"] for r in rows])), 4),
            "median_bend_mlp": round(float(np.median([r["bend_mlp"] for r in rows])), 4),
            "mean_bend_attn": round(float(np.mean([r["bend_attn"] for r in rows])), 4),
            "mean_bend_mlp": round(float(np.mean([r["bend_mlp"] for r in rows])), 4),
            "median_mlp_frac_new_bend": round(float(np.median([r["mlp_frac_of_new_bend"] for r in rows])), 4),
            "median_d_stretch_attn": round(float(np.median([r["d_stretch_attn"] for r in rows])), 4),
            "median_d_stretch_mlp": round(float(np.median([r["d_stretch_mlp"] for r in rows])), 4),
            "frac_mlp_gt_attn_bend_pct": round(100.0 * float(np.mean([r["bend_mlp"] > r["bend_attn"] for r in rows])), 1),
            "median_next_mlp_bend_ratio": round(float(np.median([r["next_mlp_bend_ratio"] for r in rows])), 4),
            "fate_counts": fates,
        }

    curves = [r for r in all_rows if r["family"] == "1D Curve (Ring/Arc)"]
    sheets = [r for r in all_rows if r["family"] == "2D Sheet / Disk"]
    linears = [r for r in all_rows if r["family"] == "Packed Linear (Control)"]

    # Key statistical hypothesis tests!
    p_curve_mlp_vs_attn = float(mannwhitneyu([r["bend_mlp"] for r in curves], [r["bend_attn"] for r in curves], alternative="greater").pvalue) if curves else 1.0
    p_sheet_vs_curve_attn = float(mannwhitneyu([r["bend_attn"] for r in sheets], [r["bend_attn"] for r in curves], alternative="greater").pvalue) if (sheets and curves) else 1.0
    p_curve_stretch_mlp_vs_attn = float(mannwhitneyu([r["d_stretch_mlp"] for r in curves], [r["d_stretch_attn"] for r in curves], alternative="greater").pvalue) if curves else 1.0

    summary = {
        "overall": {
            "1D Curve (Ring/Arc)": _agg(curves),
            "2D Sheet / Disk": _agg(sheets),
            "Packed Linear (Control)": _agg(linears),
        },
        "by_model": {
            m: {
                fam: _agg([r for r in all_rows if r["model"] == m and r["family"] == fam])
                for fam in ("1D Curve (Ring/Arc)", "2D Sheet / Disk", "Packed Linear (Control)")
            }
            for m in ("dinov2", "clip", "gpt2")
        },
        "hypothesis_tests": {
            "p_curves_mlp_gt_attn_bend": p_curve_mlp_vs_attn,
            "p_sheets_gt_curves_attn_bend": p_sheet_vs_curve_attn,
            "p_curves_dstretch_mlp_gt_attn": p_curve_stretch_mlp_vs_attn,
        },
        "headlines": [r for r in all_rows if r["headline"]],
        "all_blocks": all_rows,
    }

    print("\n--- POPULATION BIRTH ATTRIBUTION (BEND AXES PC2+PC3) ---", flush=True)
    for fam in ("1D Curve (Ring/Arc)", "2D Sheet / Disk", "Packed Linear (Control)"):
        s = summary["overall"][fam]
        print(
            f"  {fam:24s} (n={s['count']:3d}) | prev={s['median_bend_prev']:+.3f} | "
            f"Attn={s['median_bend_attn']:+.3f} | MLP={s['median_bend_mlp']:+.3f} | "
            f"MLP>Attn: {s['frac_mlp_gt_attn_bend_pct']:5.1f}% | "
            f"dStretch(Attn={s['median_d_stretch_attn']:+.3f}, MLP={s['median_d_stretch_mlp']:+.3f}) | "
            f"L+1 Fates={s['fate_counts']}",
            flush=True,
        )
    print(
        f"\n  [Hypothesis Tests] Curves MLP>Attn bend p={p_curve_mlp_vs_attn:.2e} | "
        f"Curves dStretch MLP>Attn p={p_curve_stretch_mlp_vs_attn:.2e} | "
        f"Sheets>Curves Attn bend p={p_sheet_vs_curve_attn:.2e}",
        flush=True,
    )
    print("\n--- HEADLINE MANIFOLD LIFECYCLE TABLE ---", flush=True)
    for r in summary["headlines"]:
        print(
            f"  {r['headline']:32s} | Bend(prev={r['bend_prev']:+.2f}, Attn={r['bend_attn']:+.2f}, MLP={r['bend_mlp']:+.2f}) | "
            f"Stretch({r['stretch_prev']:.2f}->{r['stretch_mid']:.2f}->{r['stretch_cur']:.2f}) | "
            f"L+1 MLP={r['next_mlp_bend_ratio']:+.2f} [{r['mlp_fate']}]",
            flush=True,
        )

    json_path = out_dir / "manifold_birth_and_opcodes_report.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Bend-Axis Birth Attribution (Inherited vs. Attn vs. MLP) across Families
    fams = ["1D Curve (Ring/Arc)", "2D Sheet / Disk", "Packed Linear (Control)"]
    fx = np.arange(len(fams))
    w = 0.25
    prev_v = [summary["overall"][f]["median_bend_prev"] for f in fams]
    attn_v = [summary["overall"][f]["median_bend_attn"] for f in fams]
    mlp_v = [summary["overall"][f]["median_bend_mlp"] for f in fams]
    axes[0].bar(fx - w, prev_v, width=w, color="#a0aec0", label="Inherited (h_{L-1})")
    axes[0].bar(fx, attn_v, width=w, color="#3182ce", label="Attention OV Write (Δh_Attn)")
    axes[0].bar(fx + w, mlp_v, width=w, color="#e53e3e", label="MLP Write (Δh_MLP)")
    for i in range(len(fams)):
        axes[0].text(fx[i], attn_v[i] + 0.02, f"{attn_v[i]:.2f}", ha="center", fontsize=8, color="#2b6cb0", fontweight="bold")
        axes[0].text(fx[i] + w, mlp_v[i] + 0.02, f"{mlp_v[i]:.2f}", ha="center", fontsize=8, color="#c53030", fontweight="bold")
    axes[0].set_title(
        f"A. Curvature (PC2+PC3) Birth Share\n(Curves MLP>Attn p={p_curve_mlp_vs_attn:.1e})",
        fontsize=9.8, fontweight="bold",
    )
    axes[0].set_xticks(fx)
    axes[0].set_xticklabels([f"{f.split(' (')[0]}\n(n={summary['overall'][f]['count']})" for f in fams], fontsize=8.3)
    axes[0].set_ylabel("Median Exact Covariance Share")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Geodesic Stretch Creation (Attn vs. MLP) per Model on 1D Curves
    ms = ["dinov2", "clip", "gpt2"]
    mx = np.arange(len(ms))
    c_attn_m = [summary["by_model"][m]["1D Curve (Ring/Arc)"]["median_bend_attn"] for m in ms]
    c_mlp_m = [summary["by_model"][m]["1D Curve (Ring/Arc)"]["median_bend_mlp"] for m in ms]
    s_attn_m = [summary["by_model"][m]["2D Sheet / Disk"].get("median_bend_attn", 0.0) for m in ms]
    s_mlp_m = [summary["by_model"][m]["2D Sheet / Disk"].get("median_bend_mlp", 0.0) for m in ms]
    w2 = 0.2
    axes[1].bar(mx - 1.5 * w2, c_attn_m, width=w2, color="#63b3ed", label="Curves: Attn Bend")
    axes[1].bar(mx - 0.5 * w2, c_mlp_m, width=w2, color="#e53e3e", label="Curves: MLP Bend")
    axes[1].bar(mx + 0.5 * w2, s_attn_m, width=w2, color="#2b6cb0", label="2D Sheets: Attn Bend")
    axes[1].bar(mx + 1.5 * w2, s_mlp_m, width=w2, color="#9b2c2c", label="2D Sheets: MLP Bend")
    axes[1].set_title("B. Model-by-Model: Curves vs. 2D Sheets\n(Token-Local MLP Folding vs. Attn Blending)", fontsize=9.8, fontweight="bold")
    axes[1].set_xticks(mx)
    axes[1].set_xticklabels([m.upper() for m in ms], fontsize=9)
    axes[1].set_ylabel("Median Bend-Axis Share (PC2+PC3)")
    axes[1].legend(fontsize=7.3, ncol=2)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Headline Manifolds — Birth (Attn vs MLP) & Next-Block L+1 Fate!
    hl = summary["headlines"]
    hy = np.arange(len(hl))
    axes[2].barh(hy - 0.22, [r["bend_attn"] for r in hl], height=0.22, color="#3182ce", label="Birth L: Attn Bend Share")
    axes[2].barh(hy, [r["bend_mlp"] for r in hl], height=0.22, color="#e53e3e", label="Birth L: MLP Bend Share")
    axes[2].barh(hy + 0.22, [r["next_mlp_bend_ratio"] for r in hl], height=0.22, color="#38a169", label="Fate L+1: Next MLP Bend Δ")
    axes[2].axvline(0.0, color="#2d3748", lw=1.0)
    axes[2].set_yticks(hy)
    axes[2].set_yticklabels([r["headline"] for r in hl], fontsize=7.5)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Covariance Share / Bend Δ Ratio")
    axes[2].set_title("C. Headline Manifolds: Birth (L) -> Fate (L+1)\n(Negative Green = Curvature Cancellation)", fontsize=9.8, fontweight="bold")
    axes[2].legend(fontsize=7.2, loc="lower right")
    axes[2].grid(True, axis="x", alpha=0.25)

    fig.suptitle("Sprint 5C: Manifold Birth & Lifecycle Audit — Testing 'Impossible in 1 Block' Rules (DINOv2, CLIP, GPT-2)", fontsize=11.6, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "manifold_birth_and_opcodes_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SPRINT 5C COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
