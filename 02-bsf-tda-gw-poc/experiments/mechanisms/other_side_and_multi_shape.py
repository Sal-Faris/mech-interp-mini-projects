"""The 'Other Side' & Multi-Shape Neuron Audit: Does Geometric Understanding Reduce Complexity?

Directly answers two foundational mechanistic questions across Vision (`DINOv2 L3->L4`,
`CLIP L7->L8`) and Language (`GPT-2 L7->L8`):

    PART 1 — Multi-Structure Neurons (Do neurons read multiple shapes, and do they
    perform the SAME or DIFFERENT operations on them?):
        - Projects ALL 3,072 downstream Pre-LN-folded MLP neurons onto ALL 256 Layer-L
          BSF blocks (split into Nonlinear Manifolds vs. Packed Linear features).
        - Quantifies how many neurons are: (a) Single-Manifold Specialists,
          (b) Manifold x Linear Hybrid AND-Gates, or (c) Multi-Manifold Readers
          (>= 5x random in >= 2 distinct nonlinear manifolds!).
        - Picks top Multi-Manifold Neurons and runs our EXACT frozen-x_perp 1D tuning
          curve sweep on BOTH Shape A and Shape B for the SAME neuron, testing:
            1) Does the same neuron execute the SAME or a DIFFERENT cut opcode
               (Spotlight / U-Cut / C-Cut) on Shape A vs. Shape B?
            2) Do Shape A and Shape B co-activate (lift > 1.5x = combinatorial
               interaction) or avoid each other (lift < 0.5x = polysemantic reuse)?

    PART 2 — What Happens on 'The Other Side'? (Complexity Reduction & Emergent Geometry):
        - Freezes x_perp on active inputs, slides u in [0, 1] along Layer-L's compiled
          chart gamma(u), and passes x(u) = x_perp + gamma(u) through Layer-(L+1) MLP
          (comparing Full 3,072-neuron MLP vs. Top-40 Aligned Neuron Team!).
        - Measures FOUR concrete outputs:
            1) **Inside D_g (Same-Subspace Fate):** Does the shape stay intact, scale/rotate,
               or undergo localized surgery (denting / adding / removing one segment)?
            2) **Outside D_g (P_perp Delta_h_MLP(u)):** What exact shape pops out into the
               rest of the 768D stream? (SVD variance PC1 / PC1+2 / PC1+2+3, effective rank,
               and geodesic stretch -> 1D Unfolded Slider vs. New 2D/3D Curve vs. High-D Fan-Out!)
            3) **Team Collaboration & Interference:** Top-40 team sufficiency vs. full MLP,
               and cancellation ratio ||sum h_j w_out,j|| / sum ||h_j w_out,j||.
            4) **Complexity Compression into Layer-(L+1) BSF Space:** Trains a matched
               Layer-(L+1) BSF (`L4` for DINOv2, `L8` for CLIP & GPT-2) and measures how
               many of the 256 Layer-(L+1) blocks absorb 50% and 80% of the MLP's output
               variance (vs. random curve null) — revealing the exact destination shapes!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.mechanisms.opcode_audit import (
    _apply_mlp_act,
    _layer_norm_np,
    extract_block_weights,
)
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
from src.bsf_train import GrassmannianBSF, encode_blocks, train_bsf
from src.chart_compiler import compile_block_chart
from src.geom_scanner import compute_geodesic_stretch, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}


def _decode_1d_path(chart, geom_class: str, n_pts: int = 41) -> np.ndarray:
    """Decode a clean 1D trajectory along CircleChart (0..2pi), CurveChart (0..1), or SheetChart (u-slice)."""
    if geom_class == "Closed Ring (S1)":
        th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float32)
        return chart.decode(th)
    if geom_class == "2D Sheet / Disk":
        u = np.linspace(-1.0, 1.0, n_pts, dtype=np.float32)
        uv = np.column_stack([u, np.zeros_like(u)])
        return chart.decode(uv)
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    return chart.decode(t)


def _classify_1d_curve(curve: np.ndarray, is_ring: bool) -> Tuple[str, float, float]:
    """Classify a 1D causal tuning curve h_j(u) into spotlight / u_cut / c_cut / weak."""
    c = curve.astype(np.float64)
    c_min, c_max = float(c.min()), float(c.max())
    dyn = c_max - c_min
    if dyn < 0.05:
        return "weak_or_flat", dyn, float(np.argmax(c)) / max(1, len(c) - 1)
    cn = (c - c_min) / max(dyn, 1e-8)
    n = len(cn)
    peak_i = int(np.argmax(cn))
    peak_u = peak_i / max(1, n - 1)

    if is_ring:
        # On a circle, check narrow bandpass bump vs broad ramp
        frac_high = float(np.mean(cn > 0.5))
        if frac_high <= 0.55:
            return "spotlight_bandpass", dyn, peak_u
        return "c_cut_ramp", dyn, peak_u

    # Open arc: check U-cut (both ends high, interior dip), spotlight (interior peak), or C-cut (monotonic/one-end peak)
    left_max = float(cn[: max(3, n // 5)].max())
    right_max = float(cn[-max(3, n // 5) :].max())
    mid_min = float(cn[n // 4 : (3 * n) // 4].min())
    if left_max > 0.45 and right_max > 0.45 and mid_min < 0.20:
        return "u_cut_extremes", dyn, peak_u
    if 0.15 <= peak_u <= 0.85 and cn[0] < 0.45 and cn[-1] < 0.45:
        return "spotlight_bandpass", dyn, peak_u
    return "c_cut_ramp", dyn, peak_u


def _run_mlp_full_and_subset(
    x_raw: np.ndarray,
    weights: Dict[str, Any],
    team_indices: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact Pre-LN + GELU + W_out MLP in numpy. Returns (h_act, delta_full, delta_team)."""
    x_ln = _layer_norm_np(x_raw, weights["ln2_w"], weights["ln2_b"])
    pre = x_ln @ weights["W_in"].T + weights["b_in"][None, :]
    h_act = _apply_mlp_act(pre, weights["act_fn"])  # (N, 3072)
    delta_full = h_act @ weights["W_out"].T         # (N, 768)
    if team_indices is None:
        delta_team = delta_full
    else:
        delta_team = h_act[:, team_indices] @ weights["W_out"][:, team_indices].T
    return h_act, delta_full, delta_team


def _load_layer_raw_and_bsf(
    root: Path,
    model_key: str,
    layer: int,
    device: str,
) -> Dict[str, Any]:
    """Load cached Layer-L raw activations (reconstructed from norm + stats), BSF, census, & L+1 weights."""
    cache_dir = root / "outputs" / "cache"
    census_path = root / "outputs" / "atlases" / f"atlas_{model_key}_v2_g256" / f"atlas_{model_key}_census.json"
    census = json.loads(census_path.read_text(encoding="utf-8"))
    blocks_meta = {int(b["block_id"]): b for b in census["layers"][str(layer)]["blocks"]}

    if model_key == "gpt2":
        ckpt_path = cache_dir / f"atlas_llm_bsf_gpt2_l{layer}_n1600_g256_b3_k6_ep120.pt"
        norm_path = cache_dir / f"atlas_llm_gpt2_l{layer}_n1600_norm.npy"
        stats_path = cache_dir / f"atlas_llm_gpt2_l{layer}_n1600_stats.npz"
        arr_norm = np.load(norm_path, mmap_mode="r")[:400]  # 400 seqs x 120 = 48,000 tokens
        stats = np.load(stats_path)
        mu_pos = stats["mu_pos"].astype(np.float32)
        rms = float(stats["global_rms"])
        raw_3d = arr_norm.astype(np.float32) * np.float32(rms) + mu_pos[None, :, :]
        flat_norm = np.ascontiguousarray(arr_norm.reshape(-1, 768), dtype=np.float32)
        flat_raw = np.ascontiguousarray(raw_3d.reshape(-1, 768), dtype=np.float32)
        lm_cpu = AutoModelForCausalLM.from_pretrained("gpt2")
        next_weights = extract_block_weights("gpt2", lm_cpu.transformer.h[layer])  # 0-indexed layer = Block L+1!
        del lm_cpu
    else:
        ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt"
        norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy"
        stats_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz"
        arr_norm = np.load(norm_path, mmap_mode="r")[:600]  # 600 imgs x (49 or 64) = 29k-38k patches
        stats = np.load(stats_path)
        mu_pos = stats["mu_pos"].astype(np.float32)
        rms = float(stats["global_rms"])
        raw_3d = arr_norm.astype(np.float32) * np.float32(rms) + mu_pos[None, :, :]
        flat_norm = np.ascontiguousarray(arr_norm.reshape(-1, 768), dtype=np.float32)
        flat_raw = np.ascontiguousarray(raw_3d.reshape(-1, 768), dtype=np.float32)
        _, vit = _load_vision_model(model_key, device="cpu")
        enc_layers = _get_encoder_layers(vit)
        next_weights = extract_block_weights(model_key, enc_layers[layer])  # Block L+1!
        del vit, enc_layers

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(d_in=768, n_groups=256, group_size=3, l0=6)
    bsf.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["model"])
    bsf.eval()
    D_all = bsf.decoder.detach().cpu().numpy().astype(np.float32)  # (256, 3, 768)

    enc = encode_blocks(bsf, flat_norm[:24000], batch_size=4096, return_u=False)
    z_codes, active_mask = enc["z"], enc["active_mask"]
    del enc, bsf
    gc.collect()

    return {
        "flat_norm": flat_norm[:24000],
        "flat_raw": flat_raw[:24000],
        "rms": rms,
        "D_all": D_all,
        "z_codes": z_codes,
        "active_mask": active_mask,
        "blocks_meta": blocks_meta,
        "next_weights": next_weights,
    }


def _train_next_layer_bsf(
    model_key: str,
    next_layer: int,
    cache_dir: Path,
    device: str,
) -> Tuple[np.ndarray, Dict[int, str]]:
    """Extract a quick batch at Layer L+1 and train a G=256 x 3D BSF so we can map MLP outputs -> L+1 shapes."""
    t0 = time.time()
    if model_key == "gpt2":
        tok = AutoTokenizer.from_pretrained("gpt2")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=180, seq_len=128, seed=42)
        lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
        hs_list = []
        with torch.inference_mode():
            for s in range(0, len(seqs), 16):
                ids = torch.tensor(seqs[s : s + 16], dtype=torch.long, device=device)
                out = lm.transformer(input_ids=ids, output_hidden_states=True)
                hs_list.append(out.hidden_states[next_layer][:, 8:, :].cpu().numpy().astype(np.float32))
        del lm
        raw = np.concatenate(hs_list, axis=0).reshape(-1, 768)
    else:
        img_data = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
        img_paths = img_data["image_paths"][:360]
        sel_idx = _select_patch_indices(int(MODEL_SPECS[model_key]["grid_size"]), all_patches=False)
        processor, vit = _load_vision_model(model_key, device=device)
        enc_layers = _get_encoder_layers(vit)
        n_prefix = _num_prefix_tokens(model_key, vit)
        hs_list = []
        with torch.inference_mode():
            for s in range(0, len(img_paths), 32):
                b_imgs = [load_center_cropped_224(p) for p in img_paths[s : s + 32]]
                pv = processor(images=b_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
                h = _embed_pixels(vit, pv)
                for l_i in range(next_layer):
                    h = _run_block(enc_layers[l_i], h)
                hs_list.append(h[:, n_prefix + sel_idx, :].cpu().numpy().astype(np.float32))
        del vit, processor
        raw = np.concatenate(hs_list, axis=0).reshape(-1, 768)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Center & RMS-normalize cleanly (clip extreme norm outliers > 5x median so BSF stays stable)
    norms_r = np.linalg.norm(raw, axis=-1)
    keep_r = norms_r <= (5.0 * float(np.median(norms_r)))
    raw_clean = raw[keep_r]
    x_c = raw_clean - raw_clean.mean(axis=0, keepdims=True)
    rms = math.sqrt(float(np.mean(np.sum(x_c * x_c, axis=-1, dtype=np.float64))) / 768.0)
    x_n = np.ascontiguousarray(x_c / np.float32(max(rms, 1e-8)), dtype=np.float32)

    bsf_next, m_next = train_bsf(
        x_n, n_groups=256, group_size=3, l0=6, epochs=55, batch_size=2048, lr=1.5e-3, seed=42 + next_layer, verbose=False
    )
    D_next = bsf_next.decoder.detach().cpu().numpy().astype(np.float32)
    enc = encode_blocks(bsf_next, x_n, batch_size=4096, return_u=False)
    del bsf_next
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Classify only the blocks we later look up (fast!) — we return z & active_mask to scan top destinations!
    print(f"  [L{next_layer} BSF] Trained G=256x3D on {len(x_n)} samples: R^2={m_next['r2']:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return D_next, {"z": enc["z"], "active_mask": enc["active_mask"], "r2": round(float(m_next["r2"]), 4)}


def _classify_specific_blocks(z: np.ndarray, active_mask: np.ndarray, block_ids: List[int]) -> Dict[int, str]:
    """Quickly classify just a small list of destination blocks using our calibrated scanner."""
    sub_mask = np.zeros_like(active_mask)
    for b in block_ids:
        sub_mask[:, b] = active_mask[:, b]
    scanned = scan_all_blocks(z, sub_mask, min_active=60, n_fps=140, n_null=5, seed=42, verbose=False)
    return {int(s["block_id"]): s["geometry_class"] for s in scanned}


def analyze_case(
    root: Path,
    model_key: str,
    layer: int,
    block_id: int,
    label: str,
    device: str,
) -> Dict[str, Any]:
    print(f"\n{'='*86}\nCASE: {label} ({model_key.upper()} L{layer} Blk {block_id} -> L{layer+1} MLP)\n{'='*86}", flush=True)
    data = _load_layer_raw_and_bsf(root, model_key, layer, device)
    D_all = data["D_all"]               # (256, 3, 768)
    D_g = D_all[block_id]               # (3, 768)
    bmeta = data["blocks_meta"]
    weights = data["next_weights"]
    flat_raw = data["flat_raw"]
    z_codes = data["z_codes"]
    active_mask = data["active_mask"]

    # =========================================================================
    # PART 1: MULTI-STRUCTURE NEURONS & DUAL-SHAPE CAUSAL OPCODE COMPARISON!
    # =========================================================================
    W_tilde = weights["W_in"] * weights["ln2_w"][None, :]
    W_unit = W_tilde / (np.linalg.norm(W_tilde, axis=1, keepdims=True) + 1e-12)
    D_flat = D_all.reshape(256 * 3, 768)
    E_mat = np.sum((W_unit @ D_flat.T).reshape(W_unit.shape[0], 256, 3) ** 2, axis=-1)  # (3072, 256)

    nl_blocks = sorted([b for b, m in bmeta.items() if m["geometry_class"] in NONLINEAR_CLASSES])
    lin_blocks = sorted([b for b, m in bmeta.items() if m["geometry_class"] in ("Packed Linear (LRH)", "Linear Slider")])
    thresh_5x = 5.0 * (3.0 / 768.0)  # 1.953% weight energy

    # Across ALL 3,072 neurons in Layer L+1 MLP: how many strong (>=5x) NL blocks vs Linear blocks does each read?
    n_strong_nl = (E_mat[:, nl_blocks] >= thresh_5x).sum(axis=1)
    n_strong_lin = (E_mat[:, lin_blocks] >= thresh_5x).sum(axis=1)
    n_strong_any = (E_mat >= thresh_5x).sum(axis=1)

    # Specifically among neurons that strongly read our target shape `block_id` (>= 5x random):
    target_readers = np.flatnonzero(E_mat[:, block_id] >= thresh_5x)
    tr_single_nl_only = int(np.sum((n_strong_nl[target_readers] == 1) & (n_strong_lin[target_readers] == 0)))
    tr_hybrid_nl_lin = int(np.sum((n_strong_nl[target_readers] == 1) & (n_strong_lin[target_readers] >= 1)))
    tr_multi_nl = int(np.sum(n_strong_nl[target_readers] >= 2))

    print(
        f"  [Part 1: Multi-Structure Audit] Target Blk {block_id} has {len(target_readers)} strong (>=5x) readers: "
        f"Single-Shape Only={tr_single_nl_only} | Hybrid (1 NL + >=1 Linear)={tr_hybrid_nl_lin} | "
        f"Multi-Nonlinear (>=2 NL shapes!)={tr_multi_nl} | "
        f"Median strong blocks/reader={float(np.median(n_strong_any[target_readers])):.1f}",
        flush=True,
    )

    # Find top Dual-Shape (Multi-Nonlinear) neurons reading BOTH target `block_id` AND another NL block `b2`!
    dual_examples = []
    other_nl = [b for b in nl_blocks if b != block_id]
    # Score each (neuron, b2) pair by min(E[j, block_id], E[j, b2])
    best_pairs = []
    for j in target_readers:
        if not other_nl:
            break
        b2_best = other_nl[int(np.argmax(E_mat[j, other_nl]))]
        score = min(float(E_mat[j, block_id]), float(E_mat[j, b2_best]))
        if score >= thresh_5x:
            best_pairs.append((score, int(j), int(b2_best)))
    best_pairs.sort(reverse=True)

    # Compile chart for target block A
    idx_A = np.flatnonzero(active_mask[:, block_id])
    pts_A_raw = flat_raw[idx_A] @ D_g.T  # raw-scale 3D coordinates!
    gcls_A = bmeta[block_id]["geometry_class"]
    sub_A = pts_A_raw[: min(2000, len(pts_A_raw))]
    chart_A, _ = compile_block_chart(sub_A, gcls_A)
    u_grid = np.linspace(0.0, 1.0, 41, dtype=np.float32)
    gamma_A_3d = _decode_1d_path(chart_A, gcls_A, n_pts=41)  # (41, 3) in raw scale!
    gamma_A_768 = gamma_A_3d @ D_g                           # (41, 768)

    # Run Dual-Shape Causal Comparison on top 4 Multi-Manifold Neurons!
    rng = np.random.default_rng(42)
    seen_j = set()
    for score, j, b2 in best_pairs:
        if j in seen_j:
            continue
        idx_B = np.flatnonzero(active_mask[:, b2])
        if len(idx_B) < 80:
            continue
        seen_j.add(j)

        D_b2 = D_all[b2]
        gcls_B = bmeta[b2]["geometry_class"]
        pts_B_raw = flat_raw[idx_B] @ D_b2.T
        sub_B = pts_B_raw[: min(2000, len(pts_B_raw))]
        chart_B, _ = compile_block_chart(sub_B, gcls_B)
        gamma_B_3d = _decode_1d_path(chart_B, gcls_B, n_pts=41)
        gamma_B_768 = gamma_B_3d @ D_b2

        # Sweep neuron j along Shape A (averaged over 12 active contexts x_perp)
        ctx_A = flat_raw[rng.choice(idx_A, size=min(12, len(idx_A)), replace=False)]
        ctx_A_perp = ctx_A - (ctx_A @ D_g.T) @ D_g
        curves_A = []
        for c_i in range(len(ctx_A_perp)):
            x_sweep = ctx_A_perp[c_i][None, :] + gamma_A_768
            h_sw, _, _ = _run_mlp_full_and_subset(x_sweep, weights, team_indices=np.array([j]))
            curves_A.append(h_sw[:, j])
        mean_curve_A = np.mean(curves_A, axis=0)
        op_A, dyn_A, pk_A = _classify_1d_curve(mean_curve_A, is_ring=("Ring" in gcls_A))

        # Sweep the EXACT SAME neuron j along Shape B!
        ctx_B = flat_raw[rng.choice(idx_B, size=min(12, len(idx_B)), replace=False)]
        ctx_B_perp = ctx_B - (ctx_B @ D_b2.T) @ D_b2
        curves_B = []
        for c_i in range(len(ctx_B_perp)):
            x_sweep = ctx_B_perp[c_i][None, :] + gamma_B_768
            h_sw, _, _ = _run_mlp_full_and_subset(x_sweep, weights, team_indices=np.array([j]))
            curves_B.append(h_sw[:, j])
        mean_curve_B = np.mean(curves_B, axis=0)
        op_B, dyn_B, pk_B = _classify_1d_curve(mean_curve_B, is_ring=("Ring" in gcls_B))

        # Co-activation lift P(A & B) / (P(A) * P(B)) -> Combinatorial (>1.5x) vs Polysemantic Reuse (<0.5x)!
        pA = float(active_mask[:, block_id].mean())
        pB = float(active_mask[:, b2].mean())
        pAB = float((active_mask[:, block_id] & active_mask[:, b2]).mean())
        lift = pAB / max(pA * pB, 1e-8)
        coact_type = "Combinatorial AND" if lift > 1.5 else ("Polysemantic Reuse" if lift < 0.6 else "Independent")

        dual_examples.append({
            "neuron_id": j,
            "shape_a": {"block_id": block_id, "class": gcls_A, "align_pct": round(float(E_mat[j, block_id] * 100), 2), "opcode": op_A, "dyn": round(dyn_A, 3), "peak_u": round(pk_A, 2)},
            "shape_b": {"block_id": b2, "class": gcls_B, "align_pct": round(float(E_mat[j, b2] * 100), 2), "opcode": op_B, "dyn": round(dyn_B, 3), "peak_u": round(pk_B, 2)},
            "same_opcode": bool(op_A == op_B),
            "coactivation_lift": round(lift, 3),
            "coact_regime": coact_type,
            "curve_a": [round(float(v), 4) for v in mean_curve_A],
            "curve_b": [round(float(v), 4) for v in mean_curve_B],
        })
        print(
            f"    Dual-Shape Neuron n{j:4d}: Shape A #{block_id} ({gcls_A[:10]}, {E_mat[j,block_id]*100:.1f}%) -> {op_A:18s} | "
            f"Shape B #{b2:3d} ({gcls_B[:10]}, {E_mat[j,b2]*100:.1f}%) -> {op_B:18s} | lift={lift:.2f}x [{coact_type}]",
            flush=True,
        )
        if len(dual_examples) >= 4:
            break

    # =========================================================================
    # PART 2: WHAT HAPPENS ON 'THE OTHER SIDE'? (INSIDE D_g, OUTSIDE D_g, L+1 BSF)
    # =========================================================================
    top40_team = np.argsort(E_mat[:, block_id])[::-1][:40]
    ctx_sel = flat_raw[rng.choice(idx_A, size=min(12, len(idx_A)), replace=False)]
    ctx_perp = ctx_sel - (ctx_sel @ D_g.T) @ D_g  # (12, 768)

    # Collect trajectories across 12 frozen contexts
    u_in_list, u_out_list, d_full_list, d_team_list = [], [], [], []
    d_out_perp_list, interf_ratios = [], []
    for c_i in range(len(ctx_perp)):
        x_sw = ctx_perp[c_i][None, :] + gamma_A_768  # (41, 768)
        h_sw, d_full, d_team = _run_mlp_full_and_subset(x_sw, weights, team_indices=top40_team)
        # Interference ratio inside team: ||sum h_j w_out,j|| / sum ||h_j w_out,j||
        w_team_norms = np.linalg.norm(weights["W_out"][:, top40_team], axis=0)  # (40,)
        sum_ind = np.sum(np.abs(h_sw[:, top40_team]) * w_team_norms[None, :], axis=1)
        vec_norm = np.linalg.norm(d_team, axis=1)
        interf_ratios.append(float(np.mean(vec_norm / np.maximum(sum_ind, 1e-8))))

        u_in_list.append(gamma_A_3d)
        u_out_list.append((x_sw + d_full) @ D_g.T)
        d_full_list.append(d_full)
        d_team_list.append(d_team)
        # Strictly orthogonal component written OUTSIDE D_g (the 765D "other side"!)
        d_perp = d_full - (d_full @ D_g.T) @ D_g
        d_out_perp_list.append(d_perp)

    # Mean trajectory across contexts (isolating the pure manifold-driven transformation!)
    u_out_mean = np.mean(u_out_list, axis=0)          # (41, 3)
    d_full_mean = np.mean(d_full_list, axis=0)        # (41, 768)
    d_team_mean = np.mean(d_team_list, axis=0)        # (41, 768)
    d_perp_mean = np.mean(d_out_perp_list, axis=0)    # (41, 768)

    # 2A. Inside D_g: Shape Preservation vs. Localized Surgery (dent/add/remove segment!)
    du_in_dg = u_out_mean - gamma_A_3d  # (41, 3)
    in_scale = float(np.sqrt(np.mean(np.sum((gamma_A_3d - gamma_A_3d.mean(0)) ** 2, axis=1))))
    pt_disp = np.linalg.norm(du_in_dg - du_in_dg.mean(0, keepdims=True), axis=1) / max(in_scale, 1e-8)
    mean_rel_edit = float(np.mean(pt_disp))
    surgery_localization = float(np.max(pt_disp) / max(float(np.median(pt_disp)), 1e-6))

    # Linear/Procrustes fit R^2 between u_in and u_out (how faithfully does the shape stay intact?)
    X_in = np.hstack([gamma_A_3d, np.ones((len(gamma_A_3d), 1))])
    W_proc = np.linalg.lstsq(X_in, u_out_mean, rcond=None)[0]
    u_pred = X_in @ W_proc
    in_dg_shape_r2 = float(1.0 - np.sum((u_out_mean - u_pred) ** 2) / max(float(np.sum((u_out_mean - u_out_mean.mean(0)) ** 2)), 1e-12))

    # 2B. Outside D_g (The Emergent New Shape in 765D!): SVD spectrum + geodesic stretch!
    # Center along u so we measure what VARIES as u moves along the curve!
    dp_c = d_perp_mean - d_perp_mean.mean(axis=0, keepdims=True)
    _, sv, vt_out = np.linalg.svd(dp_c, full_matrices=False)
    ev = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    pc1_var = float(ev[0])
    pc2_var = float(ev[:2].sum())
    pc3_var = float(ev[:3].sum())
    eff_rank_out = float(np.exp(-np.sum(ev[ev > 1e-10] * np.log(ev[ev > 1e-10]))))
    out_3d_curve = dp_c @ vt_out[:3].T  # (41, 3) exact emergent output curve in its own top-3 PCs!
    out_stretch = float(compute_geodesic_stretch(out_3d_curve, knn_k=5))

    # Also measure single-context PC3% (average across the 12 individual contexts, no averaging!)
    single_ctx_pc3, single_ctx_pc1 = [], []
    for dp_i in d_out_perp_list:
        c_i = dp_i - dp_i.mean(axis=0, keepdims=True)
        _, sv_i, _ = np.linalg.svd(c_i, full_matrices=False)
        ev_i = (sv_i ** 2) / max(float(np.sum(sv_i ** 2)), 1e-12)
        single_ctx_pc1.append(float(ev_i[0]))
        single_ctx_pc3.append(float(ev_i[:3].sum()))

    if pc1_var >= 0.80:
        emergent_shape = "1D Unfolded Slider"
    elif pc3_var >= 0.80 and out_stretch >= 1.30:
        emergent_shape = "New Curved 2D/3D Manifold"
    elif pc3_var >= 0.80:
        emergent_shape = "Low-D Flat Ribbon/Sheet"
    else:
        emergent_shape = "Multi-Channel Fan-Out"

    # Team sufficiency on the u-varying part of Delta_h_MLP!
    df_c = d_full_mean - d_full_mean.mean(axis=0, keepdims=True)
    dt_c = d_team_mean - d_team_mean.mean(axis=0, keepdims=True)
    team_cos = float(np.sum(df_c * dt_c) / max(float(np.linalg.norm(df_c) * np.linalg.norm(dt_c)), 1e-12))
    team_var_r2 = float(1.0 - np.sum((df_c - dt_c) ** 2) / max(float(np.sum(df_c ** 2)), 1e-12))
    # Fraction of MLP's total u-varying output energy that lands INSIDE D_g vs OUTSIDE D_g!
    df_in_dg = (df_c @ D_g.T) @ D_g
    frac_mlp_out_outside_dg = float(1.0 - np.sum(df_in_dg ** 2) / max(float(np.sum(df_c ** 2)), 1e-12))

    # 2C. Complexity Reduction into Layer-(L+1) BSF Dictionary!
    D_next, next_meta = _train_next_layer_bsf(model_key, layer + 1, root / "outputs" / "cache", device)
    D_next_flat = D_next.reshape(256 * 3, 768)
    # Project the u-varying orthogonal MLP output `dp_c` (41, 768) onto ALL 256 Layer-(L+1) blocks!
    proj_next = (dp_c @ D_next_flat.T).reshape(len(u_grid), 256, 3)
    var_per_blk_next = np.sum(proj_next ** 2, axis=(0, 2))  # (256,)
    var_frac_next = var_per_blk_next / max(float(var_per_blk_next.sum()), 1e-12)
    order_next = np.argsort(var_frac_next)[::-1]
    csum_next = np.cumsum(var_frac_next[order_next])
    n50_next = int(np.argmax(csum_next >= 0.50) + 1)
    n80_next = int(np.argmax(csum_next >= 0.80) + 1)
    top5_dest_ids = [int(b) for b in order_next[:5]]
    dest_classes = _classify_specific_blocks(next_meta["z"], next_meta["active_mask"], top5_dest_ids)

    # Random curve null in the exact same Layer-(L+1) dictionary
    rand_n50, rand_n80 = [], []
    for _ in range(30):
        Q_r, _ = np.linalg.qr(rng.normal(size=(768, 3)))
        dp_r = dp_c @ vt_out[:3].T @ Q_r.T  # exact same 3D curve rotated randomly in 768D!
        pr = (dp_r @ D_next_flat.T).reshape(len(u_grid), 256, 3)
        vf = np.sum(pr ** 2, axis=(0, 2))
        vf /= max(float(vf.sum()), 1e-12)
        cs = np.cumsum(np.sort(vf)[::-1])
        rand_n50.append(int(np.argmax(cs >= 0.50) + 1))
        rand_n80.append(int(np.argmax(cs >= 0.80) + 1))

    top_dests = [
        {
            "next_block_id": b,
            "var_share_pct": round(float(var_frac_next[b] * 100.0), 2),
            "geometry_class": dest_classes.get(b, "Unclassified"),
        }
        for b in top5_dest_ids
    ]

    print(
        f"  [Part 2: The Other Side] Inside D_g: shape_R2={in_dg_shape_r2:.3f}, rel_edit={mean_rel_edit:.2f}, "
        f"surgery_loc={surgery_localization:.2f}x | Outside D_g ({frac_mlp_out_outside_dg*100:.1f}% of Δh_MLP): "
        f"PC1={pc1_var*100:.1f}%, PC1-3={pc3_var*100:.1f}%, eff_rank={eff_rank_out:.2f}, stretch={out_stretch:.2f} -> [{emergent_shape}]",
        flush=True,
    )
    print(
        f"  [Part 2: Team & L{layer+1} Routing] Top-40 team cos={team_cos:.3f} (R^2={team_var_r2:.3f}, interf={np.mean(interf_ratios):.3f}) | "
        f"L{layer+1} BSF compression: 50% var in {n50_next}/256 blks (rand={np.mean(rand_n50):.0f}), "
        f"80% in {n80_next}/256 (rand={np.mean(rand_n80):.0f}) | Top3 dests: "
        + ", ".join(f"L{layer+1}#{d['next_block_id']}({d['var_share_pct']:.1f}%, {d['geometry_class']})" for d in top_dests[:3]),
        flush=True,
    )

    return {
        "label": label,
        "model": model_key,
        "layer": layer,
        "next_layer": layer + 1,
        "block_id": block_id,
        "geom_class": gcls_A,
        "part1_multi_structure": {
            "n_strong_readers_5x": int(len(target_readers)),
            "single_nl_only": tr_single_nl_only,
            "hybrid_1nl_plus_linear": tr_hybrid_nl_lin,
            "multi_nl_ge2": tr_multi_nl,
            "median_strong_blocks_per_reader": round(float(np.median(n_strong_any[target_readers])), 1),
            "dual_shape_examples": dual_examples,
        },
        "part2_other_side": {
            "inside_dg_shape_r2": round(in_dg_shape_r2, 4),
            "inside_dg_mean_rel_edit": round(mean_rel_edit, 4),
            "inside_dg_surgery_localization": round(surgery_localization, 3),
            "frac_mlp_out_outside_dg": round(frac_mlp_out_outside_dg, 4),
            "outside_pc1_pct": round(pc1_var * 100.0, 2),
            "outside_pc2_pct": round(pc2_var * 100.0, 2),
            "outside_pc3_pct": round(pc3_var * 100.0, 2),
            "single_ctx_mean_pc1_pct": round(float(np.mean(single_ctx_pc1)) * 100.0, 2),
            "single_ctx_mean_pc3_pct": round(float(np.mean(single_ctx_pc3)) * 100.0, 2),
            "outside_eff_rank": round(eff_rank_out, 2),
            "outside_geodesic_stretch": round(out_stretch, 3),
            "emergent_output_shape": emergent_shape,
            "top40_team_cos": round(team_cos, 4),
            "top40_team_r2": round(team_var_r2, 4),
            "team_constructive_ratio": round(float(np.mean(interf_ratios)), 4),
            "next_layer_n50_blocks": n50_next,
            "next_layer_n80_blocks": n80_next,
            "rand_curve_n50_blocks": round(float(np.mean(rand_n50)), 1),
            "rand_curve_n80_blocks": round(float(np.mean(rand_n80)), 1),
            "compression_gain_n50_x": round(float(np.mean(rand_n50)) / max(n50_next, 1), 2),
            "top5_next_layer_dests": top_dests,
        },
        "plot_data": {
            "u_in": gamma_A_3d.tolist(),
            "u_out": u_out_mean.tolist(),
            "out_3d_curve": out_3d_curve.tolist(),
            "pt_disp": pt_disp.tolist(),
            "next_csum_top40": [round(float(v), 4) for v in csum_next[:40]],
        },
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "outputs" / "mechanisms" / "other_side_and_multi_shape"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cases = [
        ("dinov2", 3, 41, "DINOv2 L3 #41 Color Wheel (S1)"),
        ("clip", 7, 98, "CLIP L7 #98 OCR Arc"),
        ("gpt2", 7, 158, "GPT-2 L7 #158 to->not->might Arc"),
    ]
    results = [analyze_case(root, m, L, bid, lbl, device) for m, L, bid, lbl in cases]

    json_path = out_dir / "other_side_and_multi_shape_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3 x 4 visual matrix: one row per flagship manifold!
    fig, axes = plt.subplots(3, 4, figsize=(18.5, 12.2))
    u_colors = np.linspace(0, 1, 41)

    for row_i, r in enumerate(results):
        p1 = r["part1_multi_structure"]
        p2 = r["part2_other_side"]
        pd = r["plot_data"]
        u_in = np.asarray(pd["u_in"])
        u_out = np.asarray(pd["u_out"])
        out3 = np.asarray(pd["out_3d_curve"])

        # Col 0: Inside D_g — Input Shape vs. Post-MLP Output Shape (PC1 vs PC2 of input)
        ax = axes[row_i, 0]
        ax.plot(u_in[:, 0], u_in[:, 1], "--", color="#718096", lw=1.6, label="Input L (γ(u))")
        sc = ax.scatter(u_out[:, 0], u_out[:, 1], c=u_colors, cmap="viridis", s=24, zorder=4, label="Post-MLP (x+Δh)")
        ax.plot(u_out[:, 0], u_out[:, 1], "-", color="#2b6cb0", lw=1.2, alpha=0.6)
        ax.set_title(
            f"{r['label']}\nA. Inside D_g: R²={p2['inside_dg_shape_r2']:.2f}, edit={p2['inside_dg_mean_rel_edit']:.2f}, loc={p2['inside_dg_surgery_localization']:.1f}x",
            fontsize=8.6, fontweight="bold",
        )
        ax.legend(fontsize=7.0, loc="best")
        ax.grid(True, alpha=0.25)

        # Col 1: Outside D_g — The Emergent New Shape Popping Out Into 765D! (PC1 vs PC2 of P_perp Δh_MLP)
        ax = axes[row_i, 1]
        ax.plot(out3[:, 0], out3[:, 1], "-", color="#c53030", lw=1.3, alpha=0.55)
        ax.scatter(out3[:, 0], out3[:, 1], c=u_colors, cmap="viridis", s=28, zorder=4)
        ax.set_title(
            f"B. Outside D_g ({p2['frac_mlp_out_outside_dg']*100:.0f}% of Δh_MLP): {p2['emergent_output_shape']}\n"
            f"PC1={p2['outside_pc1_pct']:.0f}%, PC1-3={p2['outside_pc3_pct']:.0f}%, rank={p2['outside_eff_rank']:.1f}, str={p2['outside_geodesic_stretch']:.2f}",
            fontsize=8.4, fontweight="bold",
        )
        ax.set_xlabel("Output PC1")
        ax.set_ylabel("Output PC2")
        ax.grid(True, alpha=0.25)

        # Col 2: Complexity Compression into Layer-(L+1) BSF Dictionary (Top-40 cumulative variance)
        ax = axes[row_i, 2]
        xs = np.arange(1, 41)
        ax.plot(xs, [v * 100 for v in pd["next_csum_top40"]], "o-", ms=3, color="#2b6cb0", lw=2.0, label=f"Actual Δh_MLP -> L{r['next_layer']} BSF")
        ax.axhline(50, color="#718096", ls="--", lw=1.0)
        ax.axvline(p2["next_layer_n50_blocks"], color="#e53e3e", ls=":", lw=1.5, label=f"50% in {p2['next_layer_n50_blocks']} blks (rand={p2['rand_curve_n50_blocks']:.0f})")
        top_txt = "\n".join(
            f"#{d['next_block_id']}: {d['var_share_pct']:.1f}% ({d['geometry_class'][:14]})"
            for d in p2["top5_next_layer_dests"][:3]
        )
        ax.text(0.42, 0.12, top_txt, transform=ax.transAxes, fontsize=7.0, bbox=dict(boxstyle="round", facecolor="#f7fafc", alpha=0.9))
        ax.set_title(
            f"C. L{r['next_layer']} BSF Routing ({p2['compression_gain_n50_x']:.1f}x Compression!)\nTop-40 Team cos={p2['top40_team_cos']:.2f}, constr={p2['team_constructive_ratio']:.2f}",
            fontsize=8.5, fontweight="bold",
        )
        ax.set_xlabel(f"Top-K L{r['next_layer']} BSF Blocks (out of 256)")
        ax.set_ylabel("Cumulative Output Variance (%)")
        ax.set_ylim(0, 102)
        ax.legend(fontsize=6.9, loc="upper left")
        ax.grid(True, alpha=0.25)

        # Col 3: Same Single Neuron Cutting TWO Different Nonlinear Manifolds!
        ax = axes[row_i, 3]
        if p1["dual_shape_examples"]:
            ex = p1["dual_shape_examples"][0]
            ca = np.asarray(ex["curve_a"])
            cb = np.asarray(ex["curve_b"])
            ca_n = (ca - ca.min()) / max(float(ca.max() - ca.min()), 1e-6)
            cb_n = (cb - cb.min()) / max(float(cb.max() - cb.min()), 1e-6)
            u_x = np.linspace(0, 1, len(ca))
            ax.plot(u_x, ca_n, "-", color="#2b6cb0", lw=2.2, label=f"Shape A #{ex['shape_a']['block_id']} [{ex['shape_a']['opcode']}]")
            ax.plot(u_x, cb_n, "--", color="#e53e3e", lw=2.2, label=f"Shape B #{ex['shape_b']['block_id']} [{ex['shape_b']['opcode']}]")
            ax.set_title(
                f"D. Single Dual-Shape Neuron n{ex['neuron_id']} (lift={ex['coactivation_lift']:.2f}x)\n"
                f"[{ex['coact_regime']}] | Multi-NL readers={p1['multi_nl_ge2']}/{p1['n_strong_readers_5x']}",
                fontsize=8.3, fontweight="bold",
            )
            ax.legend(fontsize=6.8, loc="best")
        else:
            ax.text(0.5, 0.5, "No >=5x Dual-NL Neuron", ha="center", va="center")
        ax.set_xlabel("Chart Coordinate u in [0, 1]")
        ax.set_ylabel("Normalized Neuron Act.")
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "The 'Other Side' & Multi-Shape Neuron Audit: Emergent Output Geometry, L->L+1 Compression & Dual-Structure Neurons",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = out_dir / "other_side_and_multi_shape_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== OTHER-SIDE & MULTI-SHAPE AUDIT COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
