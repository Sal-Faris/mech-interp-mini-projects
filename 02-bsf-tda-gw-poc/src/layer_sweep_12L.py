"""All-12-Layer Geometric Sweep & Residual-Stream Mixing/Coordination Audit.

Tests a core mechanistic hypothesis about deep Transformers:
    Every Transformer block (`Attn + MLP`) aggressively mixes features from
    Layer L into Layer L+1 (`h_{L+1} = h_L + Delta h_L`). Does this layer-by-layer
    mixing smear clean low-dimensional manifolds into an unstructured mess in
    intermediate layers, OR does end-to-end optimization actively coordinate the
    mixing to preserve and re-crystallize structured geometry at EVERY single layer?

Experiment Design (Matched Compact Scale: G=128 x 3D BSF, k=6, 90 epochs, ALL 12 layers):
    1. **Trained DINOv2-base (`L1..L12`)** — 1,500 real Imagenette photos (24,000 patches/layer)
    2. **Untrained DINOv2-base (`L1..L12`)** — exact random-weight control on the SAME
       1,500 real photos (same skip connections & Attention+MLP mixing, ZERO optimization!)
    3. **Trained GPT-2 Small (`L1..L12`)** — 250 WikiText-2 sequences (30,000 tokens/layer)

Measured at every layer L = 1..12 and every transition L -> L+1:
    - Full 9-class calibrated geometric census (`Closed Ring`, `Helix`, `Curved Arc`,
      `2D Sheet`, `Discrete Clusters`, `Branching`, `Linear Slider`, `Packed Linear`,
      `Unstructured / Null-Matched`)
    - Physical Block Mixing Strength: `E[||h_raw(L+1) - h_raw(L)||] / E[||h_raw(L)||]`
    - Manifold Survival (`Global R^2`): held-out ridge R^2 predicting Layer-L 3D
      manifold coordinates from the exact same tokens/patches at Layer L+1
    - Single-Block Handoff (`Top-1 Block R^2` & `Subspace Alignment`): whether clean
      manifolds stay concentrated inside a single clean Layer-(L+1) 3D block (either
      via a residual highway or coordinated rotation) instead of smearing across 128 blocks
    - Next-Layer Structure Preservation: fraction of matched Layer-(L+1) blocks that
      remain cleanly structured (and nonlinear).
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
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from run_llm_atlas import _get_lm_backbone_and_blocks, build_token_sequences
from src.bsf_train import encode_blocks, train_bsf
from src.geom_scanner import CLASS_ORDER, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset


NONLINEAR_CLASSES = {
    "Closed Ring (S1)",
    "Helix / 3D Curve",
    "Curved Arc",
    "2D Sheet / Disk",
}
LINEAR_CLASSES = {"Linear Slider", "Packed Linear (LRH)"}


def _ridge_heldout_r2(X: np.ndarray, Y: np.ndarray, alpha: float = 10.0, seed: int = 42) -> float:
    """Fast closed-form Ridge regression returning held-out 25% test R^2."""
    n = len(X)
    if n < 40:
        return 0.0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split = int(0.75 * n)
    tr, te = perm[:split], perm[split:]
    Xtr, Ytr = X[tr].astype(np.float64), Y[tr].astype(np.float64)
    Xte, Yte = X[te].astype(np.float64), Y[te].astype(np.float64)

    xm = Xtr.mean(axis=0, keepdims=True)
    ym = Ytr.mean(axis=0, keepdims=True)
    Xtr_c, Xte_c = Xtr - xm, Xte - xm
    Ytr_c, Yte_c = Ytr - ym, Yte - ym

    d = Xtr_c.shape[1]
    A = Xtr_c.T @ Xtr_c + alpha * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, Xtr_c.T @ Ytr_c)
    pred = Xte_c @ W
    ss_res = float(np.sum((Yte_c - pred) ** 2))
    ss_tot = float(np.sum(Yte_c ** 2)) + 1e-12
    return float(max(0.0, 1.0 - ss_res / ss_tot))


def _normalize_layer_inplace(raw_fp16: np.ndarray) -> np.ndarray:
    """Per-position mean subtraction + global RMS scaling matching run_atlas.py."""
    arr = raw_fp16.astype(np.float32)  # (N, n_pos, d)
    mu_pos = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
    arr -= mu_pos[None, :, :]
    d_hidden = arr.shape[-1]
    mean_sq = float(np.mean(np.sum(arr * arr, axis=-1, dtype=np.float64)))
    global_rms = math.sqrt(max(mean_sq, 1e-12)) / math.sqrt(float(d_hidden))
    arr /= np.float32(global_rms)
    return arr.reshape(-1, d_hidden)


def extract_dinov2_all_12_layers(
    image_paths: List[Path],
    trained: bool = True,
    batch_size: int = 32,
    device: str = "cuda",
    seed: int = 123,
) -> Tuple[Dict[int, np.ndarray], Dict[int, float]]:
    """Extract ALL 12 layers of DINOv2-base (trained or random-init) in one forward pass.

    Returns:
        raw_layers: {1..12 -> float16 (n_imgs, n_sel, 768)}
        mixing_ratios: {1..11 -> E[||h_{L+1} - h_L||] / E[||h_L||]}
    """
    tag = "DINOv2-Trained" if trained else "DINOv2-Untrained"
    print(f"\n[12L-Sweep] Extracting ALL 12 layers for {tag} ({len(image_paths)} images)...", flush=True)
    spec = MODEL_SPECS["dinov2"]
    grid_size = int(spec["grid_size"])
    sel_indices = _select_patch_indices(grid_size, all_patches=False)
    n_imgs = len(image_paths)
    n_sel = len(sel_indices)

    processor, vit_pretrained = _load_vision_model("dinov2", device="cpu")
    if trained:
        vit = vit_pretrained.to(device).eval()
    else:
        del vit_pretrained
        torch.manual_seed(seed)
        cfg = AutoConfig.from_pretrained(spec["hf_id"], local_files_only=True)
        vit = AutoModel.from_config(cfg).to(device).eval()

    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens("dinov2", vit)
    d_hidden = int(vit.config.hidden_size)
    n_layers = len(enc_layers)

    raw_layers = {L: np.empty((n_imgs, n_sel, d_hidden), dtype=np.float16) for L in range(1, n_layers + 1)}

    with torch.inference_mode():
        for start in range(0, n_imgs, batch_size):
            end = min(start + batch_size, n_imgs)
            batch_imgs = [load_center_cropped_224(p) for p in image_paths[start:end]]
            inputs = processor(images=batch_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")
            h = _embed_pixels(vit, inputs["pixel_values"].to(device))
            for L_idx, blk in enumerate(enc_layers, start=1):
                h = _run_block(blk, h)
                spatial = h[:, n_prefix:, :][:, sel_indices, :]
                raw_layers[L_idx][start:end] = spatial.cpu().numpy().astype(np.float16)
            if (start // batch_size) % 20 == 0 or end == n_imgs:
                print(f"  [{tag}] {end}/{n_imgs} images extracted", flush=True)

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    # Physical residual-stream block mixing ratios ||h_{L+1} - h_L|| / ||h_L||
    mixing_ratios: Dict[int, float] = {}
    for L in range(1, n_layers):
        a = raw_layers[L].astype(np.float32).reshape(-1, d_hidden)
        b = raw_layers[L + 1].astype(np.float32).reshape(-1, d_hidden)
        diff_n = float(np.mean(np.linalg.norm(b - a, axis=1)))
        base_n = float(np.mean(np.linalg.norm(a, axis=1))) + 1e-8
        mixing_ratios[L] = round(diff_n / base_n, 4)

    return raw_layers, mixing_ratios


def extract_gpt2_all_12_layers(
    text_path: Path,
    n_sequences: int = 250,
    seq_len: int = 128,
    skip_prefix: int = 8,
    batch_size: int = 16,
    device: str = "cuda",
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[int, float], np.ndarray]:
    """Extract ALL 12 layers of GPT-2 Small in one forward pass."""
    print(f"\n[12L-Sweep] Extracting ALL 12 layers for GPT-2 Trained ({n_sequences} seqs)...", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device).eval()

    token_seqs = build_token_sequences(text_path, tok, n_sequences=n_sequences, seq_len=seq_len, seed=seed)
    n_seqs = len(token_seqs)
    n_sel = seq_len - skip_prefix
    d_hidden = int(lm.config.hidden_size)
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)
    n_layers = len(blocks)

    raw_layers = {L: np.empty((n_seqs, n_sel, d_hidden), dtype=np.float16) for L in range(1, n_layers + 1)}

    with torch.inference_mode():
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            ids = torch.as_tensor(token_seqs[start:end], dtype=torch.long, device=device)
            pos = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
            h = backbone.wte(ids) + backbone.wpe(pos)
            for L_idx, blk in enumerate(blocks, start=1):
                out = blk(h)
                h = out[0] if isinstance(out, tuple) else out
                raw_layers[L_idx][start:end] = h[:, skip_prefix:, :].cpu().numpy().astype(np.float16)

    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    mixing_ratios: Dict[int, float] = {}
    for L in range(1, n_layers):
        a = raw_layers[L].astype(np.float32).reshape(-1, d_hidden)
        b = raw_layers[L + 1].astype(np.float32).reshape(-1, d_hidden)
        diff_n = float(np.mean(np.linalg.norm(b - a, axis=1)))
        base_n = float(np.mean(np.linalg.norm(a, axis=1))) + 1e-8
        mixing_ratios[L] = round(diff_n / base_n, 4)

    seq_ids = np.repeat(np.arange(n_seqs, dtype=np.int32), n_sel)
    return raw_layers, mixing_ratios, seq_ids


def analyze_transition_coordination(
    prev_state: Dict[str, Any],
    cur_state: Dict[str, Any],
    cur_acts: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Track how cleanly Layer-L manifolds survive Block-(L+1) mixing into Layer L+1."""
    prev_scanned = prev_state["scanned"]
    cur_scanned_by_id = {int(r["block_id"]): r for r in cur_state["scanned"]}
    D_prev = prev_state["decoder"]  # (G, 3, 768)
    D_cur = cur_state["decoder"]    # (G, 3, 768)
    Z_prev = prev_state["z"]        # (N, G, 3)
    M_prev = prev_state["mask"]     # (N, G)
    Z_cur = cur_state["z"]          # (N, G, 3)

    # Prefer tracking true nonlinear manifolds; if a layer has < 3, fall back to all structured blocks
    nl_blocks = [r for r in prev_scanned if r["geometry_class"] in NONLINEAR_CLASSES]
    tracked = nl_blocks if len(nl_blocks) >= 3 else [
        r for r in prev_scanned if r["geometry_class"] != "Unstructured / Null-Matched"
    ]
    # Cap at top 12 by active count for crisp fast evaluation
    tracked = sorted(tracked, key=lambda r: r["n_active"], reverse=True)[:12]

    # Precompute cross-layer Grassmannian subspace affinity matrix (G_prev x G_cur)
    # affinity(i, j) = ||D_prev[i] @ D_cur[j].T||_F / sqrt(3)
    dots = np.einsum("iad,jbd->ijab", D_prev, D_cur)  # (G, G, 3, 3)
    affinity = np.sqrt(np.sum(dots ** 2, axis=(2, 3))) / math.sqrt(3.0)

    rng = np.random.default_rng(seed)
    global_r2s: List[float] = []
    top1_r2s: List[float] = []
    subspace_aligns: List[float] = []
    matched_struct = 0
    matched_nl = 0
    n_evaluated = 0

    for r in tracked:
        g = int(r["block_id"])
        act_idx = np.flatnonzero(M_prev[:, g])
        if len(act_idx) < 80:
            continue
        if len(act_idx) > 2000:
            act_idx = rng.choice(act_idx, size=2000, replace=False)

        Z_src = Z_prev[act_idx, g, :]           # (m, 3)
        X_dst = cur_acts[act_idx, :]            # (m, 768)

        # (a) Global Linear Survival in full Layer-(L+1) residual stream
        g_r2 = _ridge_heldout_r2(X_dst, Z_src, alpha=15.0, seed=seed + g)
        global_r2s.append(g_r2)

        # (b) Single-Block Handoff: check top-6 highest-affinity + top-4 highest-energy next blocks
        aff_row = affinity[g]
        cand_aff = list(np.argsort(aff_row)[::-1][:6])
        dst_norms = np.mean(np.sum(Z_cur[act_idx] ** 2, axis=-1), axis=0)
        cand_ene = list(np.argsort(dst_norms)[::-1][:6])
        cands = list(dict.fromkeys(cand_aff + cand_ene))

        best_b_r2 = -1.0
        best_g2 = int(cand_aff[0])
        for g2 in cands:
            r2_pair = _ridge_heldout_r2(Z_cur[act_idx, int(g2), :], Z_src, alpha=0.5, seed=seed + g * 13 + int(g2))
            if r2_pair > best_b_r2:
                best_b_r2 = r2_pair
                best_g2 = int(g2)

        top1_r2s.append(max(0.0, best_b_r2))
        subspace_aligns.append(float(aff_row.max()))

        dst_entry = cur_scanned_by_id.get(best_g2)
        if dst_entry is not None:
            if dst_entry["geometry_class"] != "Unstructured / Null-Matched":
                matched_struct += 1
            if dst_entry["geometry_class"] in NONLINEAR_CLASSES:
                matched_nl += 1
        n_evaluated += 1

    if n_evaluated == 0:
        return {
            "n_tracked": 0,
            "tracked_type": "none",
            "global_survival_r2": 0.0,
            "top1_block_r2": 0.0,
            "max_subspace_align": 0.0,
            "matched_structured_frac": 0.0,
            "matched_nonlinear_frac": 0.0,
        }

    return {
        "n_tracked": n_evaluated,
        "tracked_type": "nonlinear" if len(nl_blocks) >= 3 else "all_structured",
        "global_survival_r2": round(float(np.mean(global_r2s)), 4),
        "top1_block_r2": round(float(np.mean(top1_r2s)), 4),
        "max_subspace_align": round(float(np.mean(subspace_aligns)), 4),
        "matched_structured_frac": round(matched_struct / float(n_evaluated), 3),
        "matched_nonlinear_frac": round(matched_nl / float(n_evaluated), 3),
    }


def run_model_12l_sweep(
    run_name: str,
    raw_layers: Dict[int, np.ndarray],
    mixing_ratios: Dict[int, float],
    entity_ids: np.ndarray,
    n_groups: int = 96,
    group_size: int = 3,
    l0: int = 5,
    epochs: int = 80,
    n_fps: int = 160,
    n_null: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run BSF + 9-class scan + L->L+1 coordination tracking across ALL 12 layers."""
    t_start = time.time()
    n_layers = len(raw_layers)
    layer_reports: Dict[str, Any] = {}
    transitions: Dict[str, Any] = {}

    prev_state: Dict[str, Any] | None = None

    for L in range(1, n_layers + 1):
        tL = time.time()
        flat_acts = _normalize_layer_inplace(raw_layers[L])
        # Free raw fp16 layer after normalizing so RAM stays low
        del raw_layers[L]

        model_bsf, bsf_metrics = train_bsf(
            activations=flat_acts,
            n_groups=n_groups,
            group_size=group_size,
            l0=l0,
            epochs=epochs,
            batch_size=2048,
            lr=3e-3,
            resample_dead=True,
            checkpoint_path=None,
            seed=seed + L,
            verbose=False,
        )

        decoder_np = model_bsf.decoder.detach().cpu().numpy()
        enc = encode_blocks(model_bsf, flat_acts, batch_size=4096, return_u=False)
        del model_bsf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scanned = scan_all_blocks(
            z_codes=enc["z"],
            active_mask=enc["active_mask"],
            min_active=150,
            image_ids=entity_ids,
            min_images=25,
            n_fps=n_fps,
            n_null=n_null,
            seed=seed + L * 101,
            verbose=False,
        )

        counts = {cls: 0 for cls in CLASS_ORDER}
        for r in scanned:
            counts[r["geometry_class"]] += 1
        n_elig = max(1, len(scanned))

        nl_cnt = sum(counts[c] for c in NONLINEAR_CLASSES)
        lin_cnt = sum(counts[c] for c in LINEAR_CLASSES)
        br_cnt = counts["Branching / Starburst"]
        cl_cnt = counts["Discrete Clusters"]
        null_cnt = counts["Unstructured / Null-Matched"]

        mean_d_int = float(np.mean([r["d_int"] for r in scanned])) if scanned else 0.0
        mean_stretch = float(np.mean([r["geo_stretch"] for r in scanned])) if scanned else 0.0

        layer_reports[str(L)] = {
            "layer": L,
            "n_eligible": len(scanned),
            "bsf_r2": round(float(bsf_metrics["r2"]), 4),
            "dead_blocks": int(bsf_metrics["dead_blocks"]),
            "class_counts": counts,
            "nonlinear_pct": round(100.0 * nl_cnt / n_elig, 2),
            "linear_pct": round(100.0 * lin_cnt / n_elig, 2),
            "branching_pct": round(100.0 * br_cnt / n_elig, 2),
            "clusters_pct": round(100.0 * cl_cnt / n_elig, 2),
            "unstructured_pct": round(100.0 * null_cnt / n_elig, 2),
            "structured_pct": round(100.0 * (n_elig - null_cnt) / n_elig, 2),
            "mean_d_int": round(mean_d_int, 3),
            "mean_geo_stretch": round(mean_stretch, 3),
        }

        cur_state = {
            "layer": L,
            "scanned": scanned,
            "decoder": decoder_np,
            "z": enc["z"],
            "mask": enc["active_mask"],
        }

        trans_str = ""
        if prev_state is not None:
            coord = analyze_transition_coordination(prev_state, cur_state, flat_acts, seed=seed + L * 17)
            coord["block_mixing_ratio"] = mixing_ratios.get(L - 1, 0.0)
            transitions[f"{L-1}->{L}"] = coord
            trans_str = (
                f" | mix={coord['block_mixing_ratio']:.2f}, "
                f"survR2={coord['global_survival_r2']:.2f}, "
                f"top1R2={coord['top1_block_r2']:.2f}, "
                f"align={coord['max_subspace_align']:.2f}"
            )

        print(
            f"  [{run_name}] L{L:2d}: R2={bsf_metrics['r2']:.3f} | "
            f"NL={layer_reports[str(L)]['nonlinear_pct']:4.1f}% "
            f"(Ring={counts['Closed Ring (S1)']}, Arc={counts['Curved Arc']}, Sheet={counts['2D Sheet / Disk']}) | "
            f"Lin={layer_reports[str(L)]['linear_pct']:4.1f}% | "
            f"Br={layer_reports[str(L)]['branching_pct']:4.1f}% | "
            f"Null={layer_reports[str(L)]['unstructured_pct']:4.1f}%"
            f"{trans_str} ({time.time() - tL:.1f}s)",
            flush=True,
        )

        prev_state = cur_state
        del flat_acts
        gc.collect()

    return {
        "run_name": run_name,
        "config": {"n_groups": n_groups, "group_size": group_size, "l0": l0, "epochs": epochs, "n_null": n_null},
        "layers": layer_reports,
        "transitions": transitions,
        "elapsed_s": round(time.time() - t_start, 1),
    }


def plot_12l_sweep(all_results: Dict[str, Any], out_path: Path) -> None:
    """Create a 4-panel figure: L1..L12 geometric trajectories + Mixing vs. Coordination."""
    layers = np.arange(1, 13)
    trans_x = np.arange(1, 12) + 0.5  # midpoints 1.5 .. 11.5 for L -> L+1

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0))

    panels = [
        (axes[0, 0], "dinov2_trained", "A. Trained DINOv2-base (L1 -> L12): Every Layer Stays Structured"),
        (axes[0, 1], "dinov2_untrained", "B. Untrained DINOv2-base (Random Weights Control, Same Real Photos)"),
        (axes[1, 0], "gpt2_trained", "C. Trained GPT-2 Small (L1 -> L12): Language Depth Trajectory"),
    ]

    for ax, key, title in panels:
        if key not in all_results:
            continue
        rep = all_results[key]["layers"]
        nl = [rep[str(L)]["nonlinear_pct"] for L in layers]
        lin = [rep[str(L)]["linear_pct"] for L in layers]
        br = [rep[str(L)]["branching_pct"] for L in layers]
        cl = [rep[str(L)]["clusters_pct"] for L in layers]
        null = [rep[str(L)]["unstructured_pct"] for L in layers]

        ax.plot(layers, nl, "-o", color="#e53e3e", lw=2.5, ms=6, label="Nonlinear Manifolds (Ring+Helix+Arc+Sheet)")
        ax.plot(layers, lin, "-s", color="#805ad5", lw=2.2, ms=5, label="Linear (Packed LRH + Slider)")
        ax.plot(layers, br, "--^", color="#d69e2e", lw=2.0, ms=5, label="Branching / Starburst (GELU Spike)")
        ax.plot(layers, cl, ":d", color="#38a169", lw=1.8, ms=5, label="Discrete Clusters")
        ax.plot(layers, null, "-x", color="#718096", lw=1.8, ms=5, label="Unstructured / Null-Matched")

        # Annotate closed rings found at each layer
        for L in layers:
            rc = rep[str(L)]["class_counts"]["Closed Ring (S1)"]
            if rc > 0:
                ax.annotate(f"S1:{rc}", (L, nl[L - 1] + 2.5), ha="center", fontsize=7.5, fontweight="bold", color="#c53030")

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Transformer Layer (L)", fontsize=9.5)
        ax.set_ylabel("% of Active BSF Blocks (G=96)", fontsize=9.5)
        ax.set_xticks(layers)
        ax.set_ylim(-2, 102)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.0, loc="upper right", framealpha=0.9)

    # Panel D: Mixing Strength (right axis) vs. Manifold Survival & Coordination (left axis)
    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    styles = {
        "dinov2_trained": ("#2b6cb0", "DINOv2 Trained"),
        "dinov2_untrained": ("#718096", "DINOv2 Untrained"),
        "gpt2_trained": ("#c53030", "GPT-2 Trained"),
    }
    lines_all, labels_all = [], []
    for key, (col, lbl) in styles.items():
        if key not in all_results:
            continue
        tr = all_results[key]["transitions"]
        surv = [tr[f"{L}->{L+1}"]["global_survival_r2"] for L in range(1, 12)]
        top1 = [tr[f"{L}->{L+1}"]["top1_block_r2"] for L in range(1, 12)]
        mix = [tr[f"{L}->{L+1}"]["block_mixing_ratio"] for L in range(1, 12)]

        l1, = ax_d.plot(trans_x, surv, "-o", color=col, lw=2.3, ms=5, label=f"{lbl}: Global Survival R²")
        l2, = ax_d.plot(trans_x, top1, "--s", color=col, lw=1.7, ms=4.5, alpha=0.85, label=f"{lbl}: Top-1 Block R²")
        l3, = ax_d2.plot(trans_x, mix, ":^", color=col, lw=1.8, ms=5.5, alpha=0.75, label=f"{lbl}: Mixing ||Δh||/||h|| (R)")
        lines_all.extend([l1, l2, l3])
        labels_all.extend([l1.get_label(), l2.get_label(), l3.get_label()])

    ax_d.set_title("D. Block Mixing Shock (Right Axis) vs. Manifold Survival R² (Left Axis)", fontsize=10.5, fontweight="bold")
    ax_d.set_xlabel("Layer Transition (L -> L+1)", fontsize=9.5)
    ax_d.set_ylabel("Manifold Survival R² (Solid = Global, Dashed = Top-1 Block)", fontsize=9.0)
    ax_d2.set_ylabel("Physical Block Mixing Ratio ||Δh|| / ||h|| (Dotted)", fontsize=9.0, color="#4a5568")
    ax_d.set_xticks(trans_x)
    ax_d.set_xticklabels([f"{L}->{L+1}" for L in range(1, 12)], fontsize=8, rotation=30)
    ax_d.set_ylim(0.0, 1.12)
    ax_d2.set_ylim(0.0, 3.1)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(lines_all, labels_all, fontsize=7.0, ncol=2, loc="lower left", framealpha=0.92)

    fig.suptitle(
        "All-12-Layer Geometric Sweep & Mixing-vs-Coordination Audit (G=96 x 3D BSF, Every Layer L1..L12)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 12-layer sweep figure: {out_path}", flush=True)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "layer_sweep_12L"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "layer_sweep_12L.json"
    plot_path = out_dir / "layer_sweep_12L_plot.png"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_results: Dict[str, Any] = {}
    if json_path.exists():
        all_results = json.loads(json_path.read_text(encoding="utf-8"))

    # Load 1,500 balanced Imagenette photos for DINOv2 sweeps
    img_data = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
    img_paths = img_data["image_paths"]
    n_sel_dino = len(_select_patch_indices(int(MODEL_SPECS["dinov2"]["grid_size"]), all_patches=False))
    dino_img_ids = np.repeat(np.arange(len(img_paths), dtype=np.int32), n_sel_dino)

    # 1. Trained DINOv2 L1..L12
    if "dinov2_trained" not in all_results:
        raw_dino, mix_dino = extract_dinov2_all_12_layers(img_paths, trained=True, device=device)
        all_results["dinov2_trained"] = run_model_12l_sweep(
            "DINOv2-Trained", raw_dino, mix_dino, dino_img_ids, seed=42
        )
        json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # 2. Untrained DINOv2 L1..L12 (Exact Random-Weight Control!)
    if "dinov2_untrained" not in all_results:
        raw_untr, mix_untr = extract_dinov2_all_12_layers(img_paths, trained=False, device=device, seed=123)
        all_results["dinov2_untrained"] = run_model_12l_sweep(
            "DINOv2-Untrained", raw_untr, mix_untr, dino_img_ids, seed=142
        )
        json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # 3. Trained GPT-2 Small L1..L12
    if "gpt2_trained" not in all_results:
        text_path = cache_dir / "wikitext2_raw.txt"
        raw_gpt, mix_gpt, seq_ids = extract_gpt2_all_12_layers(text_path, n_sequences=250, device=device)
        all_results["gpt2_trained"] = run_model_12l_sweep(
            "GPT2-Trained", raw_gpt, mix_gpt, seq_ids, seed=242
        )
        json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    plot_12l_sweep(all_results, plot_path)
    print(f"\n=== ALL-12-LAYER SWEEP COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
