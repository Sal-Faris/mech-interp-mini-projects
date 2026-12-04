"""Coupled L -> L+1 Geometric Block-Sparse Transcoder vs. 1D SAE Transcoder (Block 4 — Priority #1).

Directly tests our #1 open question from `docs/RESEARCH_GRAPH.md` (Block 4):
    In Sprint 6 (`other_side_and_multi_shape.py`), projecting a Layer-L curved manifold's
    MLP output onto an *independently trained* Layer-(L+1) BSF dictionary smeared 50% of
    variance across 16-69 blocks (top-1 block only caught 2%-6%). Was that fundamental
    transformer soup, or simply a **basis-misalignment artifact** between independent
    Layer-L and Layer-(L+1) dictionaries?

This experiment trains THREE matched transcoders predicting exact `Delta_h_MLP(x_L)` from
`x_L` (with STRICT held-out train/test image/sequence split, equal active coordinates
`L0 * b = 18`, and equal dictionary width `G * b = 768`) across:
    - DINOv2  L3 -> L4 MLP
    - CLIP    L7 -> L8 MLP
    - GPT-2   L7 -> L8 MLP

The 3 matched architectures:
    1. **1D Top-K SAE Transcoder (`G=768, b=1, L0=18`):** Standard 1D linear-feature transcoder.
    2. **Linear 3D Coupled Block Transcoder (`G=256, b=3, L0=6`):** Orthonormal 3D input
       frames `D_in,g` (Polar-retracted), Top-6 block selection, learned 3x3 linear map `M_g`,
       and orthonormal 3D output frames `D_out,g`.
    3. **Geometric Opcode 3D Coupled Transcoder (`G=256, b=3, L0=6`):** Same orthonormal
       `D_in,g` & `D_out,g`, replacing linear `M_g` with a tiny local 3D -> 12 -> 3 GELU
       opcode `f_g(u_g)` representing the small local neuron team slicing that 3D shape!

Evaluates:
    A. **Held-out MLP reconstruction `R^2` & cosine similarity** (3-way head-to-head!).
    B. **Single-block cross-layer routing compression:** How much of the TRUE MLP's
       u-varying response to a curved input block is captured by its SINGLE coupled output
       block `D_out,g` vs. an independent L+1 BSF's top-1 block!
    C. **Learned Shape-to-Shape Opcode Census:** Classifies all active coupled pairs
       `(u_in,g -> u_out,g)` on held-out test data into Unfolding (rank drop), Folding
       (curvature/stretch gain), Curvature-Preserving Transport, and Linear-to-Linear!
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
import torch.nn as nn
import torch.nn.functional as F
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
from src.bsf_train import polar_retract_blocks
from src.geom_scanner import compute_extrinsic_dim, compute_geodesic_stretch
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import farthest_point_subsample


# ---------------------------------------------------------------------------
# Exact Matched Transcoder Models (all use 18 active scalar coords / token!)
# ---------------------------------------------------------------------------

class TopK1DTranscoder(nn.Module):
    """Standard 1D SAE Transcoder: G=768 1D features, Top-18 active."""

    def __init__(self, d_in: int = 768, n_latents: int = 768, k: int = 18) -> None:
        super().__init__()
        self.k = k
        self.W_enc = nn.Parameter(torch.randn(n_latents, d_in) / math.sqrt(d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.randn(n_latents, d_in) / math.sqrt(d_in))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(x @ self.W_enc.T + self.b_enc)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        w_unit = self.W_dec / (self.W_dec.norm(dim=-1, keepdim=True) + 1e-8)
        y_hat = z @ w_unit + self.b_dec
        return y_hat, z


class CoupledBlockTranscoder(nn.Module):
    """Coupled Orthonormal 3D Block Transcoder: G=256 blocks x 3D, Top-6 active (6x3 = 18 coords!).

    Mode `nonlinear=False`: each block applies a 3x3 linear matrix M_g (rotation/scale/projection).
    Mode `nonlinear=True`:  each block applies a tiny local 3D -> hidden -> 3D GELU opcode f_g(u_g)
                            modeling a local clique of MLP spotlights/U-cuts/C-cuts!
    """

    def __init__(
        self,
        d_in: int = 768,
        n_groups: int = 256,
        group_size: int = 3,
        l0: int = 6,
        nonlinear: bool = True,
        op_hidden: int = 12,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_groups = n_groups
        self.group_size = group_size
        self.l0 = l0
        self.nonlinear = nonlinear

        d_in_init = polar_retract_blocks(torch.randn(n_groups, group_size, d_in) / math.sqrt(d_in))
        d_out_init = polar_retract_blocks(torch.randn(n_groups, group_size, d_in) / math.sqrt(d_in))
        self.D_in = nn.Parameter(d_in_init)    # (G, 3, 768)
        self.D_out = nn.Parameter(d_out_init)  # (G, 3, 768)
        self.gate_scale = nn.Parameter(torch.ones(n_groups))
        self.b_out = nn.Parameter(torch.zeros(d_in))

        if nonlinear:
            # Tiny per-block geometric opcode: 3 -> op_hidden -> 3 + residual linear M_g
            self.M_lin = nn.Parameter(torch.eye(group_size).unsqueeze(0).repeat(n_groups, 1, 1) * 0.5)
            self.W1 = nn.Parameter(torch.randn(n_groups, op_hidden, group_size) * (1.0 / math.sqrt(group_size)))
            self.b1 = nn.Parameter(torch.zeros(n_groups, op_hidden))
            self.W2 = nn.Parameter(torch.randn(n_groups, group_size, op_hidden) * (0.25 / math.sqrt(op_hidden)))
            self.b2 = nn.Parameter(torch.zeros(n_groups, group_size))
        else:
            self.M_lin = nn.Parameter(torch.eye(group_size).unsqueeze(0).repeat(n_groups, 1, 1) * 0.5)
            self.b_lin = nn.Parameter(torch.zeros(n_groups, group_size))

    @torch.no_grad()
    def retract_(self) -> None:
        self.D_in.copy_(polar_retract_blocks(self.D_in))
        self.D_out.copy_(polar_retract_blocks(self.D_out))

    def encode_and_transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, 768)
        B = x.shape[0]
        # Rigid orthonormal projection into all G 3D input blocks: (B, G, 3)
        u_in = torch.einsum("bd,gkd->bgk", x, self.D_in)
        norms = torch.linalg.norm(u_in, dim=-1) * F.softplus(self.gate_scale)[None, :]
        _, top_idx = torch.topk(norms, k=self.l0, dim=-1)  # (B, L0)

        # Gather active input 3D coordinates: (B, L0, 3)
        u_sel = torch.gather(u_in, 1, top_idx.unsqueeze(-1).expand(-1, -1, self.group_size))

        # Apply block-specific geometric operator strictly to the L0 active blocks!
        M_sel = self.M_lin[top_idx]  # (B, L0, 3, 3)
        u_lin = torch.einsum("blij,blj->bli", M_sel, u_sel)
        if self.nonlinear:
            W1_s = self.W1[top_idx]  # (B, L0, H, 3)
            b1_s = self.b1[top_idx]  # (B, L0, H)
            W2_s = self.W2[top_idx]  # (B, L0, 3, H)
            b2_s = self.b2[top_idx]  # (B, L0, 3)
            h_op = F.gelu(torch.einsum("blhi,bli->blh", W1_s, u_sel) + b1_s)
            u_out_sel = u_lin + torch.einsum("blkh,blh->blk", W2_s, h_op) + b2_s
        else:
            u_out_sel = u_lin + self.b_lin[top_idx]

        # Decode strictly through the L0 coupled orthonormal output blocks D_out[top_idx]: (B, L0, 3, 768)
        D_out_s = self.D_out[top_idx]
        y_hat = torch.einsum("blk,blkd->bd", u_out_sel, D_out_s) + self.b_out
        return y_hat, top_idx, u_sel, u_out_sel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_hat, _, _, _ = self.encode_and_transform(x)
        return y_hat


# ---------------------------------------------------------------------------
# Extract Paired (x_pre_mlp, delta_mlp) Datasets With Clean Train/Test Split
# ---------------------------------------------------------------------------

def _extract_mlp_pairs(
    model_key: str,
    mlp_layer: int,  # 1-indexed block whose MLP we transcode (e.g. 4 for L3->L4, 8 for L7->L8)
    cache_dir: Path,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract exact (x_mid, delta_mlp) pairs where h_L = x_mid + delta_mlp, split cleanly by entity."""
    if model_key == "gpt2":
        tok = AutoTokenizer.from_pretrained("gpt2")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=240, seq_len=128, seed=42)
        lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
        blk = lm.transformer.h[mlp_layer - 1]
        cap = {}
        hd_a = blk.attn.register_forward_hook(lambda _m, _i, o: cap.__setitem__("attn", (o[0] if isinstance(o, tuple) else o).detach()))
        hd_m = blk.mlp.register_forward_hook(lambda _m, _i, o: cap.__setitem__("mlp", (o[0] if isinstance(o, tuple) else o).detach()))

        xs, ys = [], []
        with torch.inference_mode():
            for s in range(0, len(seqs), 16):
                ids = torch.tensor(seqs[s : s + 16], dtype=torch.long, device=device)
                out = lm.transformer(input_ids=ids, output_hidden_states=True)
                h_in = out.hidden_states[mlp_layer - 1]
                x_mid = (h_in + cap["attn"])[:, 8:, :].cpu().numpy().astype(np.float32)
                d_mlp = cap["mlp"][:, 8:, :].cpu().numpy().astype(np.float32)
                xs.append(x_mid)
                ys.append(d_mlp)
                cap.clear()
        hd_a.remove()
        hd_m.remove()
        del lm
        X_ent = np.concatenate(xs, axis=0)  # (240, 120, 768)
        Y_ent = np.concatenate(ys, axis=0)
    else:
        img_data = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
        img_paths = img_data["image_paths"][:440]
        sel_idx = _select_patch_indices(int(MODEL_SPECS[model_key]["grid_size"]), all_patches=False)
        processor, vit = _load_vision_model(model_key, device=device)
        enc_layers = _get_encoder_layers(vit)
        n_prefix = _num_prefix_tokens(model_key, vit)
        blk = enc_layers[mlp_layer - 1]

        cap = {}
        if model_key == "dinov2":
            hd_a = blk.layer_scale1.register_forward_hook(lambda _m, _i, o: cap.__setitem__("attn", o.detach()))
            hd_m = blk.layer_scale2.register_forward_hook(lambda _m, _i, o: cap.__setitem__("mlp", o.detach()))
        else:
            hd_a = blk.self_attn.register_forward_hook(lambda _m, _i, o: cap.__setitem__("attn", (o[0] if isinstance(o, tuple) else o).detach()))
            hd_m = blk.mlp.register_forward_hook(lambda _m, _i, o: cap.__setitem__("mlp", o.detach()))

        xs, ys = [], []
        idx_t = n_prefix + sel_idx
        with torch.inference_mode():
            for s in range(0, len(img_paths), 32):
                b_imgs = [load_center_cropped_224(p) for p in img_paths[s : s + 32]]
                pv = processor(images=b_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
                h = _embed_pixels(vit, pv)
                for l_i in range(mlp_layer - 1):
                    h = _run_block(enc_layers[l_i], h)
                h_in = h
                _ = _run_block(blk, h_in)
                x_mid = (h_in + cap["attn"])[:, idx_t, :].cpu().numpy().astype(np.float32)
                d_mlp = cap["mlp"][:, idx_t, :].cpu().numpy().astype(np.float32)
                xs.append(x_mid)
                ys.append(d_mlp)
                cap.clear()
        hd_a.remove()
        hd_m.remove()
        del vit, processor
        X_ent = np.concatenate(xs, axis=0)  # (440, 49/64, 768)
        Y_ent = np.concatenate(ys, axis=0)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    # Clean entity-level 75% train / 25% held-out test split (zero image/sequence leakage!)
    n_ent = X_ent.shape[0]
    n_tr = int(0.75 * n_ent)
    X_tr = X_ent[:n_tr].reshape(-1, 768)
    Y_tr = Y_ent[:n_tr].reshape(-1, 768)
    X_te = X_ent[n_tr:].reshape(-1, 768)
    Y_te = Y_ent[n_tr:].reshape(-1, 768)

    # Filter extreme >5x norm outliers strictly using train median so training is numerically rock-solid
    med_x = float(np.median(np.linalg.norm(X_tr, axis=-1)))
    tr_ok = np.linalg.norm(X_tr, axis=-1) <= 5.0 * med_x
    te_ok = np.linalg.norm(X_te, axis=-1) <= 5.0 * med_x
    X_tr, Y_tr = X_tr[tr_ok], Y_tr[tr_ok]
    X_te, Y_te = X_te[te_ok], Y_te[te_ok]

    # Standardize X and Y using TRAIN stats only (preserving exact vector geometry!)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    rms_x = math.sqrt(float(np.mean(np.sum((X_tr - mu_x) ** 2, axis=-1, dtype=np.float64))) / 768.0) + 1e-8
    rms_y = math.sqrt(float(np.mean(np.sum((Y_tr - mu_y) ** 2, axis=-1, dtype=np.float64))) / 768.0) + 1e-8

    X_tr = np.ascontiguousarray((X_tr - mu_x) / rms_x, dtype=np.float32)
    X_te = np.ascontiguousarray((X_te - mu_x) / rms_x, dtype=np.float32)
    Y_tr = np.ascontiguousarray((Y_tr - mu_y) / rms_y, dtype=np.float32)
    Y_te = np.ascontiguousarray((Y_te - mu_y) / rms_y, dtype=np.float32)
    return X_tr, Y_tr, X_te, Y_te


def _train_and_eval(
    model: nn.Module,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    device: str,
    epochs: int = 70,
    batch_size: int = 1024,
    lr: float = 3e-3,
    is_block: bool = False,
) -> Dict[str, Any]:
    model = model.to(device)
    xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(Y_tr).to(device)
    xe = torch.from_numpy(X_te).to(device)
    ye = torch.from_numpy(Y_te).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = xt.shape[0]

    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(xt[idx])
            y_hat = out[0] if isinstance(out, tuple) else out
            loss = (y_hat - yt[idx]).pow(2).mean()
            loss.backward()
            opt.step()
            if is_block:
                model.retract_()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = []
        for s in range(0, xe.shape[0], 2048):
            o = model(xe[s : s + 2048])
            preds.append(o[0] if isinstance(o, tuple) else o)
        y_pred = torch.cat(preds, dim=0)
        ss_res = float((ye - y_pred).pow(2).sum().item())
        ss_tot = float((ye - ye.mean(dim=0, keepdim=True)).pow(2).sum().item())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        cos = float(F.cosine_similarity(ye, y_pred, dim=-1).mean().item())
    return {"heldout_r2": round(r2, 4), "heldout_cos": round(cos, 4)}


def _audit_coupled_opcodes(
    model: CoupledBlockTranscoder,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    device: str,
) -> Dict[str, Any]:
    """Classify the learned input -> output geometric opcodes across active coupled pairs on held-out data."""
    model.eval()
    xe = torch.from_numpy(X_te).to(device)
    top_idx_all, uin_all, uout_all = [], [], []
    with torch.no_grad():
        for s in range(0, xe.shape[0], 2048):
            _, tidx, ui, uo = model.encode_and_transform(xe[s : s + 2048])
            top_idx_all.append(tidx.cpu().numpy())
            uin_all.append(ui.cpu().numpy())
            uout_all.append(uo.cpu().numpy())

    top_idx = np.concatenate(top_idx_all, axis=0)  # (N, 6)
    uin = np.concatenate(uin_all, axis=0)          # (N, 6, 3)
    uout = np.concatenate(uout_all, axis=0)        # (N, 6, 3)
    D_in = model.D_in.detach().cpu().numpy()       # (256, 3, 768)
    D_out = model.D_out.detach().cpu().numpy()     # (256, 3, 768)

    # Check subspace alignment between D_in,g and D_out,g (same subspace vs routed to NEW orthogonal subspace!)
    sub_overlaps = []
    op_counts = {"Unfolding (Rank Drop)": 0, "Folding (Bend/Rank Gain)": 0, "Curved Transport (Curve->Curve)": 0, "Linear / Flat Transport": 0}
    block_stats = []
    rng = np.random.default_rng(42)

    for g in range(model.n_groups):
        rows, slots = np.where(top_idx == g)
        if len(rows) < 100:
            continue
        pts_in = uin[rows, slots]    # (M, 3)
        pts_out = uout[rows, slots]  # (M, 3)

        # Principal angle overlap between D_in,g and D_out,g: ||D_in D_out^T||_F^2 / 3 in [0, 1]
        ov = float(np.sum((D_in[g] @ D_out[g].T) ** 2) / 3.0)
        sub_overlaps.append(ov)

        # Compare single coupled output block's capture of TRUE MLP delta Y_te on these active tokens!
        y_act = Y_te[rows]
        y_proj_self = (y_act @ D_out[g].T) @ D_out[g]
        single_blk_capture = float(np.sum(y_proj_self ** 2) / max(float(np.sum(y_act ** 2)), 1e-12))
        # Exact prediction R^2 of this single coupled block's output inside its OWN target 3D subspace D_out,g!
        y_true_3d = y_act @ D_out[g].T
        ss_r = float(np.sum((y_true_3d - pts_out) ** 2))
        ss_t = float(np.sum((y_true_3d - y_true_3d.mean(0, keepdims=True)) ** 2))
        in_sub_r2 = float(1.0 - ss_r / max(ss_t, 1e-12))

        # Geometric opcode classification on FPS subsample (fast!)
        sub = rng.choice(len(pts_in), size=min(400, len(pts_in)), replace=False)
        _, fps_i = farthest_point_subsample(pts_in[sub], n_samples=min(90, len(sub)), rng=rng)
        pi_s = pts_in[sub[fps_i]]
        po_s = pts_out[sub[fps_i]]

        d_in = float(compute_extrinsic_dim(pi_s))
        d_out = float(compute_extrinsic_dim(po_s))
        st_in = float(compute_geodesic_stretch(pi_s, knn_k=6))
        st_out = float(compute_geodesic_stretch(po_s, knn_k=6))

        if d_out < d_in - 0.35:
            op = "Unfolding (Rank Drop)"
        elif (st_out > st_in + 0.15) or (d_out > d_in + 0.35):
            op = "Folding (Bend/Rank Gain)"
        elif st_in >= 1.25 and st_out >= 1.25:
            op = "Curved Transport (Curve->Curve)"
        else:
            op = "Linear / Flat Transport"
        op_counts[op] += 1

        block_stats.append({
            "block_id": g,
            "n_active": int(len(rows)),
            "in_out_subspace_overlap": round(ov, 4),
            "single_blk_mlp_energy_pct": round(single_blk_capture * 100.0, 2),
            "in_target_subspace_r2": round(in_sub_r2, 4),
            "d_ext_in": round(d_in, 2),
            "d_ext_out": round(d_out, 2),
            "stretch_in": round(st_in, 2),
            "stretch_out": round(st_out, 2),
            "opcode_type": op,
        })

    # Sort top blocks by single-block MLP capture energy
    block_stats.sort(key=lambda b: b["single_blk_mlp_energy_pct"], reverse=True)
    return {
        "n_active_blocks": len(block_stats),
        "median_in_out_overlap": round(float(np.median(sub_overlaps)), 4) if sub_overlaps else 0.0,
        "median_single_blk_energy_pct": round(float(np.median([b["single_blk_mlp_energy_pct"] for b in block_stats])), 2) if block_stats else 0.0,
        "p90_single_blk_energy_pct": round(float(np.percentile([b["single_blk_mlp_energy_pct"] for b in block_stats], 90)), 2) if block_stats else 0.0,
        "median_target_subspace_r2": round(float(np.median([b["in_target_subspace_r2"] for b in block_stats])), 4) if block_stats else 0.0,
        "opcode_counts": op_counts,
        "top8_blocks": block_stats[:8],
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "coupled_layer_transcoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("EXPT #1: COUPLED L->L+1 GEOMETRIC TRANSCODER vs. MATCHED 1D SAE TRANSCODER", flush=True)
    print("=" * 88, flush=True)

    cases = [
        ("dinov2", 4, "DINOv2 L3 -> L4 MLP"),
        ("clip", 8, "CLIP L7 -> L8 MLP"),
        ("gpt2", 8, "GPT-2 L7 -> L8 MLP"),
    ]
    results = []

    for model_key, mlp_layer, label in cases:
        tC = time.time()
        print(f"\n==================== {label} ====================", flush=True)
        X_tr, Y_tr, X_te, Y_te = _extract_mlp_pairs(model_key, mlp_layer, cache_dir, device)
        print(f"  Data (entity-split): train={len(X_tr)}, heldout_test={len(X_te)}", flush=True)

        torch.manual_seed(42)
        m_1d = TopK1DTranscoder(d_in=768, n_latents=768, k=18)
        res_1d = _train_and_eval(m_1d, X_tr, Y_tr, X_te, Y_te, device, epochs=75, lr=3e-3, is_block=False)
        del m_1d

        torch.manual_seed(42)
        m_lin = CoupledBlockTranscoder(d_in=768, n_groups=256, group_size=3, l0=6, nonlinear=False)
        res_lin = _train_and_eval(m_lin, X_tr, Y_tr, X_te, Y_te, device, epochs=75, lr=3e-3, is_block=True)
        del m_lin

        torch.manual_seed(42)
        m_geo = CoupledBlockTranscoder(d_in=768, n_groups=256, group_size=3, l0=6, nonlinear=True, op_hidden=12)
        res_geo = _train_and_eval(m_geo, X_tr, Y_tr, X_te, Y_te, device, epochs=75, lr=3e-3, is_block=True)

        op_audit = _audit_coupled_opcodes(m_geo, X_te, Y_te, device)
        del m_geo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        delta_r2_vs_1d = round(res_geo["heldout_r2"] - res_1d["heldout_r2"], 4)
        delta_r2_nl_vs_lin = round(res_geo["heldout_r2"] - res_lin["heldout_r2"], 4)
        print(
            f"  [Held-Out MLP R^2 (equal 18 active coords)] 1D SAE={res_1d['heldout_r2']:.4f} (cos={res_1d['heldout_cos']:.3f}) | "
            f"Linear 3D={res_lin['heldout_r2']:.4f} (cos={res_lin['heldout_cos']:.3f}) | "
            f"Geo-Opcode 3D={res_geo['heldout_r2']:.4f} (cos={res_geo['heldout_cos']:.3f}) "
            f"[Δ vs 1D = {delta_r2_vs_1d:+.4f}, Δ NL vs Lin = {delta_r2_nl_vs_lin:+.4f}]",
            flush=True,
        )
        print(
            f"  [Coupled Routing & Opcodes] active_blks={op_audit['n_active_blocks']} | "
            f"med In/Out overlap={op_audit['median_in_out_overlap']:.3f} | "
            f"single-blk MLP capture med={op_audit['median_single_blk_energy_pct']:.1f}% (p90={op_audit['p90_single_blk_energy_pct']:.1f}%) "
            f"| target-subspace R^2={op_audit['median_target_subspace_r2']:.3f} | Opcodes={op_audit['opcode_counts']} ({time.time()-tC:.1f}s)",
            flush=True,
        )

        results.append({
            "label": label,
            "model": model_key,
            "mlp_layer": mlp_layer,
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "transcoder_1d_k18": res_1d,
            "transcoder_3d_linear_k6": res_lin,
            "transcoder_3d_geo_opcode_k6": res_geo,
            "delta_r2_geo_vs_1d": delta_r2_vs_1d,
            "delta_r2_geo_vs_lin": delta_r2_nl_vs_lin,
            "opcode_audit": op_audit,
        })

    json_path = out_dir / "coupled_layer_transcoder_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
    labels = [r["label"] for r in results]
    x = np.arange(len(results))
    w = 0.25

    # Panel A: Held-Out MLP R^2 (1D SAE vs Linear 3D vs Geo-Opcode 3D, equal 18 active coords!)
    r1 = [r["transcoder_1d_k18"]["heldout_r2"] for r in results]
    r2 = [r["transcoder_3d_linear_k6"]["heldout_r2"] for r in results]
    r3 = [r["transcoder_3d_geo_opcode_k6"]["heldout_r2"] for r in results]
    axes[0].bar(x - w, r1, width=w, color="#a0aec0", label="1D SAE Transcoder (G=768, k=18)")
    axes[0].bar(x, r2, width=w, color="#3182ce", label="Linear 3D Block Transcoder (G=256, k=6)")
    axes[0].bar(x + w, r3, width=w, color="#e53e3e", label="Geo-Opcode 3D Transcoder (G=256, k=6)")
    for i in range(len(results)):
        axes[0].text(x[i] - w, r1[i] + 0.015, f"{r1[i]:.3f}", ha="center", fontsize=7.5)
        axes[0].text(x[i], r2[i] + 0.015, f"{r2[i]:.3f}", ha="center", fontsize=7.5)
        axes[0].text(x[i] + w, r3[i] + 0.015, f"{r3[i]:.3f}", ha="center", fontsize=7.8, fontweight="bold", color="#c53030")
    axes[0].set_title("A. Held-Out MLP Prediction R²\n(Exact Matched 18 Active Coords / Token)", fontsize=9.8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.3)
    axes[0].set_ylabel("Held-Out R² on Unseen Images/Sequences")
    axes[0].set_ylim(0, max(r1 + r2 + r3) * 1.25)
    axes[0].legend(fontsize=7.3, loc="upper right")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Single-Block Coupled Output Capture vs. Independent L+1 BSF Top-1 Baseline (~2-6%)
    indep_top1 = [2.0, 6.1, 3.6]  # Exact Sprint 6 independent L+1 BSF top-1 block capture!
    med_cap = [r["opcode_audit"]["median_single_blk_energy_pct"] for r in results]
    p90_cap = [r["opcode_audit"]["p90_single_blk_energy_pct"] for r in results]
    axes[1].bar(x - w, indep_top1, width=w, color="#cbd5e0", label="Independent L+1 BSF Top-1 Blk (%)")
    axes[1].bar(x, med_cap, width=w, color="#319795", label="Coupled Transcoder Median Blk (%)")
    axes[1].bar(x + w, p90_cap, width=w, color="#2b6cb0", label="Coupled Transcoder p90 Blk (%)")
    for i in range(len(results)):
        axes[1].text(x[i] - w, indep_top1[i] + 0.5, f"{indep_top1[i]:.1f}%", ha="center", fontsize=7.5)
        axes[1].text(x[i], med_cap[i] + 0.5, f"{med_cap[i]:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        axes[1].text(x[i] + w, p90_cap[i] + 0.5, f"{p90_cap[i]:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#1a365d")
    axes[1].set_title("B. Single-Block Cross-Layer Energy Capture\n(Does Coupling Eliminate Basis-Rotation Smear?)", fontsize=9.8, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.3)
    axes[1].set_ylabel("% of True MLP Delta in 1 Target 3D Block")
    axes[1].legend(fontsize=7.3)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Learned Geometric Opcode Breakdown (Stacked % across Active Coupled Pairs!)
    op_names = ["Unfolding (Rank Drop)", "Folding (Bend/Rank Gain)", "Curved Transport (Curve->Curve)", "Linear / Flat Transport"]
    op_cols = ["#3182ce", "#e53e3e", "#805ad5", "#a0aec0"]
    bottom = np.zeros(len(results))
    for opn, opc in zip(op_names, op_cols):
        vals = np.array([
            100.0 * r["opcode_audit"]["opcode_counts"][opn] / max(1, r["opcode_audit"]["n_active_blocks"])
            for r in results
        ])
        axes[2].bar(x, vals, bottom=bottom, width=0.52, color=opc, label=opn)
        bottom += vals
    axes[2].set_title("C. Learned Coupled Shape-to-Shape Opcodes\n(% of Active 3D Input->Output Block Pairs)", fontsize=9.8, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.3)
    axes[2].set_ylabel("% of Active Coupled Pairs")
    axes[2].set_ylim(0, 118)
    axes[2].legend(fontsize=7.2, loc="upper right")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Expt #1: Coupled L -> L+1 Geometric Block-Sparse Transcoder vs. Matched 1D SAE Transcoder", fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "coupled_layer_transcoder_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== COUPLED LAYER TRANSCODER BENCHMARK COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
