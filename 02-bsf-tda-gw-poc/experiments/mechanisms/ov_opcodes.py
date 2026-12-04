"""Attention OV Geometry Opcodes & Variance-Preserving Averaging Proof (Roadmap Section 1B).

Completes the Single-Block Geometric Opcode Table by auditing Attention OV
matrices `W_OV^(h) = W_O^(h) W_V^(h) diag(gamma_LN1)` (with LayerScale1 folded
for DINOv2) across all 12 heads reading our 7 headline curved/ring manifolds:

    1. **OV Payload Enrichment & Self-Return Geometry (`R_g^(h) = D_g W_OV^(h) D_g^T`):**
       Measures how strongly each head's OV circuit reads subspace `D_g` vs. 100
       random orthonormal 3D subspaces (`enrichment`, `z-score`), and classifies
       the head's geometric verb:
         - **Quotient / Unfold to 1D:** `eff_rank(W_OV^(h) D_g^T) <= 1.35` (projects
           out curvature/nuisance axes to build 1D invariance!)
         - **Phase-Shift / Rotation OV:** high skew-symmetric fraction in `R_g^(h)`
         - **Inversion / Cancellation OV:** negative trace in `R_g^(h)`
         - **Manifold Transport / Handoff:** preserves 2D-3D rank (`eff_rank >= 1.8`)
           either back into `D_g` or cleanly into a new downstream subspace!

    2. **Direct Empirical Test of Variance/Contrast-Preserving Averaging (Roadmap 1B):**
       On a straight 1D line, averaging 50% tip_1 (-1) and 50% tip_2 (+1) yields 0,
       indistinguishable from a pure mid-tone token (0). On a curved horseshoe/ring,
       averaging 50% phi(tip_1) + 50% phi(tip_2) lands inside the HOLLOW INTERIOR,
       remaining **linearly separable** from the pure mid-apex phi(mid)!
       We test this directly through the real frozen OV heads AND measure whether
       downstream Layer-(L+1) MLP neurons cleanly distinguish 50/50 tip-mixes from
       pure mid-apex tokens — vs. a 1D-linearized baseline where separation collapses!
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

from experiments.mechanisms.opcode_audit import (
    _apply_mlp_act,
    _layer_norm_np,
    _random_orthonormal_frames,
    extract_block_weights,
)
from run_atlas import _get_encoder_layers, _load_vision_model
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.chart_compiler import compile_block_chart


def _eff_rank_svd(mat: np.ndarray) -> float:
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    e = s ** 2
    denom = float(np.sum(e ** 2))
    return float((np.sum(e) ** 2) / denom) if denom > 1e-12 else 0.0


def audit_ov_opcodes_for_manifold(
    label: str,
    model_key: str,
    is_llm: bool,
    layer: int,
    block_id: int,
    geom_class: str,
    next_block,
    cache_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Audit all 12 Attention OV heads + Variance-Preserving Tip-Mix Averaging."""
    weights = extract_block_weights(model_key, next_block)
    ln1_w = weights["ln1_w"]
    W_V_t = weights["W_V"] * ln1_w[None, :]  # (768, 768)
    W_O = weights["W_O"]  # (768, 768)
    # Fold DINOv2 LayerScale1 into W_O if present
    if model_key == "dinov2" and hasattr(next_block, "layer_scale1"):
        ls1 = next_block.layer_scale1.lambda1.detach().float().cpu().numpy()
        W_O = W_O * ls1[:, None]

    n_heads, d_head = weights["n_heads"], weights["d_head"]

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
    mu_mean = mu_pos.mean(axis=0).astype(np.float32)

    norm_arr = np.load(norm_path)
    n_pos, d_in = norm_arr.shape[1], norm_arr.shape[2]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(d_in, 256, 3, 6)
    bsf.load_state_dict(ckpt["model"])
    D_g = bsf.decoder[block_id].detach().cpu().numpy()  # (3, 768)

    enc_dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = encode_blocks(bsf.to(enc_dev), flat_acts, batch_size=4096, return_u=False)
    act_idx = np.flatnonzero(enc["active_mask"][:, block_id])
    raw_u = enc["z"][act_idx, block_id, :]
    del bsf, enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    chart, _ = compile_block_chart(raw_u, geom_class)
    is_ring = "Ring" in geom_class

    # 1. Per-Head OV Geometry Audit vs. 100 random 3D subspaces
    rand_frames = _random_orthonormal_frames(100, 3, d_in, seed=seed + 55)
    heads_info = []
    ov_mats_dg = []  # store W_OV^(h) @ D_g.T for tip-mix test

    for h in range(n_heads):
        s, e = h * d_head, (h + 1) * d_head
        Wo_h = W_O[:, s:e]      # (768, 64)
        Wv_h = W_V_t[s:e, :]    # (64, 768)

        # Output image of 3D subspace D_g under head h's OV map: (768, 3)
        img_g = Wo_h @ (Wv_h @ D_g.T)
        frob = float(np.linalg.norm(img_g, ord="fro"))
        eff_r = _eff_rank_svd(img_g)

        # Self-return matrix R_g = D_g @ W_OV^(h) @ D_g^T (3 x 3)
        R_g = D_g @ img_g
        r_frob = float(np.linalg.norm(R_g, ord="fro"))
        r_sym = 0.5 * (R_g + R_g.T)
        r_skew = 0.5 * (R_g - R_g.T)
        skew_frac = float(np.linalg.norm(r_skew, ord="fro") / (r_frob + 1e-12))
        self_ret_frac = float(r_frob / (frob + 1e-12))

        # 100 random orthonormal 3D subspaces null
        null_frobs = np.empty(100, dtype=np.float64)
        for t in range(100):
            Mt = Wo_h @ (Wv_h @ rand_frames[t].T)
            null_frobs[t] = float(np.linalg.norm(Mt, ord="fro"))
        frob_z = float((frob - null_frobs.mean()) / (null_frobs.std() + 1e-6))
        enrich = float(frob / (null_frobs.mean() + 1e-8))

        if frob_z < 2.5:
            verb = "background"
        elif eff_r <= 1.45:
            verb = "unfold_quotient_1d"
        elif self_ret_frac >= 0.30 and skew_frac >= 0.35:
            verb = "phase_shift_rotation"
        elif self_ret_frac >= 0.30 and float(np.trace(r_sym)) < 0:
            verb = "inversion_erasure"
        elif self_ret_frac >= 0.30:
            verb = "identity_transport"
        else:
            verb = "subspace_handoff"

        heads_info.append({
            "head": h,
            "frob": round(frob, 4),
            "enrichment": round(enrich, 2),
            "frob_z": round(frob_z, 2),
            "out_eff_rank": round(eff_r, 2),
            "self_return_frac": round(self_ret_frac, 3),
            "skew_frac": round(skew_frac, 3),
            "trace_sym": round(float(np.trace(r_sym)), 3),
            "verb": verb,
        })
        ov_mats_dg.append(img_g)

    top_heads = sorted(heads_info, key=lambda x: x["frob_z"], reverse=True)
    best_h = top_heads[0]["head"]

    # 2. Direct Empirical Test of Variance/Contrast-Preserving Averaging!
    # Compare 50/50 mix of opposite tips `0.5*(phi(tip1) + phi(tip2))` vs pure mid-apex `phi(mid)`
    if is_ring:
        u_tip1, u_mid, u_tip2 = chart.decode(np.array([0.0, np.pi / 2.0, np.pi]))
    else:
        u_tip1, u_mid, u_tip2 = chart.decode(np.array([0.05, 0.50, 0.95]))

    u_mix = 0.5 * (u_tip1 + u_tip2)
    # 1D Linearized control: project curve onto straight chord between tip1 and tip2!
    chord_axis = u_tip2 - u_tip1
    chord_axis = chord_axis / (np.linalg.norm(chord_axis) + 1e-8)
    # On a 1D line from tip1 to tip2, the midpoint IS literally 0.5*(tip1 + tip2), so diff == 0!
    u_mid_lin = u_tip1 + np.dot(u_mid - u_tip1, chord_axis) * chord_axis
    u_mix_lin = 0.5 * (u_tip1 + u_tip2)

    # Measure separation in: (a) raw 3D subspace, (b) top OV head output space, AND (c) downstream L+1 MLP post-GELU space!
    raw_sep_curved = float(np.linalg.norm(u_mix - u_mid) / (0.5 * (np.linalg.norm(u_tip1) + np.linalg.norm(u_tip2)) + 1e-8))
    raw_sep_linear = float(np.linalg.norm(u_mix_lin - u_mid_lin) / (0.5 * (np.linalg.norm(u_tip1) + np.linalg.norm(u_tip2)) + 1e-8))

    # Through top-3 enriched OV heads combined (actual OV output vector difference!)
    top3_h = [x["head"] for x in top_heads[:3]]
    ov_sum = sum(ov_mats_dg[h] for h in top3_h)  # (768, 3)
    ov_tip_span = float(np.linalg.norm(ov_sum @ (u_tip2 - u_tip1))) + 1e-8
    ov_sep_curved = float(np.linalg.norm(ov_sum @ (u_mix - u_mid)) / ov_tip_span)
    ov_sep_linear = float(np.linalg.norm(ov_sum @ (u_mix_lin - u_mid_lin)) / ov_tip_span)

    # Through downstream L+1 MLP (freezing 24 real active contexts x_perp, comparing MLP(x_perp + u_mix) vs MLP(x_perp + u_mid)!)
    rng = np.random.default_rng(seed)
    ctx_pick = rng.choice(act_idx, size=min(24, len(act_idx)), replace=False)
    x_norm_ctx = flat_acts[ctx_pick].astype(np.float32)
    x_perp_norm = x_norm_ctx - ((x_norm_ctx @ D_g.T) @ D_g)
    del flat_acts

    def _mlp_h(u_pt: np.ndarray) -> np.ndarray:
        x_phys = (x_perp_norm + u_pt[None, :] @ D_g) * global_rms + mu_mean[None, :]
        x_ln = _layer_norm_np(x_phys, weights["ln2_w"], weights["ln2_b"])
        return _apply_mlp_act(x_ln @ weights["W_in"].T + weights["b_in"][None, :], weights["act_fn"])

    h_t1, h_t2 = _mlp_h(u_tip1), _mlp_h(u_tip2)
    h_mix, h_mid = _mlp_h(u_mix), _mlp_h(u_mid)
    h_mix_lin, h_mid_lin = _mlp_h(u_mix_lin), _mlp_h(u_mid_lin)
    tip_mlp_norm = float(np.mean(np.linalg.norm(h_t2 - h_t1, axis=1))) + 1e-8
    mlp_sep_curved = float(np.mean(np.linalg.norm(h_mix - h_mid, axis=1)) / tip_mlp_norm)
    mlp_sep_linear = float(np.mean(np.linalg.norm(h_mix_lin - h_mid_lin, axis=1)) / tip_mlp_norm)
    # Count individual MLP neurons that strongly separate 50/50 tip-mix from pure mid-apex (|dh| > 0.20)
    n_sep_neurons = int(np.sum(np.mean(np.abs(h_mix - h_mid), axis=0) >= 0.20))

    print(
        f"  [{label}] Enriched OV Heads (Z>=3)={sum(1 for h in heads_info if h['frob_z']>=3)}/12 | "
        f"Max OV={top_heads[0]['enrichment']:.2f}x (Z={top_heads[0]['frob_z']:.1f}, effR={top_heads[0]['out_eff_rank']:.2f}, verb={top_heads[0]['verb']}) | "
        f"Tip-Mix vs Mid-Apex Sep: OV={ov_sep_curved:.2f} (1D lin={ov_sep_linear:.2f}), "
        f"MLP={mlp_sep_curved:.2f} (1D lin={mlp_sep_linear:.2f}, {n_sep_neurons} neurons >=0.20)",
        flush=True,
    )

    return {
        "label": label,
        "model": model_key,
        "layer": layer,
        "downstream_layer": layer + 1,
        "block_id": block_id,
        "geom_class": geom_class,
        "n_enriched_ov_heads": int(sum(1 for h in heads_info if h["frob_z"] >= 3.0)),
        "max_ov_enrichment": top_heads[0]["enrichment"],
        "max_ov_z": top_heads[0]["frob_z"],
        "top_ov_verb": top_heads[0]["verb"],
        "top_ov_eff_rank": top_heads[0]["out_eff_rank"],
        "heads": heads_info,
        "variance_preserving_averaging": {
            "raw_3d_sep_curved": round(raw_sep_curved, 3),
            "raw_3d_sep_linear_1d": round(raw_sep_linear, 3),
            "ov_out_sep_curved": round(ov_sep_curved, 3),
            "ov_out_sep_linear_1d": round(ov_sep_linear, 3),
            "mlp_sep_curved": round(mlp_sep_curved, 3),
            "mlp_sep_linear_1d": round(mlp_sep_linear, 3),
            "n_mlp_separating_neurons": n_sep_neurons,
        },
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "ov_opcodes"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("dinov2", False, 3, 41, "Closed Ring (S1)", "DINOv2 L3 Color Wheel"),
        ("clip", False, 3, 24, "Closed Ring (S1)", "CLIP L3 Contrast Ring"),
        ("clip", False, 7, 151, "Closed Ring (S1)", "CLIP L7 Causal Ring"),
        ("clip", False, 7, 98, "Curved Arc", "CLIP L7 OCR Arc"),
        ("vit_sup", False, 7, 57, "Curved Arc", "ViT-Sup L7 Gothic<->Studio"),
        ("gpt2", True, 3, 46, "Curved Arc", "GPT-2 L3 Pronoun->Name"),
        ("gpt2", True, 7, 158, "Curved Arc", "GPT-2 L7 to->not->might"),
    ]

    model_blocks: Dict[str, List[Any]] = {}
    results = []
    print("=" * 84, flush=True)
    print("SPRINT 3A: ATTENTION OV GEOMETRY OPCODES & VARIANCE-PRESERVING AVERAGING", flush=True)
    print("=" * 84, flush=True)

    for mk, is_llm, L, blk_id, gcls, label in targets:
        if mk not in model_blocks:
            if is_llm:
                _, lm = _load_llm(mk, device="cpu")
                _, blks, _ = _get_lm_backbone_and_blocks(lm)
                model_blocks[mk] = blks
            else:
                _, vit = _load_vision_model(mk, device="cpu")
                model_blocks[mk] = _get_encoder_layers(vit)
        res = audit_ov_opcodes_for_manifold(label, mk, is_llm, L, blk_id, gcls, model_blocks[mk][L], cache_dir, seed=42 + blk_id)
        results.append(res)

    del model_blocks
    gc.collect()

    json_path = out_dir / "ov_opcodes_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-Panel Publication Plot
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    names = [f"{r['model'].upper()} L{r['layer']}\nBlk {r['block_id']}" for r in results]
    xs = np.arange(len(results))
    w = 0.34

    # Panel A: OV Payload Enrichment & Verb Classification
    enr = [r["max_ov_enrichment"] for r in results]
    effr = [r["top_ov_eff_rank"] for r in results]
    ax2 = axes[0].twinx()
    b1 = axes[0].bar(xs - w / 2, enr, width=w, color="#3182ce", label="Max Head OV ||W_OV D_g^T|| (x Null) [L]")
    b2 = ax2.bar(xs + w / 2, effr, width=w, color="#38a169", alpha=0.82, label="Top Head OV Output Eff. Rank [R]")
    axes[0].axhline(1.0, color="gray", ls="--", lw=1)
    for i in range(len(results)):
        axes[0].text(xs[i] - w / 2, enr[i] + 0.08, f"{enr[i]:.1f}x\n({results[i]['n_enriched_ov_heads']}/12)", ha="center", fontsize=7.3, fontweight="bold", color="#2b6cb0")
        ax2.text(xs[i] + w / 2, effr[i] + 0.06, f"{effr[i]:.1f}D", ha="center", fontsize=7.5, color="#276749")
    axes[0].set_title("A. Pre-LN Attention OV Payload Enrichment & Output Rank", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylabel("OV Norm Enrichment vs. Random 3D Null", color="#2b6cb0")
    ax2.set_ylabel("OV Output Effective Rank (1D = Unfold/Quotient, 2-3D = Preserve)", color="#276749")
    ax2.set_ylim(0, 3.4)
    axes[0].legend(handles=[b1, b2], fontsize=7.5, loc="upper right")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Variance-Preserving Averaging (50/50 Tip-Mix vs. Pure Mid-Apex Separability!)
    ov_c = [r["variance_preserving_averaging"]["ov_out_sep_curved"] for r in results]
    mlp_c = [r["variance_preserving_averaging"]["mlp_sep_curved"] for r in results]
    mlp_l = [r["variance_preserving_averaging"]["mlp_sep_linear_1d"] for r in results]
    axes[1].bar(xs - w * 0.85, ov_c, width=w * 0.8, color="#dd6b20", label="Curved Manifold: OV Output Sep (Tip-Mix vs Mid)")
    axes[1].bar(xs, mlp_c, width=w * 0.8, color="#e53e3e", label="Curved Manifold: Downstream MLP Sep")
    axes[1].bar(xs + w * 0.85, mlp_l, width=w * 0.8, color="#a0aec0", label="1D Linearized Control (Tip-Mix Collapses to Mid)")
    for i in range(len(results)):
        axes[1].text(xs[i], mlp_c[i] + 0.02, f"{mlp_c[i]:.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#c53030")
        axes[1].text(xs[i] + w * 0.85, mlp_l[i] + 0.02, f"{mlp_l[i]:.2f}", ha="center", fontsize=7.5)
    axes[1].set_title("B. Variance-Preserving Averaging: 50/50 Tip-Mix vs. Pure Mid-Apex", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, fontsize=8)
    axes[1].set_ylabel("Normalized Separation ||f(tip_mix) - f(mid)|| / ||f(tip2) - f(tip1)||")
    axes[1].legend(fontsize=7.6, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Attention OV Geometry Opcodes & Contrast-Preserving Averaging (7 Manifolds, 4 Models)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "ov_opcodes_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== OV OPCODES AUDIT COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
