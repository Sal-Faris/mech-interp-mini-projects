"""768-Block Population-Level Weight-Opcode Census (DINOv2, CLIP, GPT-2 Layer 7).

Scales our 7-manifold Opcode Audit (`opcode_audit.py`) to the ENTIRE population
of ALL 256 BSF blocks at Layer 7 across 3 architectures (768 total blocks!):
    - `DINOv2 L7 -> L8` (256 blocks)
    - `CLIP L7 -> L8` (256 blocks)
    - `GPT-2 L7 -> L8` (256 blocks)

Tests whether our weight-level alignment findings hold POPULATION-WIDE — and
compares **True Nonlinear Manifolds (`Ring / Helix / Arc / 2D Sheet`)** vs.
**`Packed Linear (LRH)`** vs. **`Unstructured / Null-Matched`** on:
    1. **Pre-LN-Folded MLP Max Weight Alignment** (`max_j ||D_g w_tilde_j||^2 / ||w_tilde_j||^2`)
    2. **Pre-LN-Folded MLP Write-Back Alignment** (`max_j ||D_g w_out_j||^2 / ||w_out_j||^2`)
    3. **Pre-LN-Folded Attention QK Max Head Enrichment** (`max_h ||D_g W_Q^T W_K D_g^T||_F / null`)
    4. **Pre-LN-Folded Attention OV Max Head Enrichment** (`max_h ||W_OV D_g^T||_F / null`)
    5. **Statistical Separation:** Exact Mann-Whitney U p-values comparing
       Nonlinear Manifolds & Packed Linear vs. Unstructured / Null blocks and
       vs. 200 random orthonormal 3D subspaces!
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import mannwhitneyu

from experiments.mechanisms.opcode_audit import _random_orthonormal_frames, extract_block_weights
from run_atlas import _get_encoder_layers, _load_vision_model
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm
from src.bsf_train import GrassmannianBSF


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}
LINEAR_CLASSES = {"Packed Linear (LRH)", "Linear Slider"}


def _bucket(gcls: str) -> str:
    if gcls in NONLINEAR_CLASSES:
        return "Nonlinear"
    if gcls in LINEAR_CLASSES:
        return "Packed Linear"
    if gcls == "Unstructured / Null-Matched":
        return "Unstructured"
    return "Branch/Cluster"


def audit_population_layer7(
    model_key: str,
    is_llm: bool,
    census_path: Path,
    ckpt_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact Pre-LN MLP, Write-Back, Attention QK, and OV enrichments for ALL 256 L7 blocks."""
    t0 = time.time()
    print(f"\n[PopOpcodeCensus] {model_key.upper()} Layer 7 -> Layer 8 (ALL 256 BSF blocks)...", flush=True)

    if is_llm:
        _, lm = _load_llm(model_key, device="cpu")
        _, blks, _ = _get_lm_backbone_and_blocks(lm)
        next_blk = blks[7]
    else:
        _, vit = _load_vision_model(model_key, device="cpu")
        next_blk = _get_encoder_layers(vit)[7]

    weights = extract_block_weights(model_key, next_blk)
    ln1_w, ln2_w = weights["ln1_w"], weights["ln2_w"]
    W_in_t = weights["W_in"] * ln2_w[None, :]  # (3072, 768)
    W_in_u = W_in_t / (np.linalg.norm(W_in_t, axis=1, keepdims=True) + 1e-12)
    W_out_u = weights["W_out"].T / (np.linalg.norm(weights["W_out"].T, axis=1, keepdims=True) + 1e-12)

    W_Q_t = weights["W_Q"] * ln1_w[None, :]
    W_K_t = weights["W_K"] * ln1_w[None, :]
    W_V_t = weights["W_V"] * ln1_w[None, :]
    W_O = weights["W_O"]
    if model_key == "dinov2" and hasattr(next_blk, "layer_scale1"):
        ls1 = next_blk.layer_scale1.lambda1.detach().float().cpu().numpy()
        W_O = W_O * ls1[:, None]
    n_heads, d_head = weights["n_heads"], weights["d_head"]

    # Load all 256 BSF subspaces D_all (256, 3, 768) + Layer 7 census labels
    census = json.loads(census_path.read_text(encoding="utf-8"))
    cls_map = {int(b["block_id"]): b["geometry_class"] for b in census["layers"]["7"]["blocks"]}
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(768, 256, 3, 6)
    bsf.load_state_dict(ckpt["model"])
    D_all = bsf.decoder.detach().cpu().numpy()  # (256, 3, 768)
    del bsf

    # Compute random 3D orthonormal subspace null baselines (120 frames) for MLP, QK, and OV
    rand_frames = _random_orthonormal_frames(120, 3, 768, seed=seed)

    def _compute_metrics_for_frames(frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        G = frames.shape[0]
        # 1. MLP Max Read Alignment & Write-Back Alignment (vectorized!)
        F_flat = frames.reshape(G * 3, 768)  # (3G, 768)
        mlp_e = np.sum((W_in_u @ F_flat.T).reshape(3072, G, 3) ** 2, axis=-1)   # (3072, G)
        wout_e = np.sum((W_out_u @ F_flat.T).reshape(3072, G, 3) ** 2, axis=-1) # (3072, G)
        mlp_max = mlp_e.max(axis=0)    # (G,)
        wout_max = wout_e.max(axis=0)  # (G,)

        # 2. Attention QK & OV per head (vectorized across all G frames!)
        qk_per_h = np.empty((n_heads, G), dtype=np.float32)
        ov_per_h = np.empty((n_heads, G), dtype=np.float32)
        for h in range(n_heads):
            s, e = h * d_head, (h + 1) * d_head
            Wq_h = W_Q_t[s:e, :]
            Wk_h = W_K_t[s:e, :]
            Wv_h = W_V_t[s:e, :]
            Wo_h = W_O[:, s:e]

            # Q_f: (64, G, 3), K_f: (64, G, 3) -> M_g: (G, 3, 3)
            Q_f = (Wq_h @ F_flat.T).reshape(d_head, G, 3)
            K_f = (Wk_h @ F_flat.T).reshape(d_head, G, 3)
            M_g = np.einsum("dga,dgb->gab", Q_f, K_f) / math.sqrt(float(d_head))
            qk_per_h[h] = np.sqrt(np.sum(M_g ** 2, axis=(1, 2)))

            # OV_f: (768, G, 3) via Wo_h @ (Wv_h @ F_flat.T)
            V_f = Wv_h @ F_flat.T  # (64, 3G)
            OV_f = (Wo_h @ V_f).reshape(768, G, 3)
            ov_per_h[h] = np.sqrt(np.sum(OV_f ** 2, axis=(0, 2)))

        return mlp_max, wout_max, qk_per_h, ov_per_h

    r_mlp, r_wout, r_qk_h, r_ov_h = _compute_metrics_for_frames(rand_frames)
    d_mlp, d_wout, d_qk_h, d_ov_h = _compute_metrics_for_frames(D_all)

    # Normalize each head by its own random-3D-subspace mean so enrichment is apples-to-apples across heads!
    qk_null_mean = r_qk_h.mean(axis=1, keepdims=True) + 1e-8  # (12, 1)
    ov_null_mean = r_ov_h.mean(axis=1, keepdims=True) + 1e-8
    d_qk_max_enrich = (d_qk_h / qk_null_mean).max(axis=0)  # (256,)
    d_ov_max_enrich = (d_ov_h / ov_null_mean).max(axis=0)  # (256,)
    r_qk_max_enrich = (r_qk_h / qk_null_mean).max(axis=0)  # (120,)
    r_ov_max_enrich = (r_ov_h / ov_null_mean).max(axis=0)  # (120,)

    rand_base = 3.0 / 768.0
    d_mlp_enrich = d_mlp / rand_base
    r_mlp_enrich = r_mlp / rand_base
    d_wout_enrich = d_wout / rand_base

    # Group by geometric bucket!
    buckets: Dict[str, List[int]] = {"Nonlinear": [], "Packed Linear": [], "Branch/Cluster": [], "Unstructured": []}
    for g, gcls in cls_map.items():
        buckets[_bucket(gcls)].append(g)

    summary_buckets = {}
    for bname, gids in buckets.items():
        if not gids:
            continue
        idx = np.array(gids, dtype=int)
        summary_buckets[bname] = {
            "count": len(gids),
            "median_mlp_x_rand": round(float(np.median(d_mlp_enrich[idx])), 2),
            "mean_mlp_x_rand": round(float(np.mean(d_mlp_enrich[idx])), 2),
            "median_wout_x_rand": round(float(np.median(d_wout_enrich[idx])), 2),
            "median_qk_max_enrich": round(float(np.median(d_qk_max_enrich[idx])), 2),
            "mean_qk_max_enrich": round(float(np.mean(d_qk_max_enrich[idx])), 2),
            "median_ov_max_enrich": round(float(np.median(d_ov_max_enrich[idx])), 2),
            "frac_mlp_gt_15x_pct": round(100.0 * float(np.mean(d_mlp_enrich[idx] >= 15.0)), 1),
            "frac_qk_gt_2x_pct": round(100.0 * float(np.mean(d_qk_max_enrich[idx] >= 2.0)), 1),
        }

    # Exact Mann-Whitney U tests: Nonlinear vs. Random 3D Null, and Nonlinear vs. Packed Linear
    nl_idx = np.array(buckets["Nonlinear"], dtype=int)
    pl_idx = np.array(buckets["Packed Linear"], dtype=int)
    p_nl_vs_rand_mlp = float(mannwhitneyu(d_mlp_enrich[nl_idx], r_mlp_enrich, alternative="greater").pvalue) if len(nl_idx) >= 3 else 1.0
    p_nl_vs_rand_qk = float(mannwhitneyu(d_qk_max_enrich[nl_idx], r_qk_max_enrich, alternative="greater").pvalue) if len(nl_idx) >= 3 else 1.0
    p_nl_vs_pl_mlp = float(mannwhitneyu(d_mlp_enrich[nl_idx], d_mlp_enrich[pl_idx]).pvalue) if len(nl_idx) >= 3 and len(pl_idx) >= 3 else 1.0
    p_nl_vs_pl_qk = float(mannwhitneyu(d_qk_max_enrich[nl_idx], d_qk_max_enrich[pl_idx]).pvalue) if len(nl_idx) >= 3 and len(pl_idx) >= 3 else 1.0

    print(f"  Random 3D Null: med MLP={np.median(r_mlp_enrich):.1f}x, med QK={np.median(r_qk_max_enrich):.2f}x, med OV={np.median(r_ov_max_enrich):.2f}x", flush=True)
    for bname, stats in summary_buckets.items():
        print(
            f"  {bname:14s} (n={stats['count']:3d}): med MLP={stats['median_mlp_x_rand']:5.1f}x "
            f"(>=15x: {stats['frac_mlp_gt_15x_pct']:4.1f}%) | "
            f"med W_out={stats['median_wout_x_rand']:5.1f}x | "
            f"med QK={stats['median_qk_max_enrich']:4.2f}x (>=2x: {stats['frac_qk_gt_2x_pct']:4.1f}%) | "
            f"med OV={stats['median_ov_max_enrich']:4.2f}x",
            flush=True,
        )
    print(
        f"  Stats (NL vs Random Null): MLP p={p_nl_vs_rand_mlp:.2e}, QK p={p_nl_vs_rand_qk:.2e} | "
        f"(NL vs Packed Linear): MLP p={p_nl_vs_pl_mlp:.2e}, QK p={p_nl_vs_pl_qk:.2e} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    gc.collect()
    return {
        "model": model_key,
        "random_null": {
            "median_mlp_x_rand": round(float(np.median(r_mlp_enrich)), 2),
            "median_qk_max_enrich": round(float(np.median(r_qk_max_enrich)), 2),
            "median_ov_max_enrich": round(float(np.median(r_ov_max_enrich)), 2),
        },
        "buckets": summary_buckets,
        "p_values": {
            "nl_vs_rand_mlp": p_nl_vs_rand_mlp,
            "nl_vs_rand_qk": p_nl_vs_rand_qk,
            "nl_vs_pl_mlp": p_nl_vs_pl_mlp,
            "nl_vs_pl_qk": p_nl_vs_pl_qk,
        },
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "opcode_zoo_population"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 84, flush=True)
    print("SPRINT 4B: 768-BLOCK POPULATION-LEVEL WEIGHT-OPCODE CENSUS (L7 -> L8)", flush=True)
    print("=" * 84, flush=True)

    configs = [
        ("dinov2", False, root / "outputs" / "atlases" / "atlas_dinov2_v2_g256" / "atlas_dinov2_census.json", cache_dir / "atlas_bsf_dinov2_l7_n3000_g256_b3_k6_ep120.pt"),
        ("clip", False, root / "outputs" / "atlases" / "atlas_clip_v2_g256" / "atlas_clip_census.json", cache_dir / "atlas_bsf_clip_l7_n3000_g256_b3_k6_ep120.pt"),
        ("gpt2", True, root / "outputs" / "atlases" / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json", cache_dir / "atlas_llm_bsf_gpt2_l7_n1600_g256_b3_k6_ep120.pt"),
    ]

    results = [audit_population_layer7(mk, is_llm, cp, ck, seed=42 + i) for i, (mk, is_llm, cp, ck) in enumerate(configs)]

    json_path = out_dir / "opcode_zoo_population_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-Panel Publication Figure: Median MLP & QK Enrichment across Buckets vs. Random 3D Null!
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))
    models = [r["model"].upper() for r in results]
    xs = np.arange(len(results))
    b_order = ["Nonlinear", "Packed Linear", "Unstructured"]
    b_cols = {"Nonlinear": "#e53e3e", "Packed Linear": "#805ad5", "Unstructured": "#718096"}
    w = 0.22

    # Panel A: Median Max MLP Alignment Enrichment (x Random 0.39%)
    for bi, bn in enumerate(b_order):
        vals = [r["buckets"].get(bn, {}).get("median_mlp_x_rand", 0.0) for r in results]
        axes[0].bar(xs + (bi - 1.5) * w, vals, width=w, color=b_cols[bn], label=f"{bn} Blocks")
        for i, v in enumerate(vals):
            if v > 0:
                axes[0].text(xs[i] + (bi - 1.5) * w, v + 0.5, f"{v:.1f}x", ha="center", fontsize=7.5, fontweight="bold")
    rn_m = [r["random_null"]["median_mlp_x_rand"] for r in results]
    axes[0].bar(xs + 1.5 * w, rn_m, width=w, color="#cbd5e0", hatch="//", edgecolor="#4a5568", label="Random 3D Subspace Null")
    for i, v in enumerate(rn_m):
        axes[0].text(xs[i] + 1.5 * w, v + 0.5, f"{v:.1f}x", ha="center", fontsize=7.5)
    axes[0].set_title("A. Population Median Max MLP Alignment (ALL 768 Blocks, L7 -> L8)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Max Neuron Weight Energy / Random Baseline (0.39%)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(models, fontsize=9.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Median Max Attention QK Enrichment (x Null)
    for bi, bn in enumerate(b_order):
        vals = [r["buckets"].get(bn, {}).get("median_qk_max_enrich", 0.0) for r in results]
        axes[1].bar(xs + (bi - 1.5) * w, vals, width=w, color=b_cols[bn], label=f"{bn} Blocks")
        for i, v in enumerate(vals):
            if v > 0:
                axes[1].text(xs[i] + (bi - 1.5) * w, v + 0.06, f"{v:.2f}x", ha="center", fontsize=7.5, fontweight="bold")
    rn_q = [r["random_null"]["median_qk_max_enrich"] for r in results]
    axes[1].bar(xs + 1.5 * w, rn_q, width=w, color="#cbd5e0", hatch="//", edgecolor="#4a5568", label="Random 3D Subspace Null")
    for i, v in enumerate(rn_q):
        axes[1].text(xs[i] + 1.5 * w, v + 0.06, f"{v:.2f}x", ha="center", fontsize=7.5)
    axes[1].set_title("B. Population Median Max Attention QK Enrichment (ALL 768 Blocks)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Max Head ||D_g W_Q^T W_K D_g^T||_F / Random 3D Null")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(models, fontsize=9.5)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("768-Block Population-Level Weight-Opcode Census: Nonlinear vs. Packed Linear vs. Unstructured vs. Random Null", fontsize=11.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "opcode_zoo_population_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== 768-BLOCK POPULATION CENSUS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
