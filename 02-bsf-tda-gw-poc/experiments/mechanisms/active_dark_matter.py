"""Active Bootstrapped Exploration: "Dark Matter" Radar (Roadmap Section 6).

Tests whether we can read the model's OWN weights around a discovered manifold D_g
to triangulate sleeping or orthogonal partner concepts ("dark matter") WITHOUT
needing to guess them from scratch! Implements 3 concrete weight-driven radars:

    1. **Radar 1 — Missing Attention Keys (`D_g W_Q^T W_K P_perp`):**
       Projects our discovered manifold `D_g` through the top enriched downstream
       Attention QK heads into the orthogonal complement `P_perp = I - D_g^T D_g`.
       The top right singular vectors `v_k in P_perp` are literally the orthogonal
       key directions that Manifold `D_g` is "listening for" across other tokens/patches!
       We measure (a) how strongly those weight-predicted directions overlap OTHER
       discovered BSF blocks vs. unexplained residual "dark matter", and (b) retrieve
       the real dataset exemplars (text tokens / image classes) maximizing `v_k`.

    2. **Radar 2 — Shared MLP AND-Gate Co-Input Partners (`P_perp W_in_tilde[C]^T`):**
       Takes the top Geometric AND-Gate neurons reading `D_g` (discovered in
       `opcode_audit.py`), projects out `D_g` to isolate their orthogonal context
       partner weights `w_ctx = P_perp w_in_j`, extracts the principal co-input
       partner directions via SVD, and identifies which orthogonal BSF blocks and
       real dataset tokens/concepts are wired into the EXACT same AND-gate neurons!

    3. **Radar 3 — Output-Space Radar (`W_U` Unembedding Projection on GPT-2):**
       Projects GPT-2's entire 50,257-token unembedding matrix `W_U` onto our
       discovered Layer-7 (`to->not->might`) and Layer-3 (`Pronoun->Name`) subspaces
       to surface rare or "sleeping" vocabulary tokens strongly aligned with the
       manifold even when absent or ultra-rare in WikiText-2!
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

from experiments.mechanisms.opcode_audit import extract_block_weights
from run_atlas import _get_encoder_layers, _load_vision_model
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF
from src.natural_data import load_imagenette_subset


def _check_direction_vs_bsf_atlas(
    v_unit: np.ndarray,
    D_all: np.ndarray,
    exclude_blk: int,
    census_blocks: Dict[int, str],
) -> Dict[str, Any]:
    """Check whether a weight-predicted orthogonal direction hits a known BSF block or residual dark matter."""
    # Energy in every BSF block: (256,)
    proj = np.einsum("gbd,d->gb", D_all, v_unit)
    ene = np.sum(proj ** 2, axis=1)
    ene[exclude_blk] = 0.0
    best_g = int(np.argmax(ene))
    best_e = float(ene[best_g])
    top5_e = float(np.sum(np.sort(ene)[-5:]))
    # Random unit vector in 768D hits max ~ 0.025 in one 3D block and ~ 0.10 in top-5
    return {
        "best_bsf_block": best_g,
        "best_bsf_class": census_blocks.get(best_g, "unknown"),
        "best_block_energy": round(best_e, 4),
        "top5_blocks_energy": round(top5_e, 4),
        "is_known_block_hit": bool(best_e >= 0.08),
    }


def _top_dataset_exemplars_for_dir(
    v_unit: np.ndarray,
    flat_acts: np.ndarray,
    is_llm: bool,
    entity_names: List[str] | None = None,
    token_ids_flat: np.ndarray | None = None,
    tokenizer=None,
    n_pos: int = 16,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Retrieve the real images/tokens maximally aligned with a weight-predicted radar direction."""
    scores = flat_acts @ v_unit  # (N,)
    top_idx = np.argsort(scores)[::-1][:top_k]
    bot_idx = np.argsort(scores)[:top_k]
    if is_llm and token_ids_flat is not None and tokenizer is not None:
        pos_toks = [repr(tokenizer.decode([int(token_ids_flat[i])])) for i in top_idx]
        neg_toks = [repr(tokenizer.decode([int(token_ids_flat[i])])) for i in bot_idx]
        return {
            "max_score": round(float(scores[top_idx[0]]), 3),
            "min_score": round(float(scores[bot_idx[0]]), 3),
            "top_tokens": pos_toks,
            "bottom_tokens": neg_toks,
        }
    elif entity_names is not None:
        top_classes = [entity_names[int(i // n_pos)] for i in top_idx]
        bot_classes = [entity_names[int(i // n_pos)] for i in bot_idx]
        from collections import Counter
        return {
            "max_score": round(float(scores[top_idx[0]]), 3),
            "min_score": round(float(scores[bot_idx[0]]), 3),
            "top_class_counts": dict(Counter(top_classes).most_common(4)),
            "bottom_class_counts": dict(Counter(bot_classes).most_common(4)),
        }
    return {"max_score": round(float(scores[top_idx[0]]), 3)}


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "active_dark_matter"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_data = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    text_path = cache_dir / "wikitext2_raw.txt"

    targets = [
        ("dinov2", False, 3, 41, "DINOv2 L3 Color Wheel (S1)", root / "outputs" / "atlases" / "atlas_dinov2_v2_g256" / "atlas_dinov2_census.json"),
        ("clip", False, 7, 151, "CLIP L7 Causal Ring (S1)", root / "outputs" / "atlases" / "atlas_clip_v2_g256" / "atlas_clip_census.json"),
        ("gpt2", True, 3, 46, "GPT-2 L3 Pronoun->Name Arc", root / "outputs" / "atlases" / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json"),
        ("gpt2", True, 7, 158, "GPT-2 L7 to->not->might Arc", root / "outputs" / "atlases" / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json"),
    ]

    model_cache: Dict[str, Any] = {}
    results = []
    print("=" * 84, flush=True)
    print("SPRINT 3B: ACTIVE BOOTSTRAPPED EXPLORATION — WEIGHT-DRIVEN DARK-MATTER RADAR", flush=True)
    print("=" * 84, flush=True)

    for mk, is_llm, L, blk_id, label, census_path in targets:
        print(f"\n[DarkMatterRadar] {label} (L{L} -> L{L+1} weights)...", flush=True)
        if mk not in model_cache:
            if is_llm:
                tok, lm = _load_llm(mk, device="cpu")
                _, blks, _ = _get_lm_backbone_and_blocks(lm)
                tseqs = build_token_sequences(text_path, tok, n_sequences=1600, seq_len=128, seed=42)
                wte = lm.transformer.wte.weight.detach().float().cpu().numpy()  # (50257, 768) = tied W_U!
                model_cache[mk] = {"blocks": blks, "tok": tok, "tseqs": tseqs, "W_U": wte}
            else:
                _, vit = _load_vision_model(mk, device="cpu")
                model_cache[mk] = {"blocks": _get_encoder_layers(vit)}

        next_blk = model_cache[mk]["blocks"][L]
        weights = extract_block_weights(mk, next_blk)

        # Load Layer L census classes
        census = json.loads(census_path.read_text(encoding="utf-8"))
        census_cls = {int(b["block_id"]): b["geometry_class"] for b in census["layers"][str(L)]["blocks"]}

        if is_llm:
            norm_path = cache_dir / f"atlas_llm_{mk}_l{L}_n1600_norm.npy"
            ckpt_path = cache_dir / f"atlas_llm_bsf_{mk}_l{L}_n1600_g256_b3_k6_ep120.pt"
        else:
            norm_path = cache_dir / f"atlas_{mk}_l{L}_n3000_norm.npy"
            ckpt_path = cache_dir / f"atlas_bsf_{mk}_l{L}_n3000_g256_b3_k6_ep120.pt"

        norm_arr = np.load(norm_path)
        n_pos, d_in = norm_arr.shape[1], norm_arr.shape[2]
        flat_acts = norm_arr.reshape(-1, d_in)
        del norm_arr

        # Subsample 48k activations for fast exemplar lookup
        rng = np.random.default_rng(42 + blk_id)
        if len(flat_acts) > 48000:
            sub_i = np.sort(rng.choice(len(flat_acts), size=48000, replace=False))
            flat_sub = flat_acts[sub_i]
        else:
            sub_i = np.arange(len(flat_acts))
            flat_sub = flat_acts
        del flat_acts

        tok_flat = None
        if is_llm:
            tseqs = model_cache[mk]["tseqs"][:, 8:].reshape(-1)
            tok_flat = tseqs[sub_i]

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bsf = GrassmannianBSF(d_in, 256, 3, 6)
        bsf.load_state_dict(ckpt["model"])
        D_all = bsf.decoder.detach().cpu().numpy()  # (256, 3, 768)
        D_g = D_all[blk_id]  # (3, 768)
        del bsf

        # Projection matrix onto orthogonal complement P_perp = I - D_g^T D_g
        P_perp = np.eye(d_in, dtype=np.float32) - (D_g.T @ D_g)

        # ------------------------------------------------------------------
        # RADAR 1: Missing Attention Keys  A_h = D_g (W_Q_tilde^(h))^T W_K_tilde^(h) P_perp
        # ------------------------------------------------------------------
        W_Q_t = weights["W_Q"] * weights["ln1_w"][None, :]
        W_K_t = weights["W_K"] * weights["ln1_w"][None, :]
        n_heads, d_head = weights["n_heads"], weights["d_head"]

        # Pick the head with strongest cross-subspace Q->K listening matrix ||A_h||_F
        best_h, best_norm, best_A = 0, -1.0, None
        head_cross_norms = []
        for h in range(n_heads):
            s, e = h * d_head, (h + 1) * d_head
            Wq_h = W_Q_t[s:e, :]
            Wk_h = W_K_t[s:e, :]
            A_h = ((Wq_h @ D_g.T).T @ (Wk_h @ P_perp)) / math.sqrt(float(d_head))  # (3, 768)
            fn = float(np.linalg.norm(A_h, ord="fro"))
            head_cross_norms.append(round(fn, 3))
            if fn > best_norm:
                best_norm, best_h, best_A = fn, h, A_h

        _, s_qk, vh_qk = np.linalg.svd(best_A, full_matrices=False)
        qk_partners = []
        for r_i in range(3):
            v_k = vh_qk[r_i]
            v_k = v_k / (np.linalg.norm(v_k) + 1e-8)
            hit = _check_direction_vs_bsf_atlas(v_k, D_all, blk_id, census_cls)
            ex = _top_dataset_exemplars_for_dir(
                v_k, flat_sub, is_llm=is_llm,
                entity_names=None if is_llm else img_data["class_names"],
                token_ids_flat=tok_flat,
                tokenizer=model_cache[mk].get("tok"),
                n_pos=n_pos, top_k=8,
            )
            qk_partners.append({"sv": round(float(s_qk[r_i]), 3), "atlas_match": hit, "exemplars": ex})

        # ------------------------------------------------------------------
        # RADAR 2: Shared MLP AND-Gate Co-Input Partners (P_perp w_in_tilde[top_neurons])
        # ------------------------------------------------------------------
        W_in_t = weights["W_in"] * weights["ln2_w"][None, :]
        W_unit = W_in_t / (np.linalg.norm(W_in_t, axis=1, keepdims=True) + 1e-12)
        align_g = np.sum((W_unit @ D_g.T) ** 2, axis=1)
        top_and_neurons = np.argsort(align_g)[::-1][:20]
        # Orthogonal partner weights of the top 20 manifold-reading neurons!
        W_partners = W_in_t[top_and_neurons] @ P_perp  # (20, 768)
        _, s_and, vh_and = np.linalg.svd(W_partners, full_matrices=False)
        and_partners = []
        for r_i in range(3):
            v_p = vh_and[r_i]
            v_p = v_p / (np.linalg.norm(v_p) + 1e-8)
            hit = _check_direction_vs_bsf_atlas(v_p, D_all, blk_id, census_cls)
            ex = _top_dataset_exemplars_for_dir(
                v_p, flat_sub, is_llm=is_llm,
                entity_names=None if is_llm else img_data["class_names"],
                token_ids_flat=tok_flat,
                tokenizer=model_cache[mk].get("tok"),
                n_pos=n_pos, top_k=8,
            )
            and_partners.append({"sv": round(float(s_and[r_i]), 3), "atlas_match": hit, "exemplars": ex})

        # ------------------------------------------------------------------
        # RADAR 3: Output-Space Unembedding Radar (GPT-2 W_U -> D_g!)
        # ------------------------------------------------------------------
        unembed_radar = None
        if is_llm:
            W_U = model_cache[mk]["W_U"]  # (50257, 768)
            tok = model_cache[mk]["tok"]
            W_U_unit = W_U / (np.linalg.norm(W_U, axis=1, keepdims=True) + 1e-8)
            proj_u = W_U_unit @ D_g.T  # (50257, 3)
            u_energy = np.sum(proj_u ** 2, axis=1)
            top_u_ids = np.argsort(u_energy)[::-1][:15]
            # Check which of these strongly aligned vocab tokens NEVER appeared in our 192k WikiText-2 sample!
            seen_set = set(int(x) for x in np.unique(model_cache[mk]["tseqs"]))
            unembed_toks = []
            n_sleeping = 0
            for tid in top_u_ids:
                sleeping = int(tid) not in seen_set
                n_sleeping += int(sleeping)
                unembed_toks.append({
                    "token": repr(tok.decode([int(tid)])),
                    "energy": round(float(u_energy[tid]), 4),
                    "sleeping_in_wikitext": sleeping,
                })
            unembed_radar = {
                "max_vocab_energy": round(float(u_energy[top_u_ids[0]]), 4),
                "enrichment_vs_rand": round(float(u_energy[top_u_ids[0]]) / (3.0 / 768.0), 1),
                "n_sleeping_in_top15": n_sleeping,
                "top15_vocab_tokens": unembed_toks,
            }

        print(
            f"  [Radar 1 QK Keys] Best Head h={best_h} (||A_h||={best_norm:.2f}): "
            f"sv1 hits Blk {qk_partners[0]['atlas_match']['best_bsf_block']} [{qk_partners[0]['atlas_match']['best_bsf_class']}] "
            f"(E={qk_partners[0]['atlas_match']['best_block_energy']*100:.1f}%)",
            flush=True,
        )
        print(
            f"  [Radar 2 AND-Gate Partners] sv1 hits Blk {and_partners[0]['atlas_match']['best_bsf_block']} "
            f"[{and_partners[0]['atlas_match']['best_bsf_class']}] "
            f"(E={and_partners[0]['atlas_match']['best_block_energy']*100:.1f}%, top5={and_partners[0]['atlas_match']['top5_blocks_energy']*100:.1f}%)",
            flush=True,
        )
        if is_llm:
            print(f"    QK sv1 top tokens: {qk_partners[0]['exemplars']['top_tokens'][:6]}", flush=True)
            print(f"    AND sv1 top tokens: {and_partners[0]['exemplars']['top_tokens'][:6]}", flush=True)
            print(
                f"  [Radar 3 W_U Unembed] max_E={unembed_radar['max_vocab_energy']*100:.1f}% "
                f"({unembed_radar['enrichment_vs_rand']:.1f}x rand) | Sleeping tokens in top-15: {unembed_radar['n_sleeping_in_top15']}/15 | "
                f"Top: {[t['token'] for t in unembed_radar['top15_vocab_tokens'][:6]]}",
                flush=True,
            )
        else:
            print(f"    QK sv1 top classes: {qk_partners[0]['exemplars']['top_class_counts']}", flush=True)
            print(f"    AND sv1 top classes: {and_partners[0]['exemplars']['top_class_counts']}", flush=True)

        results.append({
            "label": label,
            "model": mk,
            "layer": L,
            "block_id": blk_id,
            "radar1_missing_qk_keys": {"best_head": best_h, "cross_norm": round(best_norm, 3), "partners": qk_partners},
            "radar2_and_gate_partners": {"top_sv_ratio": round(float(s_and[0] / (np.mean(s_and) + 1e-8)), 2), "partners": and_partners},
            "radar3_unembedding": unembed_radar,
        })

    del model_cache
    gc.collect()

    json_path = out_dir / "active_dark_matter_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary Bar Plot: How much of Radar 1 (QK Keys) & Radar 2 (AND-Gate Partners) lands in Known BSF Blocks vs Dark Matter!
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    names = [f"{r['model'].upper()} L{r['layer']}\nBlk {r['block_id']}" for r in results]
    xs = np.arange(len(results))
    w = 0.34

    qk_top1 = [r["radar1_missing_qk_keys"]["partners"][0]["atlas_match"]["best_block_energy"] * 100.0 for r in results]
    and_top1 = [r["radar2_and_gate_partners"]["partners"][0]["atlas_match"]["best_block_energy"] * 100.0 for r in results]
    axes[0].bar(xs - w / 2, qk_top1, width=w, color="#dd6b20", label="Radar 1: Top Missing QK Key (sv1)")
    axes[0].bar(xs + w / 2, and_top1, width=w, color="#805ad5", label="Radar 2: Top MLP AND-Gate Partner (sv1)")
    axes[0].axhline(2.5, color="gray", ls="--", lw=1.2, label="Random 768D Vector Max Block (~2.5%)")
    for i in range(len(results)):
        axes[0].text(xs[i] - w / 2, qk_top1[i] + 0.8, f"{qk_top1[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#9c4221")
        axes[0].text(xs[i] + w / 2, and_top1[i] + 0.8, f"{and_top1[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#553c9a")
    axes[0].set_title("A. Do Weight-Predicted Partners Hit Known BSF Blocks or Dark Matter?", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Energy of Partner Vector Inside Single Best BSF Block (%)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    qk_top5 = [r["radar1_missing_qk_keys"]["partners"][0]["atlas_match"]["top5_blocks_energy"] * 100.0 for r in results]
    and_top5 = [r["radar2_and_gate_partners"]["partners"][0]["atlas_match"]["top5_blocks_energy"] * 100.0 for r in results]
    axes[1].bar(xs - w / 2, qk_top5, width=w, color="#dd6b20", label="Radar 1: Top-5 BSF Blocks Captured (%)")
    axes[1].bar(xs + w / 2, and_top5, width=w, color="#805ad5", label="Radar 2: Top-5 BSF Blocks Captured (%)")
    axes[1].axhline(10.0, color="gray", ls="--", lw=1.2, label="Random 768D Vector Top-5 (~10%)")
    for i in range(len(results)):
        axes[1].text(xs[i] - w / 2, qk_top5[i] + 1.0, f"{qk_top5[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#9c4221")
        axes[1].text(xs[i] + w / 2, and_top5[i] + 1.0, f"{and_top5[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#553c9a")
    axes[1].set_title("B. Top-5 Subspace Concentration of Discovered Orthogonal Partners", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Cumulative Energy in Top-5 Orthogonal BSF Blocks (%)")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Active Bootstrapped Exploration: Weight-Driven Dark-Matter Radar (QK Keys & MLP AND-Gate Partners)", fontsize=11.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "active_dark_matter_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== ACTIVE DARK-MATTER RADAR COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
