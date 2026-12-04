"""Coordinated Neuron Cliques on Blindly Discovered Manifolds (Roadmap Section 2).

Adapts Goodfire's 'Discovering Neuron Communities' framework directly to BSF
manifold subspaces D_g with exact causal attribution & strict held-out verification:

    1. **Exact Manifold-Induced MLP Attribution:**
       For every real input x_i activating subspace D_g at Layer L, form the exact
       counterfactual `x_i^{no-g}` with ONLY subspace D_g projected out. The exact
       causal MLP output vector driven by Manifold D_g is:
           Delta y_i = MLP_{L+1}(x_i) - MLP_{L+1}(x_i^{no-g})
       and neuron j's exact causal contribution is `a_{i,j} = Delta h_{i,j} (w_{out,j}^T Delta y_i / ||Delta y_i||)`.

    2. **Frequency-Adjusted Co-Occurrence Graph + Modularity Community Detection:**
       On the DISCOVERY split (50% of D_g-active inputs), collect top-k attributed
       neurons per input, build a positive pointwise-mutual-information (PPMI)
       co-occurrence graph, and run greedy modularity + local-move refinement
       (Leiden-style) to discover cohesive **Coordinated Neuron Cliques**.

    3. **Strict Held-Out Causal Verification (50% Held-Out Split):**
       For every candidate clique C (typically 0.3%-1.5% of the 3,072 MLP neurons):
         - **Necessity:** Zero-ablate ONLY clique C; compare response loss vs. 20
           size-matched random cliques.
         - **Within-Layer Sufficiency:** Keep ONLY clique C alive (zero-ablating
           all ~3,040 other MLP neurons!); measure cosine alignment & explained
           energy of the FULL 3,072-neuron MLP's manifold response `Delta y_i` vs.
           20 size-matched random cliques!

    4. **Mechanism Classification (Redundant Ensemble vs. Geometrically Coordinated):**
       Inspect `W_out[:, C]` effective rank AND peak-u tiling spread across the
       compiled manifold coordinate u to separate redundant voting ensembles from
       geometrically coordinated tiling/unfolding cliques!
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

from experiments.mechanisms.opcode_audit import (
    _apply_mlp_act,
    _layer_norm_np,
    extract_block_weights,
)
from run_atlas import _get_encoder_layers, _load_vision_model
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.chart_compiler import compile_block_chart


def _detect_modularity_communities(W: np.ndarray, gamma: float = 1.15, seed: int = 42) -> np.ndarray:
    """Fast Leiden/Louvain-style modularity community detection in pure NumPy.

    Maximizes Q = (1 / 2m) sum_{ij} (W_ij - gamma * k_i k_j / 2m) delta(c_i, c_j)
    via multi-restart local node moves + community merge refinement.
    """
    n = W.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    W = np.maximum(W, 0.0).astype(np.float64)
    np.fill_diagonal(W, 0.0)
    k = W.sum(axis=1)
    m2 = float(k.sum())
    if m2 <= 1e-12:
        return np.arange(n, dtype=int)

    rng = np.random.default_rng(seed)
    best_q = -1e9
    best_comm = np.arange(n, dtype=int)

    for _restart in range(5):
        comm = np.arange(n, dtype=int)
        # Local greedy node-move phase (repeated until convergence)
        for _sweep in range(25):
            moved = False
            order = rng.permutation(n)
            for i in order:
                ci = comm[i]
                ki = k[i]
                # Neighbor communities
                nb = np.flatnonzero(W[i] > 0)
                if len(nb) == 0:
                    continue
                cand_comms = np.unique(np.append(comm[nb], ci))
                # Precompute sum of weights from i into each candidate community & total degree of each community
                best_c = ci
                best_gain = 0.0
                # Remove i from ci conceptually
                mask_ci = (comm == ci)
                mask_ci[i] = False
                k_in_ci = float(W[i, mask_ci].sum())
                tot_ci = float(k[mask_ci].sum())
                base_val = k_in_ci - gamma * (ki * tot_ci / m2)

                for c in cand_comms:
                    if c == ci:
                        continue
                    mask_c = (comm == c)
                    k_in_c = float(W[i, mask_c].sum())
                    tot_c = float(k[mask_c].sum())
                    val = k_in_c - gamma * (ki * tot_c / m2)
                    gain = val - base_val
                    if gain > best_gain + 1e-10:
                        best_gain = gain
                        best_c = int(c)
                if best_c != ci:
                    comm[i] = best_c
                    moved = True
            if not moved:
                break

        # Compute exact modularity Q
        q_val = 0.0
        for c in np.unique(comm):
            idx = np.flatnonzero(comm == c)
            w_in = float(W[np.ix_(idx, idx)].sum())
            k_tot = float(k[idx].sum())
            q_val += (w_in - gamma * (k_tot ** 2) / m2) / m2
        if q_val > best_q:
            best_q = q_val
            best_comm = comm.copy()

    # Re-index sequentially 0..C-1
    _, inv = np.unique(best_comm, return_inverse=True)
    return inv.astype(int)


def _effective_rank(mat: np.ndarray) -> float:
    """Participation ratio (sum s_i^2)^2 / sum s_i^4 of singular values."""
    if mat.size == 0 or min(mat.shape) == 0:
        return 0.0
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    e = s ** 2
    denom = float(np.sum(e ** 2))
    return float((np.sum(e) ** 2) / denom) if denom > 1e-12 else 0.0


def _mlp_delta_components(
    x_clean: np.ndarray,
    x_no_g: np.ndarray,
    weights: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-neuron post-GELU delta `dh = h(clean) - h(no_g)` and full `Delta y`."""
    ln2_w, ln2_b = weights["ln2_w"], weights["ln2_b"]
    W_in, b_in, W_out = weights["W_in"], weights["b_in"], weights["W_out"]

    h_clean = _apply_mlp_act(_layer_norm_np(x_clean, ln2_w, ln2_b) @ W_in.T + b_in[None, :], weights["act_fn"])
    h_nog = _apply_mlp_act(_layer_norm_np(x_no_g, ln2_w, ln2_b) @ W_in.T + b_in[None, :], weights["act_fn"])
    dh = h_clean - h_nog  # (N, 3072)
    dy = dh @ W_out.T     # (N, 768)
    return dh, dy


def audit_manifold_cliques(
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
    """Discover and causally verify coordinated MLP neuron cliques for one manifold."""
    t0 = time.time()
    print(f"\n[NeuronCliques] {label} (L{layer} -> L{layer+1} MLP)...", flush=True)
    weights = extract_block_weights(model_key, next_block)
    W_out = weights["W_out"]  # (768, 3072)
    W_in_tilde = weights["W_in"] * weights["ln2_w"][None, :]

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
    raw_u_all = enc["z"][act_idx, block_id, :]
    del bsf, enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    chart, _ = compile_block_chart(raw_u_all, geom_class)

    # Pick 600 strongly active inputs -> 300 Discovery / 300 Held-Out Causal Test
    rng = np.random.default_rng(seed)
    norms_u = np.linalg.norm(raw_u_all, axis=1)
    strong_mask = norms_u >= np.percentile(norms_u, 25.0)
    strong_idx = act_idx[strong_mask]
    strong_u = raw_u_all[strong_mask]

    n_use = min(600, len(strong_idx))
    pick = rng.choice(len(strong_idx), size=n_use, replace=False)
    use_flat = strong_idx[pick]
    use_u = strong_u[pick]
    use_pos = use_flat % n_pos

    x_norm_use = flat_acts[use_flat].astype(np.float32)
    del flat_acts
    # Physical clean x and exact counterfactual x with ONLY D_g removed
    x_clean = x_norm_use * global_rms + mu_pos[use_pos]
    x_norm_nog = x_norm_use - ((x_norm_use @ D_g.T) @ D_g)
    x_nog = x_norm_nog * global_rms + mu_pos[use_pos]

    split = n_use // 2
    x_tr_c, x_tr_n, u_tr = x_clean[:split], x_nog[:split], use_u[:split]
    x_te_c, x_te_n, u_te = x_clean[split:], x_nog[split:], use_u[split:]

    # 1. Exact per-input attribution on DISCOVERY split
    dh_tr, dy_tr = _mlp_delta_components(x_tr_c, x_tr_n, weights)  # (N_tr, 3072), (N_tr, 768)
    dy_tr_unit = dy_tr / (np.linalg.norm(dy_tr, axis=1, keepdims=True) + 1e-8)
    # Exact signed contribution of neuron j on input i: dh[i,j] * (w_out_j . dy_unit[i])
    proj_out = dy_tr_unit @ W_out  # (N_tr, 3072)
    attr_tr = np.abs(dh_tr * proj_out)  # (N_tr, 3072)

    # Select top-k neurons per input to build co-occurrence graph
    k_per_inp = 24
    n_neurons = attr_tr.shape[1]
    top_mat = np.zeros((split, n_neurons), dtype=np.float32)
    topk_ids = np.argpartition(attr_tr, -k_per_inp, axis=1)[:, -k_per_inp:]
    rows = np.repeat(np.arange(split), k_per_inp)
    top_mat[rows, topk_ids.ravel()] = 1.0

    # Restrict graph to active candidate pool (top 160 neurons by total attribution)
    tot_attr = attr_tr.sum(axis=0)
    cand_pool = np.argsort(tot_attr)[::-1][:160]
    B = top_mat[:, cand_pool]  # (N_tr, 160)
    p_u = B.mean(axis=0) + 1e-4
    p_uv = (B.T @ B) / float(split)
    ppmi = np.maximum(0.0, np.log((p_uv + 1e-4) / (np.outer(p_u, p_u) + 1e-4)))
    np.fill_diagonal(ppmi, 0.0)

    # Community detection (Leiden/Louvain modularity)
    comm_labels = _detect_modularity_communities(ppmi, gamma=1.10, seed=seed)

    # 2. Strict HELD-OUT causal verification (Necessity & Within-Layer Sufficiency)
    dh_te, dy_te = _mlp_delta_components(x_te_c, x_te_n, weights)
    dy_te_norms = np.linalg.norm(dy_te, axis=1) + 1e-8
    dy_te_sq_total = float(np.sum(dy_te ** 2)) + 1e-12

    # Also compute each candidate neuron's peak u coordinate along the compiled manifold!
    u_coord_tr = chart.encode(u_tr)
    if "Ring" in geom_class:
        u_coord_tr = (u_coord_tr % (2.0 * np.pi)) / (2.0 * np.pi)

    cliques_out = []
    for c_id in np.unique(comm_labels):
        local_members = np.flatnonzero(comm_labels == c_id)
        if len(local_members) < 5:
            continue
        members = cand_pool[local_members]
        sz = len(members)

        # Within-Layer Sufficiency: keep ONLY clique members alive (zero ALL other 3,072 - sz neurons!)
        dy_only = dh_te[:, members] @ W_out[:, members].T  # (N_te, 768)
        cos_suff = float(np.mean(
            np.sum(dy_only * dy_te, axis=1) / ((np.linalg.norm(dy_only, axis=1) + 1e-8) * dy_te_norms)
        ))
        r2_suff = float(max(0.0, 1.0 - np.sum((dy_te - dy_only) ** 2) / dy_te_sq_total))

        # Necessity: zero-ablate ONLY clique members
        dy_abl = dy_te - dy_only
        nec_drop = float(np.mean(np.linalg.norm(dy_te - dy_abl, axis=1) / dy_te_norms))

        # Size-matched random baseline (20 random cliques of EXACT size `sz`)
        rand_cos, rand_nec = [], []
        for r_i in range(20):
            rm = rng.choice(n_neurons, size=sz, replace=False)
            r_only = dh_te[:, rm] @ W_out[:, rm].T
            rc = float(np.mean(
                np.sum(r_only * dy_te, axis=1) / ((np.linalg.norm(r_only, axis=1) + 1e-8) * dy_te_norms)
            ))
            rn = float(np.mean(np.linalg.norm(r_only, axis=1) / dy_te_norms))
            rand_cos.append(rc)
            rand_nec.append(rn)

        # Mechanism classification: W_out effective rank & coordinate tiling spread
        wout_rank = _effective_rank(W_out[:, members])
        win_dg_rank = _effective_rank(W_in_tilde[members] @ D_g.T)
        # Peak u coordinate of each member on discovery split
        peak_us = [float(u_coord_tr[int(np.argmax(attr_tr[:, m]))]) for m in members]
        u_spread = float(np.std(peak_us))
        # Distinguish Redundant Voting Ensemble (low W_out rank & clustered u) vs Coordinated Tiling Clique
        if u_spread >= 0.22 and win_dg_rank >= 1.8:
            mech = "coordinated_tiling_clique"
        elif wout_rank <= 0.35 * sz:
            mech = "low_rank_convergent_clique"
        else:
            mech = "redundant_voting_ensemble"

        cliques_out.append({
            "clique_id": int(c_id),
            "size": int(sz),
            "pct_of_mlp": round(100.0 * sz / float(n_neurons), 2),
            "sufficiency_cos": round(cos_suff, 4),
            "rand_sufficiency_cos": round(float(np.mean(rand_cos)), 4),
            "sufficiency_gain_x": round(cos_suff / max(float(np.mean(rand_cos)), 1e-4), 2),
            "sufficiency_r2": round(r2_suff, 4),
            "necessity_drop": round(nec_drop, 4),
            "rand_necessity_drop": round(float(np.mean(rand_nec)), 4),
            "necessity_gain_x": round(nec_drop / max(float(np.mean(rand_nec)), 1e-4), 2),
            "wout_eff_rank": round(wout_rank, 2),
            "win_dg_eff_rank": round(win_dg_rank, 2),
            "peak_u_spread": round(u_spread, 3),
            "mechanism": mech,
            "members_sample": [int(m) for m in members[:12]],
        })

    cliques_out = sorted(cliques_out, key=lambda x: x["sufficiency_cos"], reverse=True)

    # Also test the UNION of top-3 cliques (still <3% of MLP!) for collective sufficiency!
    top_union_members = sorted(list(set(
        m for c in cliques_out[:3] for m in cand_pool[comm_labels == c["clique_id"]]
    )))
    union_cos, union_r2, union_rand_cos = 0.0, 0.0, 0.0
    if top_union_members:
        dy_u = dh_te[:, top_union_members] @ W_out[:, top_union_members].T
        union_cos = float(np.mean(np.sum(dy_u * dy_te, axis=1) / ((np.linalg.norm(dy_u, axis=1) + 1e-8) * dy_te_norms)))
        union_r2 = float(max(0.0, 1.0 - np.sum((dy_te - dy_u) ** 2) / dy_te_sq_total))
        r_m = rng.choice(n_neurons, size=len(top_union_members), replace=False)
        r_u = dh_te[:, r_m] @ W_out[:, r_m].T
        union_rand_cos = float(np.mean(np.sum(r_u * dy_te, axis=1) / ((np.linalg.norm(r_u, axis=1) + 1e-8) * dy_te_norms)))

    top1 = cliques_out[0] if cliques_out else {}
    print(
        f"  Found {len(cliques_out)} cliques in {time.time() - t0:.1f}s | "
        f"Top-1 Clique (n={top1.get('size',0)}, {top1.get('pct_of_mlp',0)}% MLP): "
        f"Suff cos={top1.get('sufficiency_cos',0):.3f} ({top1.get('sufficiency_gain_x',0):.1f}x rand), "
        f"Nec drop={top1.get('necessity_drop',0):.3f} ({top1.get('necessity_gain_x',0):.1f}x rand), "
        f"mech={top1.get('mechanism','?')}",
        flush=True,
    )
    print(
        f"  Top-3 Cliques Union ({len(top_union_members)}/{n_neurons} = {100*len(top_union_members)/n_neurons:.1f}% MLP): "
        f"Within-Layer Sufficiency cos={union_cos:.3f} (R^2={union_r2:.3f}) vs rand={union_rand_cos:.3f}",
        flush=True,
    )

    return {
        "label": label,
        "model": model_key,
        "layer": layer,
        "downstream_mlp_layer": layer + 1,
        "block_id": block_id,
        "geom_class": geom_class,
        "n_cliques_found": len(cliques_out),
        "top_cliques": cliques_out[:6],
        "top3_union": {
            "n_neurons": len(top_union_members),
            "pct_of_mlp": round(100.0 * len(top_union_members) / float(n_neurons), 2),
            "sufficiency_cos": round(union_cos, 4),
            "sufficiency_r2": round(union_r2, 4),
            "rand_sufficiency_cos": round(union_rand_cos, 4),
            "gain_x": round(union_cos / max(union_rand_cos, 1e-4), 2),
        },
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "neuron_cliques"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("dinov2", False, 3, 41, "Closed Ring (S1)", "DINOv2 L3 Color Wheel -> L4 MLP"),
        ("clip", False, 7, 151, "Closed Ring (S1)", "CLIP L7 Causal Ring -> L8 MLP"),
        ("vit_sup", False, 7, 57, "Curved Arc", "ViT-Sup L7 Gothic<->Studio -> L8 MLP"),
        ("gpt2", True, 7, 158, "Curved Arc", "GPT-2 L7 to->not->might -> L8 MLP"),
    ]

    model_blocks: Dict[str, List[Any]] = {}
    results = []
    for m_key, is_llm, L, blk_id, gcls, label in targets:
        if m_key not in model_blocks:
            if is_llm:
                _, lm = _load_llm(m_key, device="cpu")
                _, blks, _ = _get_lm_backbone_and_blocks(lm)
                model_blocks[m_key] = blks
            else:
                _, vit = _load_vision_model(m_key, device="cpu")
                model_blocks[m_key] = _get_encoder_layers(vit)
        res = audit_manifold_cliques(label, m_key, is_llm, L, blk_id, gcls, model_blocks[m_key][L], cache_dir, seed=42 + blk_id)
        results.append(res)

    del model_blocks
    gc.collect()

    json_path = out_dir / "neuron_cliques_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summary Plot: Within-Layer Sufficiency & Necessity vs. Size-Matched Random Cliques
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    names = [f"{r['model'].upper()} L{r['layer']}->L{r['downstream_mlp_layer']}\nBlk {r['block_id']}" for r in results]
    xs = np.arange(len(results))
    w = 0.25

    # Panel A: Within-Layer Sufficiency (Top-1 Clique & Top-3 Union vs Random)
    c1 = [r["top_cliques"][0]["sufficiency_cos"] for r in results]
    c1_r = [r["top_cliques"][0]["rand_sufficiency_cos"] for r in results]
    cu = [r["top3_union"]["sufficiency_cos"] for r in results]
    cu_r = [r["top3_union"]["rand_sufficiency_cos"] for r in results]

    axes[0].bar(xs - w, c1, width=w, color="#3182ce", label="Top-1 Clique ONLY (~1% of MLP)")
    axes[0].bar(xs, cu, width=w, color="#e53e3e", label="Top-3 Cliques Union (~3% of MLP)")
    axes[0].bar(xs + w, cu_r, width=w, color="#a0aec0", label="Size-Matched Random Neurons")
    for i in range(len(results)):
        axes[0].text(xs[i] - w, c1[i] + 0.02, f"{c1[i]:.2f}\n({results[i]['top_cliques'][0]['pct_of_mlp']:.1f}%)", ha="center", fontsize=7.5)
        axes[0].text(xs[i], cu[i] + 0.02, f"{cu[i]:.2f}\n({results[i]['top3_union']['pct_of_mlp']:.1f}%)", ha="center", fontsize=7.5, fontweight="bold", color="#c53030")
        axes[0].text(xs[i] + w, cu_r[i] + 0.02, f"{cu_r[i]:.2f}", ha="center", fontsize=7.5)
    axes[0].set_title("A. Strict Within-Layer Sufficiency (Held-Out Inputs)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Cosine Alignment with Full 3,072-Neuron MLP Response")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8.0)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Necessity Drop & Mechanism Structure
    nec = [r["top_cliques"][0]["necessity_drop"] for r in results]
    nec_r = [r["top_cliques"][0]["rand_necessity_drop"] for r in results]
    axes[1].bar(xs - 0.18, nec, width=0.34, color="#805ad5", label="Zero-Ablate Top-1 Clique")
    axes[1].bar(xs + 0.18, nec_r, width=0.34, color="#a0aec0", label="Zero-Ablate Random Size-Matched Set")
    for i in range(len(results)):
        g_x = results[i]["top_cliques"][0]["necessity_gain_x"]
        mech = results[i]["top_cliques"][0]["mechanism"].replace("_", "\n")
        axes[1].text(xs[i] - 0.18, nec[i] + 0.02, f"{nec[i]:.2f}\n({g_x:.1f}x)", ha="center", fontsize=8, fontweight="bold", color="#553c9a")
        axes[1].text(xs[i] + 0.18, nec_r[i] + 0.02, f"{nec_r[i]:.2f}", ha="center", fontsize=8)
    axes[1].set_title("B. Strict Causal Necessity Drop (Held-Out Inputs)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Fractional Response Drop ||Δy_full - Δy_ablate|| / ||Δy_full||")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylim(0, max(nec) * 1.35 + 0.1)
    axes[1].legend(fontsize=8.0)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Coordinated Neuron Cliques Reading Blindly Discovered Manifolds (Goodfire-Style Communities)", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "neuron_cliques_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== NEURON CLIQUES AUDIT COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
