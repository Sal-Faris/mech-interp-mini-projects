"""2-Stage LLM Counterfactual Prompt Funnel (Roadmap Section 8).

Tests the roadmap hypothesis for porting geometric manifold discovery to text LLMs:
    Natural web text mentions structured concepts (days, months, hours, numbers,
    syntactic transitions) "in passing," producing sparse, noisy **spokes** rather
    than smoothly filled manifolds. A **2-Stage Prompting Funnel**:
        Stage 1 — Natural Corpus (WikiText-2): measure raw coverage, circular
                  coherence (R_circ), PCA variance, and H_1 loop persistence of
                  periodic/ordered concepts (Days-of-Week, Months, Numbers 1..12,
                  and blind GPT-2 L7 Blk 158 `to->not->might` tokens).
        Stage 2 — Targeted Minimal-Pair Counterfactual Prompt Funnel: feed clean,
                  matched-context counterfactual prompt templates spanning the
                  full domain (8 diverse templates x all items), extract Layer 5
                  & Layer 7 activations, and measure:
                    (a) Jump in Circularity / Order Coherence (R_circ / Spearman rho)
                    (b) Jump in 2D-PCA Variance Concentration & Smoothness
                    (c) Next-Token Logit Trajectory Smoothness (whether moving
                        around the counterfactual manifold smoothly rotates GPT-2's
                        actual next-token predictions!).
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
from scipy.stats import spearmanr

from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF


def _circular_coherence(pts_2d: np.ndarray, true_angles: np.ndarray) -> float:
    """Measure circular order coherence R_circ in [0, 1] between 2D PCA angles and true cycle."""
    c = pts_2d - pts_2d.mean(axis=0, keepdims=True)
    ang = np.arctan2(c[:, 1], c[:, 0])
    # Check both orientations (+1 and -1)
    r_pos = float(np.abs(np.mean(np.exp(1j * (ang - true_angles)))))
    r_neg = float(np.abs(np.mean(np.exp(1j * (-ang - true_angles)))))
    return max(r_pos, r_neg)


def _pca_2d_metrics(X: np.ndarray, is_cyclic: bool) -> Dict[str, Any]:
    """Compute top-2 PCA variance ratio, circular/monotonic coherence, and 2D coordinates."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, vh = np.linalg.svd(Xc, full_matrices=False)
    tot = float(np.sum(s ** 2)) + 1e-12
    var2 = float(np.sum(s[:2] ** 2) / tot)
    pts2 = Xc @ vh[:2].T  # (K, 2)
    K = len(X)
    if is_cyclic:
        angles = np.linspace(0, 2.0 * np.pi, K, endpoint=False)
        coh = _circular_coherence(pts2, angles)
    else:
        # Order coherence along PC1
        coh = float(abs(spearmanr(np.arange(K), pts2[:, 0]).statistic))
    return {"var2": round(var2, 4), "coherence": round(coh, 4), "pts2": pts2}


@torch.no_grad()
def _extract_prompt_funnel_acts(
    lm,
    tok,
    templates: List[str],
    items: List[str],
    target_layer: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract target-token residual activation & next-token logits across (templates x items)."""
    backbone, blocks, _ = _get_lm_backbone_and_blocks(lm)
    K = len(items)
    T = len(templates)
    d_in = int(lm.config.hidden_size)
    acts_all = np.zeros((T, K, d_in), dtype=np.float32)
    next_probs = np.zeros((K, int(lm.config.vocab_size)), dtype=np.float32)

    for k_i, item in enumerate(items):
        prob_acc = np.zeros(int(lm.config.vocab_size), dtype=np.float64)
        for t_i, tmpl in enumerate(templates):
            prompt = tmpl.format(item=item)
            ids = tok.encode(prompt, return_tensors="pt").to(device)
            # Find the last token position of the prompt (always ends with `{item}`!)
            pos = torch.arange(ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            h = backbone.wte(ids) + backbone.wpe(pos)
            for l_idx, blk in enumerate(blocks, start=1):
                out = blk(h)
                h = out[0] if isinstance(out, tuple) else out
                if l_idx == target_layer:
                    acts_all[t_i, k_i] = h[0, -1].detach().float().cpu().numpy()
            logits = lm.lm_head(backbone.ln_f(h[:, -1, :]))[0]
            prob_acc += torch.softmax(logits.float(), dim=-1).cpu().numpy()
        next_probs[k_i] = (prob_acc / float(T)).astype(np.float32)

    mean_acts = acts_all.mean(axis=0)  # (K, 768) averaged over counterfactual templates
    # Also compute within-item template consistency (mean pairwise cosine across templates)
    consistency = []
    for k_i in range(K):
        M = acts_all[:, k_i, :]
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        sim = Mn @ Mn.T
        consistency.append(float(sim[~np.eye(T, dtype=bool)].mean()))
    return mean_acts, acts_all, next_probs


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "llm_prompt_funnel"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 84, flush=True)
    print("SPRINT 3C: 2-STAGE LLM COUNTERFACTUAL PROMPT FUNNEL (GPT-2 SMALL)", flush=True)
    print("=" * 84, flush=True)

    tok, lm = _load_llm("gpt2", device=device)
    text_path = cache_dir / "wikitext2_raw.txt"
    token_seqs = build_token_sequences(text_path, tok, n_sequences=1600, seq_len=128, seed=42)
    flat_toks = token_seqs[:, 8:].reshape(-1)  # exact 192,000 WikiText-2 tokens!

    # Load cached Layer 7 normalized activations + Blk 158 decoder for blind-manifold Stage 2 test!
    norm7 = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_norm.npy").reshape(-1, 768)
    stats7 = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_stats.npz")
    mu7 = stats7["mu_pos"].mean(axis=0)
    rms7 = float(stats7["global_rms"])
    ckpt7 = torch.load(cache_dir / "atlas_llm_bsf_gpt2_l7_n1600_g256_b3_k6_ep120.pt", map_location="cpu", weights_only=False)
    bsf7 = GrassmannianBSF(768, 256, 3, 6)
    bsf7.load_state_dict(ckpt7["model"])
    D_158 = bsf7.decoder[158].detach().cpu().numpy()  # (3, 768) `to->not->might` arc!
    del bsf7

    # Define 4 test concept families (3 periodic/ordered + 1 blindly-discovered syntactic manifold!)
    families = [
        {
            "name": "Weekdays (Mon..Sun)",
            "layer": 5,
            "is_cyclic": True,
            "items": [" Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday"],
            "templates": [
                "The meeting is scheduled for{item}",
                "She always goes running on{item}",
                "The store is closed every{item}",
                "They arrived in London on{item}",
                "The report will be published on{item}",
                "Next week begins on{item}",
                "He worked late last{item}",
                "The train leaves early on{item}",
            ],
        },
        {
            "name": "Months (Jan..Dec)",
            "layer": 5,
            "is_cyclic": True,
            "items": [
                " January", " February", " March", " April", " May", " June",
                " July", " August", " September", " October", " November", " December",
            ],
            "templates": [
                "The festival takes place in{item}",
                "She was born in{item}",
                "The weather gets different in{item}",
                "The treaty was signed in{item}",
                "Construction started in{item}",
                "The museum reopened in{item}",
                "Sales reached a peak in{item}",
                "They moved to Berlin in{item}",
            ],
        },
        {
            "name": "Counting Numbers (1..12)",
            "layer": 5,
            "is_cyclic": False,
            "items": [f" {i}" for i in range(1, 13)],
            "templates": [
                "Step number{item}",
                "Chapter{item}",
                "There are approximately{item}",
                "The score reached{item}",
                "Item{item}",
                "Level{item}",
                "Page{item}",
                "Round{item}",
            ],
        },
        {
            "name": "Blind L7 Blk 158 (to->not->might)",
            "layer": 7,
            "is_cyclic": False,
            "items": [" to", " in", " of", " not", " never", " can", " will", " would", " should", " could", " may", " might"],
            "templates": [
                "The committee decided{item}",
                "Scientists believe this{item}",
                "The students hoped{item}",
                "Analysts warned it{item}",
                "The engineer knew it{item}",
                "Local residents expect it{item}",
                "Observers noted they{item}",
                "The author suggested we{item}",
            ],
        },
    ]

    results = []
    for fam in families:
        items = fam["items"]
        item_ids = [tok.encode(it, add_special_tokens=False)[0] for it in items]

        # Stage 1: Natural WikiText-2 occurrence counts & raw L7 spoke geometry
        counts_wiki = [int(np.sum(flat_toks == tid)) for tid in item_ids]
        tot_wiki = int(sum(counts_wiki))
        min_wiki = int(min(counts_wiki))
        # Build Stage-1 natural centroids (for items that appear at least once in WikiText-2 L7)
        s1_vecs, s1_valid_idx = [], []
        for idx_k, tid in enumerate(item_ids):
            hits = np.flatnonzero(flat_toks == tid)
            if len(hits) >= 1:
                s1_vecs.append(norm7[hits].mean(axis=0))
                s1_valid_idx.append(idx_k)
        s1_m = _pca_2d_metrics(np.stack(s1_vecs), is_cyclic=fam["is_cyclic"]) if len(s1_vecs) >= 4 else {"var2": 0.0, "coherence": 0.0}

        # Stage 2: Clean Counterfactual Prompt Funnel (8 templates x all items!)
        mean_acts, all_acts, next_probs = _extract_prompt_funnel_acts(
            lm, tok, fam["templates"], items, target_layer=fam["layer"], device=device
        )
        s2_m = _pca_2d_metrics(mean_acts, is_cyclic=fam["is_cyclic"])

        # Measure next-token prediction smoothness along the Stage-2 manifold (adjacent JS/cosine vs far pairs!)
        pn = next_probs / (np.linalg.norm(next_probs, axis=1, keepdims=True) + 1e-8)
        sim_mat = pn @ pn.T
        K = len(items)
        adj_sims = [float(sim_mat[i, (i + 1) % K]) for i in range(K if fam["is_cyclic"] else K - 1)]
        far_sims = [float(sim_mat[i, (i + K // 2) % K]) for i in range(K // 2)]

        # Special projection onto blind BSF Blk 158 subspace if this is Blk 158!
        blk158_proj = None
        if "158" in fam["name"]:
            # Project counterfactual mean activations (normalized with Layer 7 stats) into D_158!
            x_n = (mean_acts - mu7[None, :]) / rms7
            z158 = x_n @ D_158.T  # (12, 3)
            c158 = _pca_2d_metrics(z158, is_cyclic=False)
            blk158_proj = {"subspace_order_rho": c158["coherence"], "subspace_var2": c158["var2"], "z_coords": np.round(z158, 3).tolist()}

        entry = {
            "name": fam["name"],
            "layer": fam["layer"],
            "is_cyclic": fam["is_cyclic"],
            "items": [s.strip() for s in items],
            "stage1_wikitext_total_hits": tot_wiki,
            "stage1_wikitext_min_hits": min_wiki,
            "stage1_wikitext_var2": s1_m["var2"],
            "stage1_wikitext_coherence": s1_m["coherence"],
            "stage2_funnel_var2": s2_m["var2"],
            "stage2_funnel_coherence": s2_m["coherence"],
            "stage2_pts2": np.round(s2_m["pts2"], 4).tolist(),
            "next_token_adj_cos": round(float(np.mean(adj_sims)), 4),
            "next_token_far_cos": round(float(np.mean(far_sims)), 4),
            "blk158_projection": blk158_proj,
        }
        results.append(entry)
        print(
            f"  [{fam['name']:34s}] WikiText hits={tot_wiki:5d} (min={min_wiki:2d}) | "
            f"Stage1 Coh={s1_m['coherence']:.3f} -> Stage2 Funnel Coh={s2_m['coherence']:.3f} | "
            f"Var2: {s1_m['var2']:.3f} -> {s2_m['var2']:.3f} | "
            f"Logit cos adj={entry['next_token_adj_cos']:.3f} vs far={entry['next_token_far_cos']:.3f}",
            flush=True,
        )
        if blk158_proj:
            print(f"    Blind Blk 158 subspace order rho={blk158_proj['subspace_order_rho']:.3f}, var2={blk158_proj['subspace_var2']:.3f}", flush=True)

    del lm, norm7
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    json_path = out_dir / "llm_prompt_funnel_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2x2 Geometry Figure showing the 4 Stage-2 Counterfactual Funnel Manifolds!
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))
    for ax, r in zip(axes.ravel(), results):
        pts = np.array(r["stage2_pts2"])
        K = len(pts)
        cols = plt.cm.hsv(np.linspace(0, 0.92, K)) if r["is_cyclic"] else plt.cm.viridis(np.linspace(0, 1, K))
        # Draw loop or curve polyline
        if r["is_cyclic"]:
            poly = np.vstack([pts, pts[0:1]])
            ax.plot(poly[:, 0], poly[:, 1], "-", color="#4a5568", lw=1.6, alpha=0.6)
        else:
            ax.plot(pts[:, 0], pts[:, 1], "-", color="#4a5568", lw=1.8, alpha=0.65)
        ax.scatter(pts[:, 0], pts[:, 1], c=cols, s=85, edgecolors="black", linewidth=0.7, zorder=4)
        for i, lbl in enumerate(r["items"]):
            ax.annotate(lbl, (pts[i, 0], pts[i, 1]), textcoords="offset points", xytext=(6, 5), fontsize=8.5, fontweight="bold")
        ax.set_title(
            f"{r['name']} (L{r['layer']})\n"
            f"WikiText hits={r['stage1_wikitext_total_hits']} | Coh: S1={r['stage1_wikitext_coherence']:.2f} -> S2={r['stage2_funnel_coherence']:.3f} (Var2={r['stage2_funnel_var2']:.2f})",
            fontsize=9.5, fontweight="bold",
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.25)

    fig.suptitle("2-Stage LLM Counterfactual Prompt Funnel: Filling Out Sparse Natural-Text Spokes in GPT-2", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plot_path = out_dir / "llm_prompt_funnel_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== 2-STAGE LLM PROMPT FUNNEL COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
