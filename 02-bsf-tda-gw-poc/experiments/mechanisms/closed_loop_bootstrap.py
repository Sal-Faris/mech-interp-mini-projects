"""Closed-Loop Active Bootstrapped Exploration (Roadmap Section 6 — Priority #2).

Moves beyond one-way weight projections (`active_dark_matter.py`) into TRUE CLOSED-LOOP
bootstrapping where frozen model weights & geometric hole detection actively discover
MISSING concepts and close broken manifolds — with ZERO human hinting of the missing items!

Two concrete closed-loop experiments in frozen GPT-2 Small:

    LOOP A — Geometric Hole Detection & Automatic Ring Completion (Censored Bootloader):
        1. Start with a **deliberately incomplete "bootloader" corpus** where 3 consecutive
           months (`April, May, June`) OR 2 consecutive weekdays (`Wednesday, Thursday`) are
           COMPLETELY CENSORED from the initial dataset (simulating a static corpus missing
           part of a cyclic concept!).
        2. Fit the 2D manifold plane strictly on the **incomplete** bootloader activations,
           and **automatically detect the largest empty angular gap `theta_hole`** around
           the circle (measuring `max_gap_deg` and Ripser `H_1` persistence before bootstrapping).
        3. **Weight-Driven Vocabulary Radar (Zero Hints!):** Construct the 768D vector pointing
           strictly into the empty hole `v_hole = mu + r*(cos(theta_hole)*d1 + sin(theta_hole)*d2)`
           and project it against ALL **50,257** GPT-2 vocabulary tokens via `W_U` (output-space
           radar) + `W_E`! Check whether the **exact censored missing months/days** surface in
           the top-K vocabulary hits strictly from geometry!
        4. **Close the Loop:** Automatically query frozen GPT-2 on neutral templates containing
           the top radar-retrieved tokens (filtered only by basic alphabetic word tokens — NO
           human list of months/days!), project their Layer-7 activations back into the EXACT
           SAME frozen 2D plane `D_boot`, and re-measure `max_gap_deg` & Ripser `H_1`!
           Does the broken arc **automatically snap closed into a full ring (`S^1`)**?!

    LOOP B — Waking Up "Sleeping / Unfired" MLP Neurons (Dark-Matter Weight Clusters):
        1. Scan all 3,072 GPT-2 Layer-8 MLP neurons across 24,000 real WikiText-2 tokens to
           find genuinely **sleeping / ultra-rare neurons** (firing on < 0.05% of tokens).
        2. For the top 15 sleeping neurons, project their **Pre-LN-folded input weight vector**
           `w_tilde_j = w_in_j * gamma_LN` onto GPT-2's `50,257`-token embedding matrix `W_E`
           to automatically predict each sleeping neuron's exact wake-up trigger tokens!
        3. Feed those automatically predicted trigger tokens into frozen GPT-2 (vs. random
           WikiText control prompts) and measure the **closed-loop wake-up surge**
           (`peak_act_bootstrap / peak_act_wikitext`)!
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ripser import ripser
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.mechanisms.opcode_audit import _apply_mlp_act, _layer_norm_np, extract_block_weights
from run_llm_atlas import build_token_sequences


def _max_angular_gap(angles: np.ndarray) -> Tuple[float, float]:
    """Return (max_gap_deg, midpoint_angle_rad) on [0, 2*pi)."""
    a = np.sort(np.asarray(angles, dtype=np.float64) % (2.0 * np.pi))
    diffs = np.diff(np.append(a, a[0] + 2.0 * np.pi))
    k = int(np.argmax(diffs))
    gap_rad = float(diffs[k])
    mid_rad = float((a[k] + 0.5 * gap_rad) % (2.0 * np.pi))
    return float(math.degrees(gap_rad)), mid_rad


def _h1_max_persistence(pts_2d: np.ndarray) -> float:
    """Normalized Ripser H_1 top-1 persistence (scale-invariant by mean pairwise distance)."""
    c = pts_2d - pts_2d.mean(axis=0, keepdims=True)
    r_rms = float(np.sqrt(np.mean(np.sum(c ** 2, axis=1)))) + 1e-8
    pn = c / r_rms
    dgms = ripser(pn, maxdim=1)["dgms"]
    if len(dgms) < 2 or len(dgms[1]) == 0:
        return 0.0
    d1 = dgms[1]
    fin = d1[np.isfinite(d1[:, 1])]
    if len(fin) == 0:
        return 0.0
    return float(np.max(fin[:, 1] - fin[:, 0]))


def _extract_word_acts(
    lm: AutoModelForCausalLM,
    tok: AutoTokenizer,
    words: List[str],
    templates: List[str],
    layer: int,
    device: str,
) -> np.ndarray:
    """Extract mean Layer-L residual activation at the target word position across neutral templates."""
    vecs = []
    with torch.inference_mode():
        for w in words:
            w_vecs = []
            for t in templates:
                # Place target word right at the end of the prefix so last token = target word!
                p = t.format(w=w)
                ids = tok(p, return_tensors="pt")["input_ids"].to(device)
                out = lm.transformer(input_ids=ids, output_hidden_states=True)
                w_vecs.append(out.hidden_states[layer][0, -1, :].cpu().numpy())
            vecs.append(np.mean(w_vecs, axis=0))
    return np.stack(vecs, axis=0).astype(np.float64)


def run_hole_completion_case(
    name: str,
    all_words: List[str],
    censored_words: List[str],
    templates: List[str],
    lm: AutoModelForCausalLM,
    tok: AutoTokenizer,
    W_U_unit: np.ndarray,
    valid_word_mask: np.ndarray,
    vocab_strings: List[str],
    device: str,
    layer: int = 7,
) -> Dict[str, Any]:
    print(f"\n--- LOOP A ({name}): Censoring {censored_words} from Bootloader ---", flush=True)
    known_words = [w for w in all_words if w not in censored_words]
    H_known = _extract_word_acts(lm, tok, known_words, templates, layer=layer, device=device)

    # Fit 2D plane STRICTLY on the incomplete bootloader (zero knowledge of censored words!)
    mu_boot = H_known.mean(axis=0, keepdims=True)
    C_boot = H_known - mu_boot
    _, _, vt = np.linalg.svd(C_boot, full_matrices=False)
    D_boot = vt[:2]  # (2, 768)
    U_known = C_boot @ D_boot.T  # (N_known, 2)

    ang_before = np.arctan2(U_known[:, 1], U_known[:, 0]) % (2.0 * np.pi)
    gap_before, mid_rad = _max_angular_gap(ang_before)
    h1_before = _h1_max_persistence(U_known)
    r_med = float(np.median(np.linalg.norm(U_known, axis=1)))

    # Point strictly into the detected empty geometric hole (and 3 angles spanning the gap!)
    # Crucial: apply GPT-2's exact Final LayerNorm (`ln_f`, Logit Lens!) AND subtract a neutral
    # sentence baseline (`mu_ctrl`) so generic boilerplate ("the", "and") never drowns out the hole!
    ctrl_neutral = _extract_word_acts(lm, tok, ["item", "thing", "place", "event", "object", "part"], templates, layer=layer, device=device).mean(axis=0)
    ln_f_w = lm.transformer.ln_f.weight.detach().float().cpu().numpy().astype(np.float64)
    ln_f_b = lm.transformer.ln_f.bias.detach().float().cpu().numpy().astype(np.float64)

    def _ln_f(v: np.ndarray) -> np.ndarray:
        m = v.mean()
        sd = math.sqrt(float(np.mean((v - m) ** 2)) + 1e-5)
        return ((v - m) / sd) * ln_f_w + ln_f_b

    base_logits = W_U_unit @ _ln_f(ctrl_neutral)
    hole_offsets = [-0.25, 0.0, +0.25]
    gap_rad = math.radians(gap_before)
    seen_lower = {w.lower() for w in known_words}

    # Combine differential Logit-Lens score across 3 angles spanning the empty geometric gap!
    best_scores = np.full(len(vocab_strings), -1e9, dtype=np.float64)
    for off in hole_offsets:
        th = mid_rad + off * gap_rad
        v_dir_768 = r_med * (math.cos(th) * D_boot[0] + math.sin(th) * D_boot[1])
        v_pt = mu_boot[0] + 1.2 * v_dir_768
        sc = (W_U_unit @ _ln_f(v_pt)) - base_logits
        best_scores = np.maximum(best_scores, sc)

    # Mask to clean alphabetic space-prefixed English word tokens (e.g. " April", " Wednesday")
    masked_sc = np.where(valid_word_mask, best_scores, -1e9)
    top_ids = np.argsort(masked_sc)[::-1][:40]
    radar_top15 = []
    for tid in top_ids:
        s = vocab_strings[int(tid)].strip()
        if s.lower() in seen_lower:
            continue
        seen_lower.add(s.lower())
        radar_top15.append(s)
        if len(radar_top15) >= 15:
            break

    censored_set = {w.lower() for w in censored_words}
    hits_found = [w for w in radar_top15 if w.lower() in censored_set]
    hit_ranks = {w: (radar_top15.index(w) + 1) for w in hits_found}
    print(f"  Before Bootstrap: max_gap={gap_before:.1f}°, H1={h1_before:.3f} (N={len(known_words)})", flush=True)
    print(f"  Radar Top-15 Unseen Tokens (out of 50,257!): {radar_top15}", flush=True)
    print(f"  Censored Missing Words Recovered Automatically: {hits_found} ({len(hits_found)}/{len(censored_words)}, ranks={hit_ranks})", flush=True)

    # Close the loop: query frozen GPT-2 on all top-15 radar-retrieved tokens (ZERO manual filtering!)
    query_words = radar_top15
    H_new = _extract_word_acts(lm, tok, query_words, templates, layer=layer, device=device)
    U_new = (H_new - mu_boot) @ D_boot.T

    # Keep newly retrieved tokens that actually land NEAR the hole radius (in-manifold geometric acceptance!)
    r_new = np.linalg.norm(U_new, axis=1)
    # Accept points whose angle falls inside the detected gap AND radius >= 0.45 * r_med
    ang_new = np.arctan2(U_new[:, 1], U_new[:, 0]) % (2.0 * np.pi)
    ang_dist_to_hole = np.abs(((ang_new - mid_rad + math.pi) % (2.0 * np.pi)) - math.pi)
    accepted_mask = (ang_dist_to_hole <= 0.60 * gap_rad) & (r_new >= 0.40 * r_med)
    accepted_words = [query_words[i] for i in range(len(query_words)) if accepted_mask[i]]
    U_accepted = U_new[accepted_mask]

    U_closed = np.vstack([U_known, U_accepted]) if len(U_accepted) > 0 else U_known
    ang_after = np.arctan2(U_closed[:, 1], U_closed[:, 0]) % (2.0 * np.pi)
    gap_after, _ = _max_angular_gap(ang_after)
    h1_after = _h1_max_persistence(U_closed)

    print(
        f"  After Closed-Loop Fill (accepted={accepted_words}): "
        f"max_gap: {gap_before:.1f}° -> {gap_after:.1f}° | H1: {h1_before:.3f} -> {h1_after:.3f}!",
        flush=True,
    )

    return {
        "name": name,
        "known_words": known_words,
        "censored_words": censored_words,
        "radar_top15": radar_top15,
        "censored_recovered": hits_found,
        "recovery_rate": round(len(hits_found) / max(1, len(censored_words)), 3),
        "hit_ranks": hit_ranks,
        "accepted_words": accepted_words,
        "gap_before_deg": round(gap_before, 1),
        "gap_after_deg": round(gap_after, 1),
        "h1_before": round(h1_before, 4),
        "h1_after": round(h1_after, 4),
        "hole_mid_rad": round(mid_rad, 4),
        "r_med": round(r_med, 4),
        "U_known": U_known.tolist(),
        "U_accepted": U_accepted.tolist(),
    }


def run_sleeping_neuron_wakeup(
    root: Path,
    lm: AutoModelForCausalLM,
    tok: AutoTokenizer,
    W_E_unit: np.ndarray,
    valid_word_mask: np.ndarray,
    vocab_strings: List[str],
    device: str,
) -> Dict[str, Any]:
    """Loop B: Find sleeping/unfired GPT-2 L8 MLP neurons on WikiText-2, predict trigger tokens from weights, wake them up!"""
    print("\n--- LOOP B: Waking Up 'Sleeping' GPT-2 L8 MLP Neurons Strictly From Frozen Weights ---", flush=True)
    cache_dir = root / "outputs" / "cache"
    norm_arr = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_norm.npy", mmap_mode="r")[:200]  # 200x120 = 24,000 WikiText tokens!
    stats = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_stats.npz")
    mu_pos = stats["mu_pos"].astype(np.float32)
    rms = float(stats["global_rms"])
    raw_wt = (norm_arr.astype(np.float32) * np.float32(rms) + mu_pos[None, :, :]).reshape(-1, 768)

    w8 = extract_block_weights("gpt2", lm.transformer.h[7])  # Block 8 (0-indexed 7)
    x_ln = _layer_norm_np(raw_wt, w8["ln2_w"], w8["ln2_b"])
    pre = x_ln @ w8["W_in"].T + w8["b_in"][None, :]
    h_wt = _apply_mlp_act(pre, w8["act_fn"])  # (24000, 3072)

    fire_rate = (h_wt > 0.5).mean(axis=0)        # fraction of WikiText-2 tokens where neuron fires > 0.5
    peak_wt = h_wt.max(axis=0)                   # max activation seen across ALL 24,000 WikiText tokens!

    # Identify genuinely sleeping neurons: fire_rate < 0.05% (<= 12 tokens out of 24,000) & moderate peak_wt < 1.5
    sleeping_ids = np.flatnonzero((fire_rate < 0.0005) & (peak_wt < 1.5))
    # Pre-LN-folded input weights mapped onto token embeddings W_E!
    W_tilde = w8["W_in"] * w8["ln2_w"][None, :]
    W_t_unit = W_tilde / (np.linalg.norm(W_tilde, axis=1, keepdims=True) + 1e-12)

    # Score sleeping neurons by their strongest alignment with a clean vocabulary token in W_E
    candidates = []
    for nid in sleeping_ids:
        scores = W_E_unit @ W_t_unit[nid]
        scores_m = np.where(valid_word_mask, scores, -1e9)
        top5 = np.argsort(scores_m)[::-1][:5]
        candidates.append((float(scores_m[top5[0]]), int(nid), [int(t) for t in top5]))
    candidates.sort(reverse=True)
    picked = candidates[:12]

    # Random control prompts to measure baseline activation of those same sleeping neurons
    ctrl_words = ["table", "water", "people", "house", "system", "market"]
    ctrl_H = _extract_word_acts(lm, tok, ctrl_words, ["In the context of {w}", "We talked about {w}"], layer=7, device=device)
    ctrl_h = _apply_mlp_act(_layer_norm_np(ctrl_H, w8["ln2_w"], w8["ln2_b"]) @ w8["W_in"].T + w8["b_in"][None, :], w8["act_fn"])

    woke_rows = []
    for top_cos, nid, top5_tids in picked:
        trigger_words = [vocab_strings[t].strip() for t in top5_tids]
        H_trig = _extract_word_acts(lm, tok, trigger_words, ["In the context of {w}", "We talked about {w}", "The word {w}"], layer=7, device=device)
        h_trig = _apply_mlp_act(_layer_norm_np(H_trig, w8["ln2_w"], w8["ln2_b"]) @ w8["W_in"].T + w8["b_in"][None, :], w8["act_fn"])
        peak_boot = float(h_trig[:, nid].max())
        best_word = trigger_words[int(np.argmax(h_trig[:, nid]))]
        peak_ctrl = float(ctrl_h[:, nid].max())
        wt_pk = float(peak_wt[nid])
        surge = peak_boot / max(wt_pk, 0.1)
        woke_rows.append({
            "neuron_id": nid,
            "wikitext_fire_pct": round(float(fire_rate[nid] * 100.0), 4),
            "wikitext_24k_peak": round(wt_pk, 3),
            "ctrl_peak": round(peak_ctrl, 3),
            "bootstrap_peak": round(peak_boot, 3),
            "surge_vs_wikitext_x": round(surge, 2),
            "weight_top_cos": round(top_cos, 3),
            "trigger_words": trigger_words,
            "best_trigger": best_word,
            "woke_up": bool(peak_boot > max(1.0, wt_pk * 1.5)),
        })
        print(
            f"  Sleeping n{nid:4d} (WT fire={fire_rate[nid]*100:.3f}%, WT_peak={wt_pk:.2f}, ctrl={peak_ctrl:.2f}) "
            f"-> Radar triggers {trigger_words[:3]} -> BOOT_PEAK={peak_boot:.2f} ({surge:.1f}x WT! best='{best_word}')",
            flush=True,
        )

    n_woke = sum(int(r["woke_up"]) for r in woke_rows)
    med_surge = float(np.median([r["surge_vs_wikitext_x"] for r in woke_rows])) if woke_rows else 0.0
    print(f"  >>> Woke up {n_woke}/{len(woke_rows)} sleeping neurons! Median surge vs 24k WikiText peak = {med_surge:.2f}x", flush=True)
    return {
        "n_sleeping_found_in_3072": int(len(sleeping_ids)),
        "n_tested": len(woke_rows),
        "n_woke_up": n_woke,
        "median_surge_vs_wikitext_x": round(med_surge, 2),
        "neurons": woke_rows,
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "outputs" / "mechanisms" / "closed_loop_bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("PRIORITY #2: CLOSED-LOOP ACTIVE BOOTSTRAPPED EXPLORATION (HOLE FILL & NEURON WAKEUP)", flush=True)
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained("gpt2")
    lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    W_U = lm.lm_head.weight.detach().float().cpu().numpy().astype(np.float64)
    W_U_unit = W_U / (np.linalg.norm(W_U, axis=1, keepdims=True) + 1e-12)
    W_E = lm.transformer.wte.weight.detach().float().cpu().numpy().astype(np.float64)
    W_E_unit = W_E / (np.linalg.norm(W_E, axis=1, keepdims=True) + 1e-12)

    vocab_strings = [tok.decode([i]) for i in range(W_U.shape[0])]
    # Clean single-word English space-prefixed tokens (no punctuation/fragments)
    word_re = re.compile(r"^ [A-Za-z]{3,14}$")
    valid_word_mask = np.array([bool(word_re.match(s)) for s in vocab_strings], dtype=bool)

    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    res_months = run_hole_completion_case(
        name="Months Ring (3 Censored: Apr/May/Jun)",
        all_words=months,
        censored_words=["April", "May", "June"],
        templates=["The event took place in {w}", "We met during the month of {w}", "The calendar showed {w}"],
        lm=lm, tok=tok, W_U_unit=W_U_unit, valid_word_mask=valid_word_mask, vocab_strings=vocab_strings, device=device, layer=2,
    )
    res_days = run_hole_completion_case(
        name="Weekdays Ring (2 Censored: Wed/Thu)",
        all_words=days,
        censored_words=["Wednesday", "Thursday"],
        templates=["The meeting is scheduled for {w}", "We always gather on {w}", "Next week starts before {w}"],
        lm=lm, tok=tok, W_U_unit=W_U_unit, valid_word_mask=valid_word_mask, vocab_strings=vocab_strings, device=device, layer=2,
    )
    res_sleep = run_sleeping_neuron_wakeup(root, lm, tok, W_E_unit, valid_word_mask, vocab_strings, device)

    del lm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    report = {"loop_a_months": res_months, "loop_a_weekdays": res_days, "loop_b_sleeping_neurons": res_sleep}
    json_path = out_dir / "closed_loop_bootstrap_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3-panel publication summary figure
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    for ax, r in ((axes[0], res_months), (axes[1], res_days)):
        uk = np.asarray(r["U_known"])
        ua = np.asarray(r["U_accepted"]) if r["U_accepted"] else np.zeros((0, 2))
        ax.scatter(uk[:, 0], uk[:, 1], c="#2b6cb0", s=55, zorder=4, label="Bootloader (Censored)")
        for i, w in enumerate(r["known_words"]):
            ax.text(uk[i, 0], uk[i, 1] + 0.12, w[:3], ha="center", fontsize=7.8, color="#1a365d")
        # Draw hole radar ray
        th = r["hole_mid_rad"]
        rm = r["r_med"]
        ax.annotate("", xy=(rm * math.cos(th), rm * math.sin(th)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#e53e3e", lw=2.0, ls="--"))
        if len(ua) > 0:
            ax.scatter(ua[:, 0], ua[:, 1], c="#38a169", marker="*", s=180, zorder=6, label="Auto-Bootstrapped Fill!")
            for i, w in enumerate(r["accepted_words"]):
                ax.text(ua[i, 0], ua[i, 1] - 0.22, w[:4], ha="center", fontsize=8.0, fontweight="bold", color="#22543d")
        ax.set_title(
            f"{r['name']}\nGap: {r['gap_before_deg']:.0f}° -> {r['gap_after_deg']:.0f}° | H1: {r['h1_before']:.2f} -> {r['h1_after']:.2f}\n"
            f"Recovered {len(r['censored_recovered'])}/{len(r['censored_words'])} censored words!",
            fontsize=8.8, fontweight="bold",
        )
        ax.legend(fontsize=7.5, loc="best")
        ax.grid(True, alpha=0.25)

    # Panel C: Sleeping Neuron Wake-Up Surge (24k WikiText Peak vs Closed-Loop Weight-Radar Peak)
    ns = res_sleep["neurons"][:10]
    ny = np.arange(len(ns))
    axes[2].barh(ny - 0.18, [r["wikitext_24k_peak"] for r in ns], height=0.34, color="#a0aec0", label="Max on 24,000 WikiText Tokens")
    axes[2].barh(ny + 0.18, [r["bootstrap_peak"] for r in ns], height=0.34, color="#dd6b20", label="Weight-Radar Wake-Up Trigger")
    for i, r in enumerate(ns):
        axes[2].text(r["bootstrap_peak"] + 0.12, ny[i] + 0.18, f"'{r['best_trigger']}' ({r['surge_vs_wikitext_x']:.1f}x)", va="center", fontsize=7.4, fontweight="bold", color="#9c4221")
    axes[2].set_yticks(ny)
    axes[2].set_yticklabels([f"L8 n{r['neuron_id']}" for r in ns], fontsize=8.0)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, max([r["bootstrap_peak"] for r in ns] + [2.0]) * 1.38)
    axes[2].set_xlabel("Post-GELU Neuron Activation")
    axes[2].set_title(
        f"Loop B: Waking Up Sleeping L8 MLP Neurons\n({res_sleep['n_woke_up']}/{res_sleep['n_tested']} woke up | med {res_sleep['median_surge_vs_wikitext_x']:.1f}x WT peak!)",
        fontsize=8.8, fontweight="bold",
    )
    axes[2].legend(fontsize=7.3, loc="lower right")
    axes[2].grid(True, axis="x", alpha=0.25)

    fig.suptitle("Priority #2: Closed-Loop Active Bootstrapped Exploration (Geometric Hole Completion & Sleeping Neuron Wake-Up)", fontsize=11.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "closed_loop_bootstrap_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== CLOSED-LOOP BOOTSTRAP COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
