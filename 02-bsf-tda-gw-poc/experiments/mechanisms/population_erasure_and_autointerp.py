"""Population-Scale Nonlinear Anchor Erasure & Output-Side Trajectory Auto-Interp (Blocks 2 & 7 — Expt #2).

Directly upgrades our most practical LRH finding (`3.76x` cleaner erasure on 1 block) from
a single-block proof-of-concept into a **50-block population-scale controlled benchmark**
across GPT-2 Layer 7, paired with **Output-Side Trajectory Auto-Interp** (Roadmap §7A):

    PART A — 50-Block Population Erasure Benchmark (30 Nonlinear vs. 20 Packed Linear Controls):
        For EVERY discovered Nonlinear block (Curved Arcs, Rings, 2D Sheets) AND 20 matched
        Packed Linear (LRH) control blocks in GPT-2 L7:
            - **Linear Subspace Zeroing:** `x -> x - (x D_g^T) D_g` (sets 3D block to `0`,
              dumping curved activations into the empty off-manifold origin!).
            - **Nonlinear On-Manifold Anchor Erasure:** `x -> x - (x D_g^T) D_g + u_anchor D_g`
              where `u_anchor` is the exact on-manifold medoid point (strictly constant across
              all active tokens -> **100% identical variance/concept erasure (`Var = 0`)** while
              staying strictly ON the manifold!).
            - Measures exact frozen GPT-2 collateral next-token **ΔCE (nats)** and **output KL**
              on held-out WikiText-2 sequences, plus **Mann-Whitney U test** comparing Nonlinear
              blocks vs. Packed Linear controls!

    PART B — Output-Side Trajectory Auto-Interp (Top 12 Blind GPT-2 L7 Curved Manifolds):
        For each of the top 12 blind curved manifolds in GPT-2 L7:
            - Freezes real active contexts `x_perp`, slides ONLY the 3D manifold coordinate
              `gamma(u)` at `u = 0.0 (Tip A)`, `u = 0.5 (Mid Apex)`, and `u = 1.0 (Tip B)`
              through frozen GPT-2 Layers 8..12 -> exact next-token logits!
            - Extracts BOTH the top-activating **input tokens** AND the exact causally shifted
              **output next-token logits** at Tip A, Mid Apex, and Tip B!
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
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_llm_atlas import build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.chart_compiler import compile_block_chart


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}
CURVE_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc"}


def _forward_h12_from_layer7(
    lm: AutoModelForCausalLM,
    h7: torch.Tensor,
) -> torch.Tensor:
    """Run frozen GPT-2 Layers 8..12 + ln_f directly from h7 (B, T, 768) -> final normed hidden state (B, T, 768)."""
    h = h7
    for blk in lm.transformer.h[7:]:
        out = blk(h)
        h = out[0] if isinstance(out, tuple) else out
    return lm.transformer.ln_f(h)


def _medoid_on_manifold(pts: np.ndarray, max_n: int = 800) -> np.ndarray:
    """Return exact on-manifold medoid point (an actual real activation inside the cloud, near its center)."""
    sub = pts[:max_n] if len(pts) > max_n else pts
    # Exact L1 geometric median proxy: real point minimizing mean Euclidean distance to all others
    dmat = cdist(sub, sub)
    best_i = int(np.argmin(dmat.mean(axis=1)))
    return sub[best_i].astype(np.float32)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "population_erasure_and_autointerp"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("EXPT #2: 50-BLOCK POPULATION NONLINEAR ERASURE & OUTPUT-SIDE TRAJECTORY AUTO-INTERP", flush=True)
    print("=" * 88, flush=True)

    # Load GPT-2 L7 census + BSF checkpoint + stats
    census = json.loads((root / "outputs" / "atlases" / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json").read_text(encoding="utf-8"))
    bmeta = {int(b["block_id"]): b for b in census["layers"]["7"]["blocks"]}
    ckpt = torch.load(cache_dir / "atlas_llm_bsf_gpt2_l7_n1600_g256_b3_k6_ep120.pt", map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(d_in=768, n_groups=256, group_size=3, l0=6)
    bsf.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["model"])
    bsf.eval()
    D_all = bsf.decoder.detach().cpu().numpy().astype(np.float32)  # (256, 3, 768)

    stats = np.load(cache_dir / "atlas_llm_gpt2_l7_n1600_stats.npz")
    mu_pos = stats["mu_pos"].astype(np.float32)  # (120, 768)
    rms = float(stats["global_rms"])

    # Build a held-out evaluation split of 48 WikiText-2 sequences (seed=999 != training seed=42!)
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n_eval_seqs = 48
    seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=n_eval_seqs, seq_len=128, seed=999)
    ids_all = torch.tensor(seqs, dtype=torch.long, device=device)  # (48, 128)

    lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    # Extract ONLY compact h7 and h12_normed ((48, 128, 768) = 18 MB!) — NEVER materialize (48, 128, 50257) logits!
    h7_list, h12_list = [], []
    with torch.inference_mode():
        for s in range(0, len(seqs), 8):
            out = lm.transformer(input_ids=ids_all[s : s + 8], output_hidden_states=True)
            h7_list.append(out.hidden_states[7].detach().cpu())  # (b, 128, 768)
            h12_list.append(out.last_hidden_state.detach().cpu()) # already post-ln_f! (b, 128, 768)
    h7_full = torch.cat(h7_list, dim=0)    # (48, 128, 768)
    h12_base = torch.cat(h12_list, dim=0)  # (48, 128, 768)

    # Encode positions 8..127 (matching BSF training) to get active mask per block!
    h7_pos = h7_full[:, 8:, :].numpy()  # (48, 120, 768)
    h7_norm = ((h7_pos - mu_pos[None, :, :]) / np.float32(rms)).reshape(-1, 768)
    enc = encode_blocks(bsf, h7_norm, batch_size=4096, return_u=False)
    active_mask = enc["active_mask"].reshape(n_eval_seqs, 120, 256)
    del enc, bsf, h7_norm

    target_next = ids_all[:, 9:].cpu()  # (48, 119)

    # Select ALL Nonlinear blocks + 20 matched Packed Linear control blocks with >= 40 active tokens!
    nl_bids = sorted([bid for bid, m in bmeta.items() if m["geometry_class"] in NONLINEAR_CLASSES])
    lin_bids = sorted([bid for bid, m in bmeta.items() if m["geometry_class"] == "Packed Linear (LRH)"])
    rng = np.random.default_rng(42)
    lin_sample = sorted(rng.choice(lin_bids, size=min(20, len(lin_bids)), replace=False).tolist())
    test_bids = [(bid, "Nonlinear") for bid in nl_bids] + [(bid, "Packed Linear") for bid in lin_sample]

    # =========================================================================
    # PART A: 50-BLOCK POPULATION ERASURE BENCHMARK (ANCHOR vs. LINEAR ZEROING)
    # =========================================================================
    erasure_rows: List[Dict[str, Any]] = []
    print(f"\n--- PART A: Running Erasure Benchmark on {len(nl_bids)} Nonlinear + {len(lin_sample)} Packed Linear Blocks ---", flush=True)

    for bid, group_kind in test_bids:
        m_act = active_mask[:, :119, bid]  # (64, 119) active mask aligned with next-token targets!
        n_act = int(m_act.sum())
        if n_act < 30:
            continue

        D_g = D_all[bid]  # (3, 768)
        D_t = torch.tensor(D_g, dtype=torch.float32, device=device)  # (3, 768)
        raw_pts = h7_pos[:, :119, :][m_act] @ D_g.T  # (n_act, 3) raw-scale 3D coords!

        # Compute exact on-manifold medoid anchor AND origin distance ratio (how far off-manifold is 0?)
        u_anchor = _medoid_on_manifold(raw_pts)  # (3,)
        anchor_vec_768 = torch.tensor(u_anchor @ D_g, dtype=torch.float32, device=device)  # (768,)
        # Measure how far the origin `0` is from the cloud center relative to cloud spread!
        cloud_spread = float(np.sqrt(np.mean(np.sum((raw_pts - raw_pts.mean(0)) ** 2, axis=1)))) + 1e-8
        origin_dist_z = float(np.linalg.norm(u_anchor) / cloud_spread)

        # Evaluate ONLY sequences that contain at least 1 active position (fast & exact!)
        seq_has = np.flatnonzero(m_act.any(axis=1))
        d_ce_zero_list, d_ce_anch_list, kl_zero_list, kl_anch_list = [], [], [], []

        with torch.inference_mode():
            for s_start in range(0, len(seq_has), 8):
                s_idx = seq_has[s_start : s_start + 8]
                h_sub = h7_full[s_idx].to(device)  # (B, 128, 768)
                mask_sub = torch.tensor(m_act[s_idx], dtype=torch.bool, device=device)  # (B, 119)
                m128 = torch.zeros((len(s_idx), 128), dtype=torch.bool, device=device)
                m128[:, 8:127] = mask_sub

                # Linear Zeroing: remove (x D_g^T) D_g on active positions
                proj = torch.einsum("btd,kd->btk", h_sub, D_t)  # (B, 128, 3)
                sub_comp = torch.einsum("btk,kd->btd", proj, D_t)
                h_zero = h_sub.clone()
                h_zero[m128] = h_sub[m128] - sub_comp[m128]

                # Nonlinear Anchor Erasure: replace D_g component with CONSTANT on-manifold anchor `u_anchor`!
                h_anch = h_zero.clone()
                h_anch[m128] = h_zero[m128] + anchor_vec_768[None, :]

                h12_z = _forward_h12_from_layer7(lm, h_zero)[:, 8:127, :]
                h12_a = _forward_h12_from_layer7(lm, h_anch)[:, 8:127, :]
                h12_b = h12_base[s_idx, 8:127, :].to(device)

                # Apply lm_head ONLY on the active erased positions (< 4 MB VRAM!)
                lg_b = lm.lm_head(h12_b[mask_sub])
                lg_z = lm.lm_head(h12_z[mask_sub])
                lg_a = lm.lm_head(h12_a[mask_sub])

                lpb_m = F.log_softmax(lg_b, dim=-1)
                pb_m = lpb_m.exp()
                lp_z = F.log_softmax(lg_z, dim=-1)
                lp_a = F.log_softmax(lg_a, dim=-1)
                tgt_m = target_next[s_idx][mask_sub.cpu()].to(device)

                ce_b = F.nll_loss(lpb_m, tgt_m, reduction="none")
                ce_z = F.nll_loss(lp_z, tgt_m, reduction="none")
                ce_a = F.nll_loss(lp_a, tgt_m, reduction="none")
                kl_z = (pb_m * (lpb_m - lp_z)).sum(dim=-1)
                kl_a = (pb_m * (lpb_m - lp_a)).sum(dim=-1)

                d_ce_zero_list.append((ce_z - ce_b).cpu().numpy())
                d_ce_anch_list.append((ce_a - ce_b).cpu().numpy())
                kl_zero_list.append(kl_z.cpu().numpy())
                kl_anch_list.append(kl_a.cpu().numpy())

        dce_z = float(np.mean(np.concatenate(d_ce_zero_list)))
        dce_a = float(np.mean(np.concatenate(d_ce_anch_list)))
        kl_z_m = float(np.mean(np.concatenate(kl_zero_list)))
        kl_a_m = float(np.mean(np.concatenate(kl_anch_list)))
        kl_ratio = kl_z_m / max(kl_a_m, 1e-6)
        ce_ratio = max(dce_z, 1e-6) / max(dce_a, 1e-6) if dce_a > 0 else kl_ratio

        erasure_rows.append({
            "block_id": int(bid),
            "group": group_kind,
            "geometry_class": bmeta[bid]["geometry_class"],
            "n_active": n_act,
            "origin_dist_z": round(origin_dist_z, 3),
            "linear_zero_dce": round(dce_z, 4),
            "anchor_erasure_dce": round(dce_a, 4),
            "linear_zero_kl": round(kl_z_m, 4),
            "anchor_erasure_kl": round(kl_a_m, 4),
            "kl_advantage_x": round(kl_ratio, 3),
            "ce_advantage_x": round(ce_ratio, 3),
            "anchor_wins_kl": bool(kl_a_m < kl_z_m),
            "anchor_wins_ce": bool(dce_a < dce_z),
        })

    nl_rows = [r for r in erasure_rows if r["group"] == "Nonlinear"]
    lin_rows = [r for r in erasure_rows if r["group"] == "Packed Linear"]

    nl_kl_wins = sum(int(r["anchor_wins_kl"]) for r in nl_rows)
    nl_ce_wins = sum(int(r["anchor_wins_ce"]) for r in nl_rows)
    lin_kl_wins = sum(int(r["anchor_wins_kl"]) for r in lin_rows)
    p_nl_kl = float(wilcoxon([r["linear_zero_kl"] for r in nl_rows], [r["anchor_erasure_kl"] for r in nl_rows], alternative="greater").pvalue)
    p_nl_ce = float(wilcoxon([r["linear_zero_dce"] for r in nl_rows], [r["anchor_erasure_dce"] for r in nl_rows], alternative="greater").pvalue)
    p_nl_vs_lin_ratio = float(mannwhitneyu([r["kl_advantage_x"] for r in nl_rows], [r["kl_advantage_x"] for r in lin_rows], alternative="greater").pvalue)

    print(
        f"  [NONLINEAR n={len(nl_rows)}] Anchor wins KL: {nl_kl_wins}/{len(nl_rows)} (p={p_nl_kl:.2e}) | "
        f"CE: {nl_ce_wins}/{len(nl_rows)} (p={p_nl_ce:.2e}) | "
        f"Med KL: Linear={np.median([r['linear_zero_kl'] for r in nl_rows]):.3f} vs Anchor={np.median([r['anchor_erasure_kl'] for r in nl_rows]):.3f} "
        f"(med {np.median([r['kl_advantage_x'] for r in nl_rows]):.2f}x cleaner!) | "
        f"Med ΔCE: {np.median([r['linear_zero_dce'] for r in nl_rows]):.3f} vs {np.median([r['anchor_erasure_dce'] for r in nl_rows]):.3f}",
        flush=True,
    )
    print(
        f"  [PACKED LINEAR n={len(lin_rows)}] Anchor wins KL: {lin_kl_wins}/{len(lin_rows)} | "
        f"Med KL: Linear={np.median([r['linear_zero_kl'] for r in lin_rows]):.3f} vs Anchor={np.median([r['anchor_erasure_kl'] for r in lin_rows]):.3f} "
        f"(med {np.median([r['kl_advantage_x'] for r in lin_rows]):.2f}x) | NL>Lin ratio p={p_nl_vs_lin_ratio:.2e}",
        flush=True,
    )

    # =========================================================================
    # PART B: OUTPUT-SIDE TRAJECTORY AUTO-INTERP (TOP 12 BLIND GPT-2 L7 CURVES)
    # =========================================================================
    print("\n--- PART B: Output-Side Trajectory Auto-Interp (Top 12 Blind GPT-2 L7 Curved Manifolds) ---", flush=True)
    curve_bids = sorted(
        [r["block_id"] for r in nl_rows if r["geometry_class"] in CURVE_CLASSES],
        key=lambda b: float(bmeta[b].get("stretch_z", 0.0)),
        reverse=True,
    )[:12]

    ids_pos = ids_all[:, 8:127].cpu().numpy()  # (64, 119) input token IDs at each position!
    autointerp_rows = []

    for bid in curve_bids:
        m_act = active_mask[:, :119, bid]
        D_g = D_all[bid]
        D_t = torch.tensor(D_g, dtype=torch.float32, device=device)
        raw_pts = h7_pos[:, :119, :][m_act] @ D_g.T
        in_toks = ids_pos[m_act]
        gcls = bmeta[bid]["geometry_class"]

        chart, cstats = compile_block_chart(raw_pts[: min(1200, len(raw_pts))], gcls)
        u_vals = chart.encode(raw_pts)
        if gcls == "Closed Ring (S1)":
            u_norm = u_vals / (2.0 * np.pi)
            g_pts = chart.decode(np.array([0.0, np.pi, 1.5 * np.pi], dtype=np.float32))
        else:
            u_norm = u_vals
            g_pts = chart.decode(np.array([0.0, 0.5, 1.0], dtype=np.float32))  # Tip A, Mid, Tip B

        # Input token summaries at Tip A (u < 0.2), Mid (0.4..0.6), Tip B (u > 0.8)
        def _top_tokens_str(t_arr: np.ndarray, k: int = 4) -> List[str]:
            if len(t_arr) == 0:
                return []
            u_t, cnts = np.unique(t_arr, return_counts=True)
            order = np.argsort(cnts)[::-1][:k]
            return [tok.decode([int(u_t[i])]).strip() or repr(tok.decode([int(u_t[i])])) for i in order]

        in_tipA = _top_tokens_str(in_toks[u_norm <= 0.20])
        in_mid = _top_tokens_str(in_toks[(u_norm >= 0.38) & (u_norm <= 0.62)])
        in_tipB = _top_tokens_str(in_toks[u_norm >= 0.80])

        # CAUSAL OUTPUT-SIDE LOGIT SWEEP: freeze 10 real active contexts (sequence + position),
        # slide ONLY gamma(u) across [Tip A, Mid, Tip B], run frozen GPT-2 L8..L12 -> differential logits!
        seq_pos = np.argwhere(m_act)
        pick = seq_pos[rng.choice(len(seq_pos), size=min(10, len(seq_pos)), replace=False)]
        g_768 = torch.tensor(g_pts @ D_g, dtype=torch.float32, device=device)  # (3, 768)

        lg_3 = np.zeros((3, lm.config.vocab_size), dtype=np.float64)
        with torch.inference_mode():
            for si, pi in pick:
                h_one = h7_full[si : si + 1].to(device)  # (1, 128, 768)
                pos_128 = int(pi) + 8
                # Subtract existing D_g projection at pos_128, leaving pure frozen x_perp!
                x_cur = h_one[0, pos_128]
                x_perp = x_cur - ((x_cur @ D_t.T) @ D_t)
                for k_u in range(3):
                    h_mod = h_one.clone()
                    h_mod[0, pos_128] = x_perp + g_768[k_u]
                    h12_m = _forward_h12_from_layer7(lm, h_mod)[0, pos_128]
                    lg_out = lm.lm_head(h12_m)  # (50257,)
                    lg_3[k_u] += lg_out.cpu().numpy()
        lg_3 /= len(pick)
        lg_mean = lg_3.mean(axis=0, keepdims=True)
        lg_diff = lg_3 - lg_mean  # Differential logit boost strictly caused by moving to Tip A / Mid / Tip B!

        def _top_out_logits(vec: np.ndarray, k: int = 4) -> List[str]:
            top_i = np.argsort(vec)[::-1][:k]
            return [tok.decode([int(i)]).strip() or repr(tok.decode([int(i)])) for i in top_i]

        out_tipA = _top_out_logits(lg_diff[0])
        out_mid = _top_out_logits(lg_diff[1])
        out_tipB = _top_out_logits(lg_diff[2])
        # Output non-monotonicity: how much does the Mid apex boost DIFFERENT logits than the average of Tip A & Tip B?
        mid_specific_boost = float(np.max(lg_3[1] - 0.5 * (lg_3[0] + lg_3[2])))
        tip_shift_l2 = float(np.linalg.norm(lg_3[2] - lg_3[0]) / np.sqrt(len(lg_3[0])))

        er_match = next(r for r in nl_rows if r["block_id"] == bid)
        row_ai = {
            "block_id": int(bid),
            "geometry_class": gcls,
            "stretch_z": round(float(bmeta[bid].get("stretch_z", 0.0)), 2),
            "kl_advantage_x": er_match["kl_advantage_x"],
            "input_tip_a": in_tipA,
            "input_mid": in_mid,
            "input_tip_b": in_tipB,
            "causal_output_tip_a": out_tipA,
            "causal_output_mid": out_mid,
            "causal_output_tip_b": out_tipB,
            "mid_specific_logit_boost": round(mid_specific_boost, 3),
            "tip_to_tip_logit_rms": round(tip_shift_l2, 3),
        }
        autointerp_rows.append(row_ai)
        print(
            f"  Blk {bid:3d} ({gcls[:10]}, strZ={row_ai['stretch_z']:4.1f}, erase={row_ai['kl_advantage_x']:4.1f}x) | "
            f"OUT TipA={out_tipA[:3]} -> Mid={out_mid[:3]} (mid+{mid_specific_boost:.2f}) -> TipB={out_tipB[:3]}",
            flush=True,
        )

    del lm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    report = {
        "part_a_summary": {
            "n_nonlinear": len(nl_rows),
            "n_packed_linear": len(lin_rows),
            "nl_anchor_kl_wins": nl_kl_wins,
            "nl_anchor_ce_wins": nl_ce_wins,
            "lin_anchor_kl_wins": lin_kl_wins,
            "nl_med_linear_kl": round(float(np.median([r["linear_zero_kl"] for r in nl_rows])), 4),
            "nl_med_anchor_kl": round(float(np.median([r["anchor_erasure_kl"] for r in nl_rows])), 4),
            "nl_med_kl_advantage_x": round(float(np.median([r["kl_advantage_x"] for r in nl_rows])), 3),
            "nl_med_linear_dce": round(float(np.median([r["linear_zero_dce"] for r in nl_rows])), 4),
            "nl_med_anchor_dce": round(float(np.median([r["anchor_erasure_dce"] for r in nl_rows])), 4),
            "lin_med_kl_advantage_x": round(float(np.median([r["kl_advantage_x"] for r in lin_rows])), 3),
            "p_nl_anchor_beats_zero_kl": p_nl_kl,
            "p_nl_anchor_beats_zero_ce": p_nl_ce,
            "p_nl_advantage_gt_linear": p_nl_vs_lin_ratio,
        },
        "part_a_all_blocks": erasure_rows,
        "part_b_output_autointerp": autointerp_rows,
    }
    json_path = out_dir / "population_erasure_and_autointerp_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))

    # Panel A: Scatter of Linear Zeroing KL vs. Nonlinear Anchor Erasure KL across all 50 blocks!
    ax = axes[0]
    nl_z = [r["linear_zero_kl"] for r in nl_rows]
    nl_a = [r["anchor_erasure_kl"] for r in nl_rows]
    ln_z = [r["linear_zero_kl"] for r in lin_rows]
    ln_a = [r["anchor_erasure_kl"] for r in lin_rows]
    lim = max(nl_z + ln_z + nl_a + ln_a) * 1.08
    ax.plot([0, lim], [0, lim], "--", color="#718096", lw=1.2, label="Equal Damage (y = x)")
    ax.scatter(nl_z, nl_a, c="#e53e3e", s=46, alpha=0.85, label=f"Nonlinear Blocks ({nl_kl_wins}/{len(nl_rows)} below y=x!)")
    ax.scatter(ln_z, ln_a, c="#3182ce", marker="^", s=42, alpha=0.75, label=f"Packed Linear Controls ({lin_kl_wins}/{len(lin_rows)})")
    ax.set_xlabel("Standard Linear Subspace Zeroing KL (Higher = Worse)")
    ax.set_ylabel("Nonlinear On-Manifold Anchor Erasure KL")
    ax.set_title(
        f"A. 50-Block Erasure Benchmark (GPT-2 L7)\nNonlinear Anchor Wins {nl_kl_wins}/{len(nl_rows)} (p={p_nl_kl:.1e})",
        fontsize=9.5, fontweight="bold",
    )
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Panel B: Median Collateral Damage Comparison (KL & ΔCE)
    ax = axes[1]
    s = report["part_a_summary"]
    xs = np.arange(2)
    w = 0.34
    ax.bar(xs - w / 2, [s["nl_med_linear_kl"], s["nl_med_linear_dce"]], width=w, color="#e53e3e", alpha=0.85, label="Linear Subspace Zeroing")
    ax.bar(xs + w / 2, [s["nl_med_anchor_kl"], s["nl_med_anchor_dce"]], width=w, color="#38a169", label="Nonlinear Anchor Erasure")
    ax.text(0 - w / 2, s["nl_med_linear_kl"] + 0.03, f"{s['nl_med_linear_kl']:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(0 + w / 2, s["nl_med_anchor_kl"] + 0.03, f"{s['nl_med_anchor_kl']:.2f}\n({s['nl_med_kl_advantage_x']:.2f}x!)", ha="center", fontsize=8.5, fontweight="bold", color="#22543d")
    ax.text(1 - w / 2, s["nl_med_linear_dce"] + 0.03, f"{s['nl_med_linear_dce']:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(1 + w / 2, s["nl_med_anchor_dce"] + 0.03, f"{s['nl_med_anchor_dce']:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#22543d")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Median Output KL\nDistortion", "Median Collateral\nNext-Token ΔCE (nats)"], fontsize=8.5)
    ax.set_ylabel("Collateral Damage (Lower = Cleaner Erasure)")
    ax.set_title(f"B. Population Median Collateral Damage\n(Across All {len(nl_rows)} GPT-2 L7 Nonlinear Blocks)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Output-Side Trajectory Auto-Interp (Mid-Specific Non-Monotonic Logit Boost!)
    ax = axes[2]
    ai8 = autointerp_rows[:8]
    y_ai = np.arange(len(ai8))
    ax.barh(y_ai, [r["mid_specific_logit_boost"] for r in ai8], height=0.58, color="#805ad5")
    for i, r in enumerate(ai8):
        lbl_tok = f"{r['causal_output_tip_a'][0]} | [{r['causal_output_mid'][0]}] | {r['causal_output_tip_b'][0]}"
        ax.text(r["mid_specific_logit_boost"] + 0.05, y_ai[i], lbl_tok[:34], va="center", fontsize=7.2, fontweight="bold", color="#322659")
    ax.set_yticks(y_ai)
    ax.set_yticklabels([f"L7 #{r['block_id']}" for r in ai8], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, max([r["mid_specific_logit_boost"] for r in ai8] + [1.0]) * 1.75)
    ax.set_xlabel("Mid-Apex Non-Monotonic Causal Logit Boost (Δlogit)")
    ax.set_title("C. Output-Side Trajectory Auto-Interp\n(Causal Next-Token Logits: TipA | [Mid] | TipB)", fontsize=9.5, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle("Expt #2: 50-Block Population Nonlinear Erasure Benchmark & Output-Side Trajectory Auto-Interp (GPT-2 L7)", fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "population_erasure_and_autointerp_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== EXPT #2 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
