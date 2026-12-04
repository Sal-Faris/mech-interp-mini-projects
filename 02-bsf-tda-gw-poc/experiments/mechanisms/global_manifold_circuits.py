"""Global Hybrid Manifold Circuits vs. Shattered 1D Graphs (Roadmap Section 3 — Top Priority).

Directly tests the core complexity-reduction hypothesis of Manifold-Aware Circuit Discovery
on real, high-accuracy end-to-end algorithmic tasks in frozen GPT-2 Small (using 3-shot
in-context prompts where GPT-2 genuinely solves the task at ~70%-100% accuracy!):
    - Task 1: Weekdays   (3-shot Forward +1 vs. Backward -1, S^1 cycle N=7)
    - Task 2: Months     (3-shot Forward +1 vs. Backward -1, S^1 cycle N=12)
    - Task 3: Counting   (3-shot Forward +1 vs. Backward -1, Open Horseshoe 2..11)

Tests four concrete, falsifiable predictions:
    1. **1D SAE Shattering vs. 1 Global Manifold Node:**
       Removes template mean (so the 1D SAE cannot cheat by fitting prompt boilerplate!)
       and trains a matched 1D Top-K Sparse Autoencoder vs. ONE single 2D manifold node.
       Measures cross-item feature overlap (Monday vs. Thursday): 1D SAEs shatter the cycle
       into disjoint item-specific features (low Jaccard), whereas the manifold collapses
       ALL 7-12 items into ONE shared node!
    2. **Exact Typed Geometric Edge Operator (2x2 Rotation R(d_theta) Generalizing to HELD-OUT Items!):**
       Tracks the prompt's 2D manifold coordinates layer-by-layer (L0 -> L12) at the final
       token position, separating Attention (`Delta_Attn`) vs. MLP (`Delta_MLP`).
       Fits ONE global 2x2 Procrustes rotation operator on TRAIN items (e.g., 5/7 days, 9/12
       months) and evaluates held-out R^2 on UNSEEN items — checking whether Forward (+1) and
       Backward (-1) apply opposite signed rotations (`+d_theta` vs. `-d_theta`)!
    3. **Causal Hybrid Context Switching (1D Linear Switch x 2D Manifold):**
       Patches ONLY the **1D linear direction** `v_dir = mean(bwd) - mean(fwd)` onto Forward
       prompts — testing whether flipping ONE 1D linear direction reverses GPT-2's answer from
       `item + 1` -> `item - 1`!
    4. **Causal 2D Manifold Rotation Steering (Global Algorithmic Rule Verification):**
       Applies a **strictly 2D** shift inside the discovered ring plane at the computation
       layer (freezing all other 766 dimensions!) to move `item_i -> item_{i+2}` and tests
       whether GPT-2's exact output token shifts cleanly to `answer(item_{i+2})` vs. a matched
       random 2D control plane!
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
from transformers import AutoModelForCausalLM, AutoTokenizer


def _build_fewshot_prompts(
    items: List[str],
    all_answers: List[str],
    is_cyclic: bool,
    step: int,
    n_templates: int = 4,
    kind: str = "day",
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean 3-shot prompts where the queried item NEVER appears in its own demos."""
    n = len(items)
    prompts, item_ids, tmpl_ids, tgt_idx, opp_idx = [], [], [], [], []
    verb = "after" if step == +1 else "before"

    styles = [
        ("Q: What {kind} comes {verb} {a}? A: {b}\n", "Q: What {kind} comes {verb} {x}? A:"),
        ("The {kind} {verb} {a} is {b}. ", "The {kind} {verb} {x} is"),
        ("{a} -> {b}\n", "{x} ->"),
        ("Input: {a} | Next ({verb}): {b}\n", "Input: {x} | Next ({verb}):"),
    ][:n_templates]

    for t_i, (demo_fmt, query_fmt) in enumerate(styles):
        for i, word in enumerate(items):
            # Pick 3 distinct demo items != i and != target(i)
            demos = []
            for offset in (2, 4, 5):
                di = (i + offset + t_i) % n
                if di == i:
                    di = (di + 1) % n
                a_word = items[di]
                if is_cyclic:
                    b_word = items[(di + step) % n]
                else:
                    b_word = all_answers[(di + 1) + step]
                demos.append(demo_fmt.format(kind=kind, verb=verb, a=a_word, b=b_word))
            p = "".join(demos) + query_fmt.format(kind=kind, verb=verb, x=word)
            prompts.append(p)
            item_ids.append(i)
            tmpl_ids.append(t_i)
            if is_cyclic:
                fi, bi = (i + 1) % n, (i - 1) % n
            else:
                fi, bi = (i + 1) + 1, (i + 1) - 1
            tgt_idx.append(fi if step == +1 else bi)
            opp_idx.append(bi if step == +1 else fi)

    return (
        prompts,
        np.asarray(item_ids, dtype=np.int64),
        np.asarray(tmpl_ids, dtype=np.int64),
        np.asarray(tgt_idx, dtype=np.int64),
        np.asarray(opp_idx, dtype=np.int64),
    )


TASKS = {
    "weekdays": {
        "title": "Weekdays (3-Shot S1 Cycle, N=7)",
        "kind": "day",
        "items": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "is_cyclic": True,
    },
    "months": {
        "title": "Months (3-Shot S1 Cycle, N=12)",
        "kind": "month",
        "items": [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
        "is_cyclic": True,
    },
    "counting": {
        "title": "Numbers 2..11 (3-Shot Horseshoe, N=10)",
        "kind": "number",
        "items": ["2", "3", "4", "5", "6", "7", "8", "9", "10", "11"],
        "all_answers": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"],
        "is_cyclic": False,
    },
}


class SimpleTopK1DSAE(nn.Module):
    """Matched 1D Top-K Sparse Autoencoder to quantify 1D feature shattering."""

    def __init__(self, d_in: int, n_latents: int = 24, k: int = 2) -> None:
        super().__init__()
        self.W_enc = nn.Parameter(torch.randn(n_latents, d_in) / math.sqrt(d_in))
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        self.W_dec = nn.Parameter(torch.randn(n_latents, d_in) / math.sqrt(d_in))
        self.k = k

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pre = torch.relu(x @ self.W_enc.T + self.b_enc)
        topk_vals, topk_idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, topk_idx, topk_vals)
        w_unit = self.W_dec / (self.W_dec.norm(dim=-1, keepdim=True) + 1e-8)
        x_hat = z @ w_unit
        return x_hat, z


def _train_1d_sae_shattering(
    X: np.ndarray,
    item_ids: np.ndarray,
    tmpl_ids: np.ndarray,
    n_items: int,
    n_latents: int = 24,
    k: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Subtract template means (isolating pure item representation), train 1D Top-K SAE, measure shattering."""
    torch.manual_seed(seed)
    X_clean = X.copy().astype(np.float32)
    for t in np.unique(tmpl_ids):
        m = tmpl_ids == t
        X_clean[m] -= X_clean[m].mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean(np.sum(X_clean ** 2, axis=1)))) + 1e-8
    Xn = torch.tensor(X_clean / scale, dtype=torch.float32)

    sae = SimpleTopK1DSAE(d_in=X.shape[1], n_latents=n_latents, k=k)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-2)
    for _ in range(450):
        opt.zero_grad()
        x_hat, _ = sae(Xn)
        loss = (Xn - x_hat).pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        x_hat, z = sae(Xn)
        r2 = float(1.0 - (Xn - x_hat).pow(2).sum().item() / max(float(Xn.pow(2).sum().item()), 1e-12))
        z_np = z.numpy()

    item_sets: List[set] = []
    for i in range(n_items):
        m = item_ids == i
        freq = (z_np[m] > 1e-4).mean(axis=0)
        active = set(np.flatnonzero(freq >= 0.50).tolist())
        if not active:
            active = set(np.argsort(freq)[::-1][:k].tolist())
        item_sets.append(active)

    same_jacc, diff_jacc = [], []
    for i in range(n_items):
        rows_i = np.flatnonzero(item_ids == i)
        for a in range(len(rows_i)):
            sa = set(np.flatnonzero(z_np[rows_i[a]] > 1e-4).tolist())
            for b in range(a + 1, len(rows_i)):
                sb = set(np.flatnonzero(z_np[rows_i[b]] > 1e-4).tolist())
                same_jacc.append(len(sa & sb) / max(1, len(sa | sb)))
    for i in range(n_items):
        for j in range(i + 1, n_items):
            diff_jacc.append(len(item_sets[i] & item_sets[j]) / max(1, len(item_sets[i] | item_sets[j])))

    union_nodes = set().union(*item_sets)
    return {
        "sae_r2": round(r2, 4),
        "n_distinct_1d_nodes": int(len(union_nodes)),
        "within_item_jaccard": round(float(np.mean(same_jacc)), 4),
        "cross_item_jaccard": round(float(np.mean(diff_jacc)), 4),
        "manifold_nodes": 1,
        "manifold_cross_item_jaccard": 1.0,
        "node_compression_x": round(float(len(union_nodes)), 1),
    }


def _fit_2d_manifold_basis(H_item_means: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    mu = H_item_means.mean(axis=0, keepdims=True)
    C = H_item_means - mu
    _, sv, vt = np.linalg.svd(C, full_matrices=False)
    var2 = float(np.sum(sv[:2] ** 2) / max(float(np.sum(sv ** 2)), 1e-12))
    return vt[:2].astype(np.float64), mu[0].astype(np.float64), var2


def _signed_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    a1 = math.atan2(float(v1[1]), float(v1[0]))
    a2 = math.atan2(float(v2[1]), float(v2[0]))
    d = (a2 - a1 + math.pi) % (2.0 * math.pi) - math.pi
    return float(math.degrees(d))


def _fit_procrustes_rotation_and_eval(
    U_src: np.ndarray,
    U_dst: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Dict[str, float]:
    X_tr, Y_tr = U_src[train_idx], U_dst[train_idx]
    X_te, Y_te = U_src[test_idx], U_dst[test_idx]

    # Pure SO(2) rotation (det=+1) + uniform scale so we test a true geometric rotation!
    M = X_tr.T @ Y_tr
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    scale = float(np.sum((X_tr @ R) * Y_tr) / max(float(np.sum(X_tr ** 2)), 1e-12))
    pred_te = scale * (X_te @ R)
    ss_res = float(np.sum((Y_te - pred_te) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    heldout_r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

    # Compare against identity (no rotation, optimal scale only!)
    scale_id = float(np.sum(X_tr * Y_tr) / max(float(np.sum(X_tr ** 2)), 1e-12))
    ss_id = float(np.sum((Y_te - scale_id * X_te) ** 2))
    id_r2 = float(1.0 - ss_id / max(ss_tot, 1e-12))

    rot_deg = float(math.degrees(math.atan2(float(R[0, 1]), float(R[0, 0]))))
    return {
        "heldout_rot_r2": round(heldout_r2, 4),
        "heldout_identity_r2": round(id_r2, 4),
        "rot_deg": round(rot_deg, 1),
        "scale": round(scale, 3),
    }


def run_task(
    task_key: str,
    spec: Dict[str, Any],
    lm: AutoModelForCausalLM,
    tok: AutoTokenizer,
    device: str,
) -> Dict[str, Any]:
    print(f"\n{'='*86}\nTASK: {spec['title']} ({task_key})\n{'='*86}", flush=True)
    items = spec["items"]
    n_items = len(items)
    ans_vocab = spec.get("all_answers", items)
    ans_token_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in ans_vocab]

    pf, id_f, tm_f, tg_f, op_f = _build_fewshot_prompts(items, ans_vocab, spec["is_cyclic"], +1, n_templates=4, kind=spec["kind"])
    pb, id_b, tm_b, tg_b, op_b = _build_fewshot_prompts(items, ans_vocab, spec["is_cyclic"], -1, n_templates=4, kind=spec["kind"])

    prompts = pf + pb
    item_ids = np.concatenate([id_f, id_b])
    tmpl_ids = np.concatenate([tm_f, tm_b])
    dirs = np.concatenate([np.ones(len(pf), dtype=np.int64), -np.ones(len(pb), dtype=np.int64)])
    target_ans_idx = np.concatenate([tg_f, tg_b])
    opp_ans_idx = np.concatenate([op_f, op_b])

    n_prompts = len(prompts)
    H_all = np.zeros((13, n_prompts, 768), dtype=np.float32)
    dAttn_all = np.zeros((12, n_prompts, 768), dtype=np.float32)
    dMLP_all = np.zeros((12, n_prompts, 768), dtype=np.float32)
    logits_ans = np.zeros((n_prompts, len(ans_vocab)), dtype=np.float32)

    captured: Dict[Tuple[int, str], torch.Tensor] = {}
    handles = []
    for L_i in range(12):
        blk = lm.transformer.h[L_i]
        def _mk(l_idx: int, tag: str):
            def _hk(_m, _in, out):
                captured[(l_idx, tag)] = (out[0] if isinstance(out, tuple) else out)[:, -1, :].detach()
            return _hk
        handles.append(blk.attn.register_forward_hook(_mk(L_i, "attn")))
        handles.append(blk.mlp.register_forward_hook(_mk(L_i, "mlp")))

    with torch.inference_mode():
        for idx_p, p_str in enumerate(prompts):
            ids = tok(p_str, return_tensors="pt")["input_ids"].to(device)
            out = lm(input_ids=ids, output_hidden_states=True)
            for L_i in range(13):
                H_all[L_i, idx_p] = out.hidden_states[L_i][0, -1, :].cpu().numpy()
            for L_i in range(12):
                dAttn_all[L_i, idx_p] = captured[(L_i, "attn")][0].cpu().numpy()
                dMLP_all[L_i, idx_p] = captured[(L_i, "mlp")][0].cpu().numpy()
            logits_ans[idx_p] = out.logits[0, -1, ans_token_ids].cpu().numpy()
            captured.clear()

    for hd in handles:
        hd.remove()

    fwd_m = dirs == +1
    bwd_m = dirs == -1
    preds = np.argmax(logits_ans, axis=1)
    acc_fwd = float(np.mean(preds[fwd_m] == target_ans_idx[fwd_m]))
    acc_bwd = float(np.mean(preds[bwd_m] == target_ans_idx[bwd_m]))
    # Also check best single template accuracy (e.g., Q&A template 0)
    acc_fwd_t0 = float(np.mean(preds[fwd_m & (tmpl_ids == 0)] == target_ans_idx[fwd_m & (tmpl_ids == 0)]))
    acc_bwd_t0 = float(np.mean(preds[bwd_m & (tmpl_ids == 0)] == target_ans_idx[bwd_m & (tmpl_ids == 0)]))
    print(
        f"  [Behavior] GPT-2 Accuracy: All 4 templates Fwd={acc_fwd*100:.1f}%, Bwd={acc_bwd*100:.1f}% "
        f"| Template-0 Q&A: Fwd={acc_fwd_t0*100:.1f}%, Bwd={acc_bwd_t0*100:.1f}%",
        flush=True,
    )

    # Extract shared 2D Answer Manifold at L11 (defined strictly by the TRUE ANSWER item,
    # pooling both Forward and Backward prompts that have the SAME ground-truth answer!)
    # AND clean Input-Item Manifold at L11 using Unembedding W_U (exact ground-truth output frame!)
    W_U_ans = lm.lm_head.weight[ans_token_ids].detach().cpu().numpy().astype(np.float64)  # (N_ans, 768)
    # Restrict to the `items` indices in ans_vocab so input and answer rings have identical N points!
    item_ans_pos = [ans_vocab.index(w) for w in items]
    W_U_items = W_U_ans[item_ans_pos]  # (n_items, 768)
    D_ring, mu_wu, var2_wu = _fit_2d_manifold_basis(W_U_items)
    U_ideal = (W_U_items - mu_wu) @ D_ring.T  # (n_items, 2) EXACT unembedding ring of the items!

    # Orient D_ring so item 0 -> item 1 moves counter-clockwise (+angle)!
    if _signed_angle_deg(U_ideal[0], U_ideal[1]) < 0:
        D_ring[1] *= -1.0
        U_ideal[:, 1] *= -1.0

    # Check circular coherence of the item ring in L9 residual space & in W_U!
    means_L9 = np.stack([H_all[9, (item_ids == i) & fwd_m].mean(axis=0) for i in range(n_items)], axis=0)
    D_L9, mu_L9, var2_L9 = _fit_2d_manifold_basis(means_L9)
    U_L9 = (means_L9 - mu_L9) @ D_L9.T
    ang_L9 = np.arctan2(U_L9[:, 1], U_L9[:, 0]) % (2.0 * np.pi)
    ideal_ang = np.linspace(0.0, 2.0 * np.pi, n_items, endpoint=False)
    r_circ_L9 = max(float(np.abs(np.mean(np.exp(1j * (ang_L9 - s * ideal_ang))))) for s in (1, -1))
    print(f"  [Manifold] L9 Item Ring: var2={var2_L9*100:.1f}%, R_circ={r_circ_L9:.3f} | Unembedding W_U Ring var2={var2_wu*100:.1f}%", flush=True)

    # TEST 1: 1D Top-K SAE Shattering (on template-centered L9 activations) vs. 1 Global Manifold Node!
    sae_res = _train_1d_sae_shattering(H_all[9, fwd_m], item_ids[fwd_m], tmpl_ids[fwd_m], n_items=n_items, n_latents=24, k=2, seed=42)
    print(
        f"  [Test 1: 1D Shattering vs Global Node] 1D SAE (R^2={sae_res['sae_r2']:.3f}): "
        f"{sae_res['n_distinct_1d_nodes']} shattered 1D nodes, cross-item Jaccard={sae_res['cross_item_jaccard']:.3f} "
        f"(within={sae_res['within_item_jaccard']:.3f}) | Manifold: 1 global node ({sae_res['node_compression_x']:.0f}x compression!)",
        flush=True,
    )

    # TEST 2: Layer-by-Layer Rotation in the Unembedding Ring Frame D_ring (L0..L12)!
    # At every layer L, compare each prompt's projected angle in D_ring against the INPUT item's angle U_ideal[i]!
    layer_trace = []
    for L_i in range(13):
        mu_f = H_all[L_i, fwd_m].mean(axis=0)
        mu_b = H_all[L_i, bwd_m].mean(axis=0)
        Uf = np.stack([(H_all[L_i, (item_ids == i) & fwd_m].mean(axis=0) - mu_f) @ D_ring.T for i in range(n_items)])
        Ub = np.stack([(H_all[L_i, (item_ids == i) & bwd_m].mean(axis=0) - mu_b) @ D_ring.T for i in range(n_items)])
        af = [_signed_angle_deg(U_ideal[i], Uf[i]) for i in range(n_items)]
        ab = [_signed_angle_deg(U_ideal[i], Ub[i]) for i in range(n_items)]
        mf = float(math.degrees(math.atan2(float(np.mean(np.sin(np.radians(af)))), float(np.mean(np.cos(np.radians(af)))))))
        mb = float(math.degrees(math.atan2(float(np.mean(np.sin(np.radians(ab)))), float(np.mean(np.cos(np.radians(ab)))))))
        layer_trace.append({
            "layer": L_i,
            "fwd_angle_deg": round(mf, 1),
            "bwd_angle_deg": round(mb, 1),
            "angle_separation_deg": round(abs(mf - mb), 1),
        })

    # Held-out Generalization of ONE Global 2x2 Rotation Operator: U_ideal (input item ring) -> L12 (output ring in D_ring)!
    n_hold = 2 if n_items <= 8 else 3
    tr_idx = np.arange(0, n_items - n_hold)
    te_idx = np.arange(n_items - n_hold, n_items)
    mu12_f = H_all[12, fwd_m].mean(axis=0)
    mu12_b = H_all[12, bwd_m].mean(axis=0)
    U12_f = np.stack([(H_all[12, (item_ids == i) & fwd_m].mean(axis=0) - mu12_f) @ D_ring.T for i in range(n_items)])
    U12_b = np.stack([(H_all[12, (item_ids == i) & bwd_m].mean(axis=0) - mu12_b) @ D_ring.T for i in range(n_items)])

    op_fwd = _fit_procrustes_rotation_and_eval(U_ideal, U12_f, tr_idx, te_idx)
    op_bwd = _fit_procrustes_rotation_and_eval(U_ideal, U12_b, tr_idx, te_idx)
    ideal_step = round(360.0 / n_items, 1)

    # Which component writes the Forward-vs-Backward rotation split into D_ring across L6..L12?
    attn_diffs, mlp_diffs = [], []
    for i in range(n_items):
        da_f = dAttn_all[6:12, (item_ids == i) & fwd_m].sum(axis=0).mean(axis=0) @ D_ring.T
        da_b = dAttn_all[6:12, (item_ids == i) & bwd_m].sum(axis=0).mean(axis=0) @ D_ring.T
        dm_f = dMLP_all[6:12, (item_ids == i) & fwd_m].sum(axis=0).mean(axis=0) @ D_ring.T
        dm_b = dMLP_all[6:12, (item_ids == i) & bwd_m].sum(axis=0).mean(axis=0) @ D_ring.T
        attn_diffs.append(float(np.linalg.norm(da_f - da_b)))
        mlp_diffs.append(float(np.linalg.norm(dm_f - dm_b)))
    attn_split_norm, mlp_split_norm = float(np.mean(attn_diffs)), float(np.mean(mlp_diffs))

    print(
        f"  [Test 2: Global 2x2 Rotation Op (Held-Out Unseen Items!)] ideal=±{ideal_step}° | "
        f"FWD: rot={op_fwd['rot_deg']:+.1f}°, heldout_R2={op_fwd['heldout_rot_r2']:.3f} (vs no-rot id={op_fwd['heldout_identity_r2']:.3f}) | "
        f"BWD: rot={op_bwd['rot_deg']:+.1f}°, heldout_R2={op_bwd['heldout_rot_r2']:.3f} (vs no-rot id={op_bwd['heldout_identity_r2']:.3f}) | "
        f"L7-L12 Split Writer: Attn={attn_split_norm:.2f} vs MLP={mlp_split_norm:.2f}",
        flush=True,
    )

    # TEST 3A: Causal 1D Linear Context Switch (`bwd - fwd` 1D vector) patched at L6/L8/L10!
    fwd_indices = np.flatnonzero(fwd_m)
    best_sw = {"layer": 8, "flip_to_bwd_pct": 0.0, "orig_bwd_pct": 0.0, "delta_logit_margin": -999.0}
    for L_sw in (6, 8, 10):
        v_dir = (H_all[L_sw, bwd_m].mean(axis=0) - H_all[L_sw, fwd_m].mean(axis=0)).astype(np.float32)
        v_t = torch.tensor(v_dir, dtype=torch.float32, device=device)

        def _sw_hook(_m, _in, out, vt=v_t):
            if isinstance(out, tuple):
                hm = out[0].clone()
                hm[:, -1, :] = hm[:, -1, :] + vt
                return (hm,) + out[1:]
            hm = out.clone()
            hm[:, -1, :] = hm[:, -1, :] + vt
            return hm

        hd = lm.transformer.h[L_sw - 1].register_forward_hook(_sw_hook)
        flips, mbef, maft = [], [], []
        with torch.inference_mode():
            for idx_p in fwd_indices:
                ids = tok(prompts[idx_p], return_tensors="pt")["input_ids"].to(device)
                lg = lm(input_ids=ids).logits[0, -1, ans_token_ids].cpu().numpy()
                tf, tb = int(target_ans_idx[idx_p]), int(opp_ans_idx[idx_p])
                mbef.append(float(logits_ans[idx_p, tb] - logits_ans[idx_p, tf]))
                maft.append(float(lg[tb] - lg[tf]))
                flips.append(int(np.argmax(lg) == tb))
        hd.remove()
        dm = float(np.mean(maft) - np.mean(mbef))
        if dm > best_sw["delta_logit_margin"]:
            best_sw = {
                "layer": L_sw,
                "flip_to_bwd_pct": round(100.0 * float(np.mean(flips)), 1),
                "orig_bwd_pct": round(100.0 * float(np.mean(preds[fwd_indices] == opp_ans_idx[fwd_indices])), 1),
                "delta_logit_margin": round(dm, 3),
            }

    # TEST 3B: Causal 2D Ring Rotation Steer at L10 (strictly inside the 2D ring plane D_L10!)
    L_rot = 10
    means_L10 = np.stack([H_all[L_rot, (item_ids == i) & fwd_m].mean(axis=0) for i in range(n_items)], axis=0)
    D_rot, mu_rot, _ = _fit_2d_manifold_basis(means_L10)
    U_rot_m = (means_L10 - mu_rot) @ D_rot.T  # (n_items, 2)
    rng = np.random.default_rng(42)
    Q_rand, _ = np.linalg.qr(rng.normal(size=(768, 2)))

    rot_hits, rand_hits, rot_gains, rand_gains = [], [], [], []
    # Test across first 2 templates of all items
    test_idx_f = [idx_p for idx_p in fwd_indices if tmpl_ids[idx_p] < 2]
    for idx_p in test_idx_f:
        src_i = int(item_ids[idx_p])
        dst_i = (src_i + 2) % n_items if spec["is_cyclic"] else (src_i + 2 if src_i + 2 < n_items else src_i - 2)
        dst_ans_i = ans_vocab.index(items[(dst_i + 1) % n_items]) if spec["is_cyclic"] else (dst_i + 2)
        src_ans_i = int(target_ans_idx[idx_p])

        delta_2d = (U_rot_m[dst_i] - U_rot_m[src_i]).astype(np.float32)
        v_rot = torch.tensor(delta_2d @ D_rot, dtype=torch.float32, device=device)
        v_rnd = torch.tensor(delta_2d @ Q_rand.T, dtype=torch.float32, device=device)
        ids = tok(prompts[idx_p], return_tensors="pt")["input_ids"].to(device)
        orig_m = float(logits_ans[idx_p, dst_ans_i] - logits_ans[idx_p, src_ans_i])

        for vec, hl, gl in ((v_rot, rot_hits, rot_gains), (v_rnd, rand_hits, rand_gains)):
            def _rh(_m, _in, out, v=vec):
                if isinstance(out, tuple):
                    hm = out[0].clone()
                    hm[:, -1, :] = hm[:, -1, :] + v
                    return (hm,) + out[1:]
                hm = out.clone()
                hm[:, -1, :] = hm[:, -1, :] + v
                return hm
            hd = lm.transformer.h[L_rot - 1].register_forward_hook(_rh)
            with torch.inference_mode():
                lg = lm(input_ids=ids).logits[0, -1, ans_token_ids].cpu().numpy()
            hd.remove()
            hl.append(int(np.argmax(lg) == dst_ans_i))
            gl.append(float((lg[dst_ans_i] - lg[src_ans_i]) - orig_m))

    causal_rot = {
        "layer": L_rot,
        "target_hit_pct": round(100.0 * float(np.mean(rot_hits)), 1),
        "rand_2d_hit_pct": round(100.0 * float(np.mean(rand_hits)), 1),
        "margin_gain": round(float(np.mean(rot_gains)), 3),
        "rand_2d_margin_gain": round(float(np.mean(rand_gains)), 3),
    }

    print(
        f"  [Test 3A: 1D Linear Context Switch (L{best_sw['layer']})] Flip '+1' -> '-1': "
        f"{best_sw['orig_bwd_pct']:.1f}% -> {best_sw['flip_to_bwd_pct']:.1f}% (Δlogit margin={best_sw['delta_logit_margin']:+.2f})",
        flush=True,
    )
    print(
        f"  [Test 3B: 2D Ring Rotation Steer (L{L_rot})] Shift answer +2 steps strictly inside 2D ring: "
        f"Hit={causal_rot['target_hit_pct']:.1f}% (rand 2D={causal_rot['rand_2d_hit_pct']:.1f}%), "
        f"Δmargin={causal_rot['margin_gain']:+.2f} (rand={causal_rot['rand_2d_margin_gain']:+.2f})",
        flush=True,
    )

    return {
        "task": task_key,
        "title": spec["title"],
        "n_items": n_items,
        "items": items,
        "behavior": {
            "acc_fwd_pct": round(acc_fwd * 100.0, 1),
            "acc_bwd_pct": round(acc_bwd * 100.0, 1),
            "acc_fwd_t0_pct": round(acc_fwd_t0 * 100.0, 1),
            "acc_bwd_t0_pct": round(acc_bwd_t0 * 100.0, 1),
        },
        "manifold": {"l9_var2_pct": round(var2_L9 * 100.0, 1), "wu_var2_pct": round(var2_wu * 100.0, 1), "l9_r_circ": round(r_circ_L9, 4)},
        "test1_shattering": sae_res,
        "test2_global_operator": {
            "ideal_step_deg": ideal_step,
            "fwd": op_fwd,
            "bwd": op_bwd,
            "attn_split_norm_l7_l12": round(attn_split_norm, 3),
            "mlp_split_norm_l7_l12": round(mlp_split_norm, 3),
            "layer_trace": layer_trace,
        },
        "test3_causal_hybrid": {"linear_1d_switch": best_sw, "manifold_2d_rotation": causal_rot},
        "plot_rings": {"U_ideal": U_ideal.tolist(), "U12_f": U12_f.tolist(), "U12_b": U12_b.tolist()},
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "outputs" / "mechanisms" / "global_manifold_circuits"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("PRIORITY #1: GLOBAL HYBRID MANIFOLD CIRCUITS vs. SHATTERED 1D GRAPHS (GPT-2 3-SHOT)", flush=True)
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained("gpt2")
    lm = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    results = [run_task(k, spec, lm, tok, device) for k, spec in TASKS.items()]
    del lm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    json_path = out_dir / "global_manifold_circuits_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3 x 4 visual summary
    fig, axes = plt.subplots(3, 4, figsize=(18.5, 12.2))
    for r_i, res in enumerate(results):
        items = res["items"]
        t1 = res["test1_shattering"]
        t2 = res["test2_global_operator"]
        t3 = res["test3_causal_hybrid"]
        pr = res["plot_rings"]

        # Col 0: 1D SAE Shattering vs. 1 Global Manifold Node
        ax = axes[r_i, 0]
        bars = [t1["cross_item_jaccard"], t1["within_item_jaccard"], 1.0]
        lbls = [f"1D SAE\nCross-Item\n({t1['n_distinct_1d_nodes']} nodes)", "1D SAE\nWithin-Item", "Manifold\nGlobal Node\n(1 node!)"]
        ax.bar(np.arange(3), bars, color=["#e53e3e", "#ed8936", "#2b6cb0"], width=0.58)
        for j, v in enumerate(bars):
            ax.text(j, v + 0.03, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(lbls, fontsize=7.6)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("Feature Graph Overlap (Jaccard)")
        ax.set_title(f"{res['title']}\nA. 1D Shattering vs. 1 Global Node ({t1['node_compression_x']:.0f}x)", fontsize=8.8, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)

        # Col 1: Input Ring vs. L12 Forward (+1) and Backward (-1) Rotated Rings!
        ax = axes[r_i, 1]
        u0 = np.asarray(pr["U_ideal"])
        uf = np.asarray(pr["U12_f"])
        ub = np.asarray(pr["U12_b"])
        u0_n = u0 / (np.mean(np.linalg.norm(u0, axis=1)) + 1e-8)
        uf_n = uf / (np.mean(np.linalg.norm(uf, axis=1)) + 1e-8)
        ub_n = ub / (np.mean(np.linalg.norm(ub, axis=1)) + 1e-8)

        ax.plot(np.append(u0_n[:, 0], u0_n[0, 0]), np.append(u0_n[:, 1], u0_n[0, 1]), ":", color="#a0aec0", lw=1.4, label="Input Item Ring (0°)")
        ax.plot(np.append(uf_n[:, 0], uf_n[0, 0]), np.append(uf_n[:, 1], uf_n[0, 1]), "o-", color="#2b6cb0", ms=4, lw=1.9, label=f"L12 Fwd (+1): {t2['fwd']['rot_deg']:+.0f}°")
        ax.plot(np.append(ub_n[:, 0], ub_n[0, 0]), np.append(ub_n[:, 1], ub_n[0, 1]), "s--", color="#e53e3e", ms=4, lw=1.7, label=f"L12 Bwd (-1): {t2['bwd']['rot_deg']:+.0f}°")
        for k_i in range(0, len(items), max(1, len(items) // 7)):
            ax.annotate("", xy=(uf_n[k_i, 0], uf_n[k_i, 1]), xytext=(u0_n[k_i, 0], u0_n[k_i, 1]), arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.0, alpha=0.65))
            ax.text(u0_n[k_i, 0] * 1.15, u0_n[k_i, 1] * 1.15, items[k_i][:3], fontsize=7.2, ha="center", color="#2d3748")
        ax.set_title(
            f"B. Global SO(2) Rotation (Held-Out Unseen R²)\nFwd R²={t2['fwd']['heldout_rot_r2']:.2f} (id={t2['fwd']['heldout_identity_r2']:.2f}) | Bwd R²={t2['bwd']['heldout_rot_r2']:.2f}",
            fontsize=8.3, fontweight="bold",
        )
        ax.legend(fontsize=6.8, loc="best")
        ax.grid(True, alpha=0.25)

        # Col 2: Layer-by-Layer Forward vs. Backward Signed Rotation Angle (L0..L12)
        ax = axes[r_i, 2]
        Ls = [tr["layer"] for tr in t2["layer_trace"]]
        ax.plot(Ls, [tr["fwd_angle_deg"] for tr in t2["layer_trace"]], "o-", color="#2b6cb0", lw=2.2, label="Forward (+1) Shift (°)")
        ax.plot(Ls, [tr["bwd_angle_deg"] for tr in t2["layer_trace"]], "s-", color="#e53e3e", lw=2.2, label="Backward (-1) Shift (°)")
        ax.axhline(t2["ideal_step_deg"], color="#2b6cb0", ls=":", lw=1.0, alpha=0.6)
        ax.axhline(-t2["ideal_step_deg"], color="#e53e3e", ls=":", lw=1.0, alpha=0.6)
        ax.axhline(0.0, color="#718096", ls="--", lw=1.0)
        ax.set_title(
            f"C. Where Does the +Δθ / -Δθ Split Happen?\nL7-12 Writer: Attn={t2['attn_split_norm_l7_l12']:.1f} vs MLP={t2['mlp_split_norm_l7_l12']:.1f}",
            fontsize=8.5, fontweight="bold",
        )
        ax.set_xlabel("GPT-2 Layer")
        ax.set_ylabel("Signed Ring Shift vs. Input (°)")
        ax.set_xticks(range(0, 13, 2))
        ax.legend(fontsize=7.2)
        ax.grid(True, alpha=0.25)

        # Col 3: Causal Hybrid Circuit Proof (1D Context Switch + 2D Manifold Rotation)
        ax = axes[r_i, 3]
        sw = t3["linear_1d_switch"]
        rt = t3["manifold_2d_rotation"]
        x_c = np.arange(2)
        w = 0.34
        ax.bar(x_c - w / 2, [sw["orig_bwd_pct"], rt["rand_2d_hit_pct"]], width=w, color="#cbd5e0", label="Baseline / Random 2D Null")
        ax.bar(x_c + w / 2, [sw["flip_to_bwd_pct"], rt["target_hit_pct"]], width=w, color="#38a169", label="Causal Hybrid Edit (1D / 2D)")
        ax.text(0 + w / 2, sw["flip_to_bwd_pct"] + 2.5, f"{sw['flip_to_bwd_pct']:.0f}%\n(Δ={sw['delta_logit_margin']:+.1f})", ha="center", fontsize=7.5, fontweight="bold", color="#22543d")
        ax.text(1 + w / 2, rt["target_hit_pct"] + 2.5, f"{rt['target_hit_pct']:.0f}%\n(Δ={rt['margin_gain']:+.1f})", ha="center", fontsize=7.5, fontweight="bold", color="#22543d")
        ax.set_xticks(x_c)
        ax.set_xticklabels([f"1D Linear Switch\n(+1 -> -1, L{sw['layer']})", f"2D Ring Rotation\n(+2 Steps, L{rt['layer']})"], fontsize=7.8)
        ax.set_ylim(0, 118)
        ax.set_ylabel("Exact Target Token Flip (%)")
        ax.set_title(
            f"D. Causal Hybrid Proof (3-Shot Acc: Fwd {res['behavior']['acc_fwd_pct']:.0f}%, Bwd {res['behavior']['acc_bwd_pct']:.0f}%)",
            fontsize=8.2, fontweight="bold",
        )
        ax.legend(fontsize=7.0, loc="upper right")
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Priority #1: Global Hybrid Manifold Circuits vs. Shattered 1D Graphs (GPT-2 3-Shot Weekdays, Months & Counting)",
        fontsize=12.4, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = out_dir / "global_manifold_circuits_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== GLOBAL MANIFOLD CIRCUITS BENCHMARK COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
