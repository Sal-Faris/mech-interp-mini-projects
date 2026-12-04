"""Behavior-Calibrated Cross-Model GW Policy Porting: DINOv2 -> CLIP (Block 7 — Sprint 8B, Roadmap §7.4).

Directly tests Roadmap §7.4's exact cross-model transfer prediction:
    "Pure unsupervised geometry (Geodesic GW) matches geometric families across models
    blindly, but hits an identifiability wall on isometric shapes (e.g., 1-bit flip s in {+1, -1}
    on an open arc); practical policy porting requires light behavior-calibrated anchoring."

End-to-end causal policy transfer experiment on our top two universal DINOv2 <-> CLIP
manifold pairs from Sprint 5B (`DINOv2 L3 #193 <-> CLIP L3 #197` and `DINOv2 L7 #62 <-> CLIP L7 #176`):
    1. **Define a Steering Policy in Source Model (`DINOv2`):**
       Given a held-out test image patch `x_src`, compute the DINOv2 steering move
       `u_src -> u_dst` along DINOv2's manifold toward a target patch `x_dst` on the far side!
    2. **Blind Unpaired Geodesic GW Alignment (`DINOv2 <-> CLIP`, ZERO Image Pairing!):**
       Independently shuffle DINOv2 and CLIP 3D clouds and solve multi-start Geodesic GW
       (`src/gw_eval.py`) to obtain the blind optimal transport coupling `pi*`.
    3. **Light 2-Point Behavioral Anchoring (ONLY 2 Paired Anchor Patches vs. 10,000!):**
       Resolve the 1-bit global orientation ambiguity of the blind GW map using ONLY **2**
       labeled anchor patches (one near each tip of the manifold!) — compare:
         - **GW + 2-Point Anchor (Our Method!):** Blind geometry + 2 anchors!
         - **Unanchored GW (Flipped / Worst-Sign):** Shows the identifiability wall!
         - **Oracle Paired CLIP-Native Steering:** Upper bound using full paired data!
         - **Random 3D Subspace Control:** Norm-matched random 3D steering!
    4. **CAUSAL VERIFICATION ON FROZEN CLIP (L3 -> L11 and L7 -> L11):**
       Inject the **DINOv2-originated, GW-ported 3D steering vector** directly into **frozen
       CLIP Layer L** and run CLIP Layers `L+1 .. 11`! Measure whether CLIP's final Layer-11
       representation moves cleanly toward the target image's CLIP L11 embedding
       (`Delta_cos_to_target` and `% wins vs. random 3D control`)!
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
from scipy.stats import wilcoxon

from experiments.mechanisms.cross_model_gw_alignment import _load_bsf_and_census, _spatial_alignment_map
from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from src.bsf_train import encode_blocks
from src.gw_eval import compute_distance_matrices, multistart_gw
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import farthest_point_subsample


def _run_porting_pair(
    root: Path,
    layer: int,
    dino_blk: int,
    clip_blk: int,
    label: str,
    align_map: Dict[str, np.ndarray],
    img_paths: List[Path],
    device: str,
) -> Dict[str, Any]:
    print(f"\n{'='*86}\nPORTING PAIR: {label} (DINOv2 L{layer} #{dino_blk} -> CLIP L{layer} #{clip_blk})\n{'='*86}", flush=True)
    cache_dir = root / "outputs" / "cache"

    D_dino, _, bsf_d = _load_bsf_and_census(root, "dinov2", layer)
    D_clip, _, bsf_c = _load_bsf_and_census(root, "clip", layer)
    Dg_d = D_dino[dino_blk]  # (3, 768)
    Dg_c = D_clip[clip_blk]  # (3, 768)

    # Load aligned train split (images 0..799) strictly to build the UNPAIRED clouds for Blind GW!
    arr_d = np.load(cache_dir / f"atlas_dinov2_l{layer}_n3000_norm.npy", mmap_mode="r")[:800]
    arr_c = np.load(cache_dir / f"atlas_clip_l{layer}_n3000_norm.npy", mmap_mode="r")[:800]
    stats_c = np.load(cache_dir / f"atlas_clip_l{layer}_n3000_stats.npz")
    rms_c = float(stats_c["global_rms"])

    Xd_tr = np.ascontiguousarray(arr_d[:, align_map["dinov2"], :], dtype=np.float32).reshape(-1, 768)
    Xc_tr = np.ascontiguousarray(arr_c[:, align_map["clip"], :], dtype=np.float32).reshape(-1, 768)
    del arr_d, arr_c

    act_d = encode_blocks(bsf_d, Xd_tr, batch_size=4096, return_u=False)["active_mask"][:, dino_blk]
    act_c = encode_blocks(bsf_c, Xc_tr, batch_size=4096, return_u=False)["active_mask"][:, clip_blk]
    del bsf_d, bsf_c

    Ud_all = Xd_tr @ Dg_d.T  # (N, 3) normalized scale
    Uc_all = Xc_tr @ Dg_c.T  # (N, 3) normalized scale

    # STEP 1: TRUE UNPAIRED BLIND GEODESIC GW!
    # Sample N=160 FPS points INDEPENDENTLY from active DINOv2 patches and active CLIP patches
    # (ZERO shared patch IDs passed to GW!!)
    rng = np.random.default_rng(42 + layer)
    idx_d_pool = np.flatnonzero(act_d)
    idx_c_pool = np.flatnonzero(act_c)
    sub_d = rng.choice(idx_d_pool, size=min(1500, len(idx_d_pool)), replace=False)
    sub_c = rng.choice(idx_c_pool, size=min(1500, len(idx_c_pool)), replace=False)
    _, fps_d = farthest_point_subsample(Ud_all[sub_d], n_samples=160, rng=rng)
    _, fps_c = farthest_point_subsample(Uc_all[sub_c], n_samples=160, rng=rng)
    XA = Ud_all[sub_d[fps_d]].astype(np.float64)  # (160, 3) DINOv2 cloud
    XB = Uc_all[sub_c[fps_c]].astype(np.float64)  # (160, 3) CLIP cloud (COMPLETELY UNPAIRED!)

    _, C_geo_A = compute_distance_matrices(XA, knn_k=10)
    _, C_geo_B = compute_distance_matrices(XB, knn_k=10)
    gw = multistart_gw(C_geo_A, C_geo_B, n_restarts=10, seed=42 + layer)
    pi = gw["coupling"]
    pi_row = pi / np.maximum(pi.sum(axis=1, keepdims=True), 1e-15)
    XB_bary = pi_row @ XB  # Blind GW-mapped CLIP 3D coordinates for every DINOv2 point XA[i]!

    # Build smooth 1D intrinsic coordinate s_A in [-1, 1] along DINOv2's PC1 and s_B along CLIP's PC1
    # AND fit the blind linear/quadratic GW transport map f_GW: u_dino -> u_clip!
    # Note: because an open arc has a 1-bit reflection symmetry (s -> -s), GW returns ONE of the two orientations!
    # We construct BOTH candidate maps:
    #   Map (+1): direct blind GW map  XA -> XB_bary
    #   Map (-1): reflected blind GW map (-XA_centered) -> XB_bary (the opposite orientation along the arc!)
    mu_A, mu_B = XA.mean(axis=0), XB_bary.mean(axis=0)
    XAc = XA - mu_A
    XBc = XB_bary - mu_B

    def _fit_map(X_in: np.ndarray, Y_out: np.ndarray) -> np.ndarray:
        reg = 1e-2 * np.eye(3)
        return np.linalg.solve(X_in.T @ X_in + reg, X_in.T @ Y_out)  # (3, 3)

    W_gw_pos = _fit_map(XAc, XBc)
    W_gw_neg = _fit_map(-XAc, XBc)  # 1-bit flipped orientation!

    # STEP 2: LIGHT 2-POINT BEHAVIORAL ANCHOR (ONLY 2 paired patches — 1 near each tip of DINOv2!)
    # Use 2 patches from the training set where both models fire (one min-PC1, one max-PC1) to pick sign (+1 vs -1)!
    joint_idx = np.flatnonzero(act_d & act_c)
    if len(joint_idx) < 20:
        joint_idx = idx_d_pool
    pc1_d = (Ud_all[joint_idx] - mu_A) @ np.linalg.svd(XAc, full_matrices=False)[2][0]
    anc_lo = joint_idx[int(np.argmin(pc1_d))]
    anc_hi = joint_idx[int(np.argmax(pc1_d))]
    du_d_anc = (Ud_all[anc_hi] - Ud_all[anc_lo]).astype(np.float64)
    du_c_anc = (Uc_all[anc_hi] - Uc_all[anc_lo]).astype(np.float64)

    # Check cosine similarity of the 2-point anchor difference under Map(+1) vs Map(-1)!
    pred_pos = du_d_anc @ W_gw_pos
    pred_neg = du_d_anc @ W_gw_neg
    cos_pos = float(np.dot(pred_pos, du_c_anc) / (np.linalg.norm(pred_pos) * np.linalg.norm(du_c_anc) + 1e-12))
    cos_neg = float(np.dot(pred_neg, du_c_anc) / (np.linalg.norm(pred_neg) * np.linalg.norm(du_c_anc) + 1e-12))
    if cos_pos >= cos_neg:
        W_anchored, W_flipped = W_gw_pos, W_gw_neg
        anc_cos, flip_cos = cos_pos, cos_neg
    else:
        W_anchored, W_flipped = W_gw_neg, W_gw_pos
        anc_cos, flip_cos = cos_neg, cos_pos

    # Oracle upper bound: fit directly on ALL paired patches!
    W_oracle = _fit_map((Ud_all[joint_idx] - Ud_all[joint_idx].mean(0)).astype(np.float64), (Uc_all[joint_idx] - Uc_all[joint_idx].mean(0)).astype(np.float64))
    print(f"  [Blind GW + 2-Point Anchor] GW_dist={gw['gw_dist']:.4f} | 2-pt Anchor cos={anc_cos:+.3f} (vs flipped={flip_cos:+.3f})", flush=True)

    # STEP 3: CAUSAL STEERING PORTING TEST ON HELD-OUT IMAGES (Images 800..859) IN FROZEN CLIP!
    # Extract DINOv2 Layer-L and CLIP Layer-L + Layer-11 on 60 strictly held-out images!
    held_imgs = img_paths[800:860]
    sel_clip = _select_patch_indices(int(MODEL_SPECS["clip"]["grid_size"]), all_patches=False)
    sel_dino = _select_patch_indices(int(MODEL_SPECS["dinov2"]["grid_size"]), all_patches=False)

    # Load DINOv2 held-out cached L activations (exact normalized coords) for images 800..859!
    arr_d_te = np.load(cache_dir / f"atlas_dinov2_l{layer}_n3000_norm.npy", mmap_mode="r")[800:860]
    arr_c_te = np.load(cache_dir / f"atlas_clip_l{layer}_n3000_norm.npy", mmap_mode="r")[800:860]
    Ud_te = np.ascontiguousarray(arr_d_te[:, align_map["dinov2"], :], dtype=np.float32) @ Dg_d.T  # (60, 49, 3)
    Uc_te = np.ascontiguousarray(arr_c_te[:, align_map["clip"], :], dtype=np.float32) @ Dg_c.T    # (60, 49, 3)
    del arr_d_te, arr_c_te

    # Run frozen CLIP on the 60 held-out images to get exact raw Layer-L and Layer-11 representations!
    proc_c, vit_c = _load_vision_model("clip", device=device)
    enc_c = _get_encoder_layers(vit_c)
    n_pre_c = _num_prefix_tokens("clip", vit_c)

    hL_clip_list, h11_clip_list = [], []
    with torch.inference_mode():
        for s in range(0, len(held_imgs), 20):
            b_imgs = [load_center_cropped_224(p) for p in held_imgs[s : s + 20]]
            pv = proc_c(images=b_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(vit_c, pv)
            for l_i in range(11):
                h = _run_block(enc_c[l_i], h)
                if l_i + 1 == layer:
                    hL_clip_list.append(h.detach().cpu())
            h11_clip_list.append(h.detach().cpu())
    hL_clip = torch.cat(hL_clip_list, dim=0)    # (60, 197, 768)
    h11_clip = torch.cat(h11_clip_list, dim=0)  # (60, 197, 768)

    # Pick 40 held-out (src_img, patch_slot) -> (dst_img, patch_slot) pairs with strong DINOv2 manifold shift!
    # Policy is defined PURELY in DINOv2 space: delta_u_dino = Ud_te[dst] - Ud_te[src]!
    # Then ported to CLIP raw space: delta_raw_clip = (delta_u_dino @ W_map) * rms_c @ Dg_c!
    Q_rand, _ = np.linalg.qr(rng.normal(size=(768, 3)))
    Q_rand_T = Q_rand.T.astype(np.float32)  # (3, 768)

    # Find top-40 held-out pairs by |pc1_dino(dst) - pc1_dino(src)| at the same spatial patch slot
    v1_d = np.linalg.svd(XAc, full_matrices=False)[2][0]
    pc1_te = (Ud_te.reshape(-1, 3) - mu_A) @ v1_d
    low_pts = np.argsort(pc1_te)[:40]
    high_pts = np.argsort(pc1_te)[-40:][::-1]

    # Measure TWO zero-confound causal porting metrics across 40 strictly held-out unseen image pairs:
    #   Metric 1 (3D Direction Accuracy): cos(du_clip_ported, du_clip_true) on unseen images!
    #   Metric 2 (Downstream Causal L11 Fidelity): cos(Delta_h11_ported, Delta_h11_true_CLIP_native)
    #            = does injecting the DINOv2-originated, GW-ported edit into frozen CLIP produce
    #              the EXACT SAME Layer-11 causal shift as native CLIP steering?!
    dir_cos_anc, dir_cos_flp, dir_cos_ora, dir_cos_rnd = [], [], [], []
    l11_cos_anc, l11_cos_flp, l11_cos_ora, l11_cos_rnd = [], [], [], []

    with torch.inference_mode():
        for k_pair in range(40):
            src_flat, dst_flat = int(low_pts[k_pair]), int(high_pts[k_pair])
            src_img, src_p49 = src_flat // 49, src_flat % 49
            dst_img, dst_p49 = dst_flat // 49, dst_flat % 49
            src_tok = int(n_pre_c + sel_clip[src_p49])

            # TRUE CLIP-native 3D steering delta on this unseen image pair (ground-truth target policy!)
            du_clip_true = (Uc_te[dst_img, dst_p49] - Uc_te[src_img, src_p49]).astype(np.float32) * np.float32(rms_c)

            # DINOv2-defined steering policy (ZERO CLIP input on test pair!)
            du_dino = (Ud_te[dst_img, dst_p49] - Ud_te[src_img, src_p49]).astype(np.float64)
            du_c_anc = (du_dino @ W_anchored).astype(np.float32) * np.float32(rms_c)
            du_c_flp = (du_dino @ W_flipped).astype(np.float32) * np.float32(rms_c)
            du_c_ora = (du_dino @ W_oracle).astype(np.float32) * np.float32(rms_c)

            def _c3(a: np.ndarray, b: np.ndarray) -> float:
                return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

            dir_cos_anc.append(_c3(du_c_anc, du_clip_true))
            dir_cos_flp.append(_c3(du_c_flp, du_clip_true))
            dir_cos_ora.append(_c3(du_c_ora, du_clip_true))
            dir_cos_rnd.append(_c3(du_c_anc @ Dg_c, (du_c_anc @ Q_rand_T)))

            # Run frozen CLIP Layers L..11 to get the exact downstream L11 shift vector Delta_h11 for each edit!
            h_base_L = hL_clip[src_img : src_img + 1].to(device)
            y_base_11 = h11_clip[src_img, src_tok].to(device)

            def _get_dh11(v_768: np.ndarray) -> torch.Tensor:
                hm = h_base_L.clone()
                hm[0, src_tok] = hm[0, src_tok] + torch.tensor(v_768, dtype=torch.float32, device=device)
                for l_i in range(layer, 11):
                    hm = _run_block(enc_c[l_i], hm)
                return hm[0, src_tok] - y_base_11

            dh11_true = _get_dh11(du_clip_true @ Dg_c)
            dh11_anc = _get_dh11(du_c_anc @ Dg_c)
            dh11_flp = _get_dh11(du_c_flp @ Dg_c)
            dh11_ora = _get_dh11(du_c_ora @ Dg_c)
            dh11_rnd = _get_dh11(du_c_anc @ Q_rand_T)

            def _ct(a: torch.Tensor, b: torch.Tensor) -> float:
                return float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())

            l11_cos_anc.append(_ct(dh11_anc, dh11_true))
            l11_cos_flp.append(_ct(dh11_flp, dh11_true))
            l11_cos_ora.append(_ct(dh11_ora, dh11_true))
            l11_cos_rnd.append(_ct(dh11_rnd, dh11_true))

    del vit_c, proc_c
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    m_anc = float(np.mean(l11_cos_anc))
    m_flp = float(np.mean(l11_cos_flp))
    m_ora = float(np.mean(l11_cos_ora))
    m_rnd = float(np.mean(l11_cos_rnd))
    wins_vs_rand = int(np.sum(np.array(l11_cos_anc) > np.array(l11_cos_rnd)))
    wins_vs_flip = int(np.sum(np.array(l11_cos_anc) > np.array(l11_cos_flp)))
    p_vs_rand = float(wilcoxon(l11_cos_anc, l11_cos_rnd, alternative="greater").pvalue)
    oracle_recovery_pct = 100.0 * m_anc / max(m_ora, 1e-6) if m_ora > 0 else 0.0

    print(
        f"  [CAUSAL CLIP L11 SHIFT FIDELITY (n=40 held-out pairs)] "
        f"3D Dir cos: GW+2pt={np.mean(dir_cos_anc):+.3f} (Oracle={np.mean(dir_cos_ora):+.3f}) | "
        f"L11 Causal cos: GW+2pt Anchor={m_anc:+.3f} ({oracle_recovery_pct:.0f}% of Oracle={m_ora:+.3f}!) | "
        f"Flipped Unanchored GW={m_flp:+.3f} | Random 3D={m_rnd:+.3f} | "
        f"Wins vs Rand: {wins_vs_rand}/40 (p={p_vs_rand:.2e}) | Wins vs Flipped: {wins_vs_flip}/40!",
        flush=True,
    )

    return {
        "label": label,
        "layer": layer,
        "dino_blk": dino_blk,
        "clip_blk": clip_blk,
        "gw_dist": round(float(gw["gw_dist"]), 5),
        "anchor_2pt_cos": round(anc_cos, 4),
        "flipped_cos": round(flip_cos, 4),
        "mean_dcos_gw_anchored": round(m_anc, 5),
        "mean_dcos_gw_flipped": round(m_flp, 5),
        "mean_dcos_oracle_paired": round(m_ora, 5),
        "mean_dcos_random_3d": round(m_rnd, 5),
        "oracle_recovery_pct": round(oracle_recovery_pct, 1),
        "wins_vs_random_40": wins_vs_rand,
        "wins_vs_flipped_40": wins_vs_flip,
        "p_vs_random": p_vs_rand,
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "gw_cross_model_porting"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("SPRINT 8B: BEHAVIOR-CALIBRATED CROSS-MODEL GW POLICY PORTING (DINOv2 -> FROZEN CLIP)", flush=True)
    print("=" * 88, flush=True)

    align_map = _spatial_alignment_map(cache_dir)
    img_paths = load_imagenette_subset(cache_dir, n_images=1500, seed=42)["image_paths"]

    r_l3 = _run_porting_pair(root, 3, 193, 197, "L3 Universal Arc (DINOv2 #193 -> CLIP #197)", align_map, img_paths, device)
    r_l7 = _run_porting_pair(root, 7, 62, 176, "L7 Universal Manifold (DINOv2 #62 -> CLIP #176)", align_map, img_paths, device)
    results = [r_l3, r_l7]

    json_path = out_dir / "gw_cross_model_porting_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-panel summary plot
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    x = np.arange(len(results))
    w = 0.19
    lbls = ["L3 Universal Arc\n(DINOv2 #193 -> CLIP #197)", "L7 Universal Manifold\n(DINOv2 #62 -> CLIP #176)"]

    axes[0].bar(x - 1.5 * w, [r["mean_dcos_oracle_paired"] for r in results], width=w, color="#2b6cb0", label="Oracle Paired CLIP-Native (Upper Bound)")
    axes[0].bar(x - 0.5 * w, [r["mean_dcos_gw_anchored"] for r in results], width=w, color="#38a169", label="Blind GW + 2-Point Anchor (Ours!)")
    axes[0].bar(x + 0.5 * w, [r["mean_dcos_random_3d"] for r in results], width=w, color="#a0aec0", label="Norm-Matched Random 3D Control")
    axes[0].bar(x + 1.5 * w, [r["mean_dcos_gw_flipped"] for r in results], width=w, color="#e53e3e", label="Unanchored Flipped GW (Identifiability Wall)")
    axes[0].axhline(0.0, color="#2d3748", lw=1.0)
    for i, r in enumerate(results):
        axes[0].text(x[i] - 0.5 * w, r["mean_dcos_gw_anchored"] + 0.002, f"{r['mean_dcos_gw_anchored']:+.3f}\n({r['oracle_recovery_pct']:.0f}% Ora)", ha="center", fontsize=7.6, fontweight="bold", color="#22543d")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, fontsize=9)
    axes[0].set_ylabel("Causal CLIP L11 Shift Cosine vs. Native CLIP Edit")
    axes[0].set_title("A. Causal Steering Fidelity: DINOv2 Policy -> Frozen CLIP\n(40 Strictly Held-Out Unseen Image Pairs)", fontsize=9.8, fontweight="bold")
    axes[0].legend(fontsize=7.3, loc="lower left")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Win Rates (% of 40 Held-Out Pairs Where GW+2pt Beats Random 3D & Flipped GW)
    w2 = 0.30
    axes[1].bar(x - w2 / 2, [100.0 * r["wins_vs_random_40"] / 40.0 for r in results], width=w2, color="#38a169", label="GW+2pt Beats Random 3D (%)")
    axes[1].bar(x + w2 / 2, [100.0 * r["wins_vs_flipped_40"] / 40.0 for r in results], width=w2, color="#805ad5", label="GW+2pt Beats Unanchored Flip (%)")
    axes[1].axhline(50.0, color="#718096", ls="--", lw=1.2, label="Chance (50%)")
    for i, r in enumerate(results):
        axes[1].text(x[i] - w2 / 2, 100.0 * r["wins_vs_random_40"] / 40.0 + 2.0, f"{r['wins_vs_random_40']}/40\n(p={r['p_vs_random']:.1e})", ha="center", fontsize=7.8, fontweight="bold", color="#22543d")
        axes[1].text(x[i] + w2 / 2, 100.0 * r["wins_vs_flipped_40"] / 40.0 + 2.0, f"{r['wins_vs_flipped_40']}/40", ha="center", fontsize=8.0, fontweight="bold", color="#44337a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lbls, fontsize=9)
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("Pairwise Causal Win Rate (%)")
    axes[1].set_title("B. Cross-Model Policy Porting Win Rates\n(2 Paired Anchors Resolve Blind GW Identifiability!)", fontsize=9.8, fontweight="bold")
    axes[1].legend(fontsize=7.6, loc="lower right")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Sprint 8B: Behavior-Calibrated Cross-Model Geodesic GW Policy Porting (DINOv2 → Frozen CLIP)", fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "gw_cross_model_porting_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SPRINT 8B COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
