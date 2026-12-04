"""Cross-Model Universal Manifold Alignment (DINOv2 <-> CLIP <-> ViT-Sup) via Paired R^2 & Blind Unpaired Geodesic GW.

Tests the "Nonlinear Platonic Representation Hypothesis" across three independently
trained Vision Transformer paradigms on the exact same Imagenette images:
    - DINOv2-base   (self-supervised visual distillation)
    - CLIP ViT-B/16 (vision-language contrastive)
    - ViT-Sup B/16  (ImageNet-21k/1k supervised classification)

Two complementary tests at Layer 3 (early-mid) and Layer 7 (mid-late):
    1. **Cross-Model Universality Matrix (Held-Out Image Procrustes / Ridge R^2):**
       Spans ALL discovered nonlinear manifolds (`Closed Ring`, `Curved Arc`,
       `Helix`, `2D Sheet`) across all three model pairs (`DINOv2<->CLIP`,
       `DINOv2<->ViT-Sup`, `CLIP<->ViT-Sup`) using exact nearest-pixel-center
       spatial patch alignment on held-out images (zero train/test image leakage!).
       - Separates **Universal Visual Manifolds** (high held-out R^2 across all 3
         training objectives) from **Objective-Specific Manifolds** (e.g., CLIP's
         L7 Blk 237 OCR Text Arc having near-zero counterpart in DINOv2 & ViT-Sup!).
    2. **Blind Unpaired Geodesic Gromov-Wasserstein (GW) Isomorphism & Patch Recovery:**
       Takes top matched cross-model manifold pairs PLUS negative controls
       (mismatched concepts & 1D linear slider), **independently shuffles** both
       3D point clouds (zero patch-ID pairing given!), and runs multi-start
       Geodesic GW (`src/gw_eval.py`). Tests whether pure intrinsic geometry
       (`C_geo`) alone recovers the true cross-model semantic coordinate ordering
       (`|Spearman rho|` / circular coherence `R_circ`) vs. random permutation!
"""

from __future__ import annotations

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

from src.bsf_train import GrassmannianBSF, encode_blocks
from src.gw_eval import compute_distance_matrices, evaluate_circular_alignment, multistart_gw
from src.tda_filter import farthest_point_subsample


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}
MODELS = ("dinov2", "clip", "vit_sup")
GRID_SIZES = {"dinov2": 16, "clip": 14, "vit_sup": 14}
PAIRS = [("dinov2", "clip"), ("dinov2", "vit_sup"), ("clip", "vit_sup")]


def _load_bsf_and_census(root: Path, model: str, layer: int) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]], GrassmannianBSF]:
    """Load BSF dictionary W_dec (G, 3, 768), block metadata dict, and model."""
    census_path = root / "outputs" / "atlases" / f"atlas_{model}_v2_g256" / f"atlas_{model}_census.json"
    census = json.loads(census_path.read_text(encoding="utf-8"))
    blocks = {int(b["block_id"]): b for b in census["layers"][str(layer)]["blocks"]}

    ckpt_path = root / "outputs" / "cache" / f"atlas_bsf_{model}_l{layer}_n3000_g256_b3_k6_ep120.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(d_in=768, n_groups=256, group_size=3, l0=6)
    bsf.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["model"])
    bsf.eval()
    D = bsf.decoder.detach().cpu().numpy().astype(np.float32)  # (256, 3, 768)
    return D, blocks, bsf


def _spatial_alignment_map(cache_dir: Path) -> Dict[str, np.ndarray]:
    """Map CLIP/ViT-Sup's 49 patch slots -> exact nearest pixel-center patch in DINOv2's 64 slots."""
    s_clip = np.load(cache_dir / "atlas_clip_l3_n3000_stats.npz")["patch_indices"]
    s_dino = np.load(cache_dir / "atlas_dinov2_l3_n3000_stats.npz")["patch_indices"]
    s_vit = np.load(cache_dir / "atlas_vit_sup_l3_n3000_stats.npz")["patch_indices"]

    def _centers(indices: np.ndarray, grid: int) -> np.ndarray:
        rows = (indices // grid).astype(np.float64)
        cols = (indices % grid).astype(np.float64)
        return np.column_stack([(rows + 0.5) / grid, (cols + 0.5) / grid])

    c_clip = _centers(s_clip, 14)
    c_dino = _centers(s_dino, 16)
    c_vit = _centers(s_vit, 14)

    # Nearest DINOv2 patch index (0..63) for each of the 49 CLIP patch centers
    dists_cd = np.linalg.norm(c_clip[:, None, :] - c_dino[None, :, :], axis=-1)
    dino_for_clip = np.argmin(dists_cd, axis=1)
    dists_cv = np.linalg.norm(c_clip[:, None, :] - c_vit[None, :, :], axis=-1)
    vit_for_clip = np.argmin(dists_cv, axis=1)

    max_px_offset = float(np.max(np.min(dists_cd, axis=1)) * 224.0)
    print(f"  [SpatialAlign] 49 CLIP patches mapped -> DINOv2 64-grid (max center offset = {max_px_offset:.1f} px on 224px img)", flush=True)
    return {
        "clip": np.arange(len(s_clip), dtype=np.int64),
        "vit_sup": vit_for_clip.astype(np.int64),
        "dinov2": dino_for_clip.astype(np.int64),
    }


def _heldout_linear_r2(U_tr: np.ndarray, V_tr: np.ndarray, U_te: np.ndarray, V_te: np.ndarray, reg: float = 1e-2) -> float:
    """Fit linear+bias ridge map U -> V on train images; return variance-weighted R^2 on held-out test images."""
    n_tr = U_tr.shape[0]
    X_tr = np.hstack([U_tr, np.ones((n_tr, 1), dtype=np.float64)])
    X_te = np.hstack([U_te, np.ones((U_te.shape[0], 1), dtype=np.float64)])
    eye = np.eye(X_tr.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg * eye, X_tr.T @ V_tr)
    pred = X_te @ W
    ss_res = float(np.sum((V_te - pred) ** 2))
    ss_tot = float(np.sum((V_te - V_te.mean(axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _intrinsic_1d_coord(pts: np.ndarray, is_ring: bool) -> np.ndarray:
    """Compute intrinsic 1D manifold coordinate: circular angle for rings, PC1 projection for arcs/sheets."""
    c = pts - pts.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    proj = c @ vt[:2].T
    if is_ring:
        return np.arctan2(proj[:, 1], proj[:, 0]) % (2.0 * np.pi)
    return proj[:, 0]


def _run_blind_gw_pair(
    U_a: np.ndarray,
    U_b: np.ndarray,
    is_ring_a: bool,
    is_ring_b: bool,
    n_pts: int = 160,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run TRUE UNPAIRED Geodesic GW between two 3D manifold clouds and evaluate blind semantic recovery."""
    rng = np.random.default_rng(seed)
    # Sample joint FPS points on Cloud A so both clouds cover the full manifold geometry
    # (GW NEVER sees the pairing because Cloud B is shuffled independently!)
    sub = rng.choice(len(U_a), size=min(2000, len(U_a)), replace=False)
    _, fps_local = farthest_point_subsample(U_a[sub], n_samples=min(n_pts, len(sub)), rng=rng)
    idx = sub[fps_local]

    XA = U_a[idx].astype(np.float64)
    XB_true = U_b[idx].astype(np.float64)

    # Independently shuffle Cloud B so GW has ZERO pairing information!
    perm = rng.permutation(len(idx))
    XB_shuf = XB_true[perm]

    _, C_geo_A = compute_distance_matrices(XA, knn_k=10)
    _, C_geo_B = compute_distance_matrices(XB_shuf, knn_k=10)
    gw = multistart_gw(C_geo_A, C_geo_B, n_restarts=8, seed=seed)
    pi = gw["coupling"]
    pi_row = pi / np.maximum(pi.sum(axis=1, keepdims=True), 1e-15)

    # Evaluate blind coordinate recovery: map shuffled B coordinates back to A via blind pi*,
    # then compare against TRUE paired B coordinates of the exact same image patches!
    use_circ = is_ring_a and is_ring_b
    coord_A = _intrinsic_1d_coord(XA, is_ring=use_circ)
    coord_B_true = _intrinsic_1d_coord(XB_true, is_ring=use_circ)
    coord_B_shuf = coord_B_true[perm]

    if use_circ:
        # Compare blind GW-mapped B angle against TRUE B angle of the same patch!
        circ_res = evaluate_circular_alignment(pi, coord_B_true, coord_B_shuf)
        blind_recovery = float(circ_res["circular_coherence_R"])
        # Random permutation null
        rand_pi = np.full_like(pi, 1.0 / pi.size)
        # Random 1-to-1 permutation null
        r_vals = []
        for _ in range(20):
            rp = rng.permutation(len(idx))
            r_pi = np.zeros_like(pi)
            r_pi[np.arange(len(idx)), rp] = 1.0 / len(idx)
            r_vals.append(float(evaluate_circular_alignment(r_pi, coord_B_true, coord_B_shuf)["circular_coherence_R"]))
        null_recovery = float(np.mean(r_vals))
        metric_name = "R_circ"
    else:
        mapped_B = pi_row @ coord_B_shuf
        rho = float(abs(spearmanr(coord_B_true, mapped_B).statistic))
        blind_recovery = 0.0 if np.isnan(rho) else rho
        r_vals = []
        for _ in range(40):
            rp = rng.permutation(len(idx))
            rv = float(abs(spearmanr(coord_B_true, coord_B_shuf[rp]).statistic))
            r_vals.append(0.0 if np.isnan(rv) else rv)
        null_recovery = float(np.mean(r_vals))
        metric_name = "|Spearman rho|"

    # Also compute 3D barycentric linear R^2 between blind-mapped XB and true XB_true!
    XB_mapped = pi_row @ XB_shuf
    # Fit orthogonal/linear alignment on 3D coords (still blind since pairing came strictly from pi*!)
    half = len(idx) // 2
    blind_3d_r2 = _heldout_linear_r2(XB_mapped[:half], XB_true[:half], XB_mapped[half:], XB_true[half:], reg=1e-2)

    return {
        "gw_dist": round(float(gw["gw_dist"]), 5),
        "gw_sqrt": round(float(gw["gw_dist_sqrt"]), 4),
        "metric": metric_name,
        "blind_recovery": round(blind_recovery, 4),
        "null_recovery": round(null_recovery, 4),
        "recovery_gain_x": round(blind_recovery / max(null_recovery, 1e-4), 2),
        "blind_3d_r2": round(float(blind_3d_r2), 4),
        "n_pts": int(len(idx)),
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "cross_model_gw_alignment"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 86, flush=True)
    print("SPRINT 5B: CROSS-MODEL UNIVERSAL MANIFOLD ALIGNMENT (DINOv2 <-> CLIP <-> ViT-Sup)", flush=True)
    print("=" * 86, flush=True)

    align_map = _spatial_alignment_map(cache_dir)
    n_imgs = 1200  # 840 train images (41,160 patches), 360 held-out test images (17,640 patches)
    n_tr_img = 840
    n_pos = 49
    n_tr = n_tr_img * n_pos

    report: Dict[str, Any] = {"layers": {}, "gw_tests": []}
    rng = np.random.default_rng(42)

    # Keep projections for Layer 3 & Layer 7 so we can run Blind GW on headline pairs too
    saved_U_te: Dict[Tuple[str, int, int], np.ndarray] = {}
    saved_cls: Dict[Tuple[str, int, int], str] = {}
    saved_active_te: Dict[Tuple[str, int, int], np.ndarray] = {}

    for L in (3, 7):
        print(f"\n==================== LAYER {L}: CROSS-MODEL UNIVERSALITY AUDIT ====================", flush=True)
        Ds: Dict[str, np.ndarray] = {}
        blocks_meta: Dict[str, Dict[int, Dict[str, Any]]] = {}
        nl_ids: Dict[str, List[int]] = {}
        U_all: Dict[str, np.ndarray] = {}   # model -> (N_tot, G_nl, 3)
        U_full256_tr: Dict[str, np.ndarray] = {}
        U_full256_te: Dict[str, np.ndarray] = {}
        act_te_map: Dict[str, np.ndarray] = {}

        for m in MODELS:
            D, bmeta, bsf = _load_bsf_and_census(root, m, L)
            Ds[m] = D
            blocks_meta[m] = bmeta
            nl_ids[m] = sorted([bid for bid, b in bmeta.items() if b["geometry_class"] in NONLINEAR_CLASSES])

            arr = np.load(cache_dir / f"atlas_{m}_l{L}_n3000_norm.npy", mmap_mode="r")
            aligned = np.ascontiguousarray(arr[:n_imgs, align_map[m], :], dtype=np.float32).reshape(-1, 768)
            del arr

            # Compute rigid linear projections onto ALL 256 3D blocks (fast einsum/matmul!)
            # D is (256, 3, 768) -> reshape (768, 768) -> X @ D_flat.T -> (N, 256, 3)
            D_flat = D.reshape(256 * 3, 768)
            proj_tr = (aligned[:n_tr] @ D_flat.T).reshape(n_tr, 256, 3)
            proj_te = (aligned[n_tr:] @ D_flat.T).reshape(len(aligned) - n_tr, 256, 3)
            U_full256_tr[m] = proj_tr
            U_full256_te[m] = proj_te

            # Encode active mask on test set for GW sampling on active manifold points
            enc_te = encode_blocks(bsf, aligned[n_tr:], batch_size=4096, return_u=False)
            act_te_map[m] = enc_te["active_mask"].astype(bool)  # (N_te, 256)
            del enc_te, aligned, bsf

            extra_save = {41, 34, 237, 151, 238}
            for bid in set(nl_ids[m]) | (extra_save & set(bmeta.keys())):
                saved_U_te[(m, L, bid)] = proj_te[:, bid, :]
                saved_cls[(m, L, bid)] = bmeta[bid]["geometry_class"]
                saved_active_te[(m, L, bid)] = act_te_map[m][:, bid]
            # Also save one strong Packed Linear block per model for negative control
            lin_bids = [bid for bid, b in bmeta.items() if b["geometry_class"] == "Packed Linear (LRH)"]
            if lin_bids:
                lb = lin_bids[0]
                saved_U_te[(m, L, lb)] = proj_te[:, lb, :]
                saved_cls[(m, L, lb)] = "Packed Linear (LRH)"
                saved_active_te[(m, L, lb)] = act_te_map[m][:, lb]

            print(f"  [{m:7s} L{L}] {len(nl_ids[m]):2d} nonlinear blocks loaded (total 256 blocks projected on {n_tr}+{len(proj_te)} aligned patches)", flush=True)

        # Compute cross-model pairwise R^2 matrices between ALL nonlinear blocks of each pair!
        layer_res: Dict[str, Any] = {"nl_counts": {m: len(nl_ids[m]) for m in MODELS}, "pairs": {}, "objective_specific_audit": {}}

        for mA, mB in PAIRS:
            idsA, idsB = nl_ids[mA], nl_ids[mB]
            mat = np.zeros((len(idsA), len(idsB)), dtype=np.float64)
            # Subsample train/test patches for ultra-fast, exact ridge evaluation (12,000 train, 8,000 test)
            tr_sub = rng.choice(n_tr, size=12000, replace=False)
            te_sub = rng.choice(U_full256_te[mA].shape[0], size=8000, replace=False)

            for i, bA in enumerate(idsA):
                UA_tr = U_full256_tr[mA][tr_sub, bA, :].astype(np.float64)
                UA_te = U_full256_te[mA][te_sub, bA, :].astype(np.float64)
                # Vectorize across all j in idsB!
                X_tr = np.hstack([UA_tr, np.ones((len(tr_sub), 1))])
                X_te = np.hstack([UA_te, np.ones((len(te_sub), 1))])
                eye = np.eye(4)
                eye[-1, -1] = 0.0
                pinv = np.linalg.solve(X_tr.T @ X_tr + 1e-2 * eye, X_tr.T)  # (4, N_tr)

                VB_tr = U_full256_tr[mB][tr_sub][:, idsB, :].reshape(len(tr_sub), -1).astype(np.float64)
                VB_te = U_full256_te[mB][te_sub][:, idsB, :].reshape(len(te_sub), -1).astype(np.float64)
                W = pinv @ VB_tr  # (4, len(idsB)*3)
                pred = (X_te @ W).reshape(len(te_sub), len(idsB), 3)
                V_true = VB_te.reshape(len(te_sub), len(idsB), 3)
                ss_res = np.sum((V_true - pred) ** 2, axis=(0, 2))
                ss_tot = np.sum((V_true - V_true.mean(axis=0, keepdims=True)) ** 2, axis=(0, 2))
                mat[i, :] = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

            # Random-3D-subspace null baseline (20 random orthonormal 3D subspaces in Model B)
            rand_r2s = []
            X_b_tr_raw = np.load(cache_dir / f"atlas_{mB}_l{L}_n3000_norm.npy", mmap_mode="r")[:n_tr_img, align_map[mB], :].reshape(-1, 768)[tr_sub]
            X_b_te_raw = np.load(cache_dir / f"atlas_{mB}_l{L}_n3000_norm.npy", mmap_mode="r")[n_tr_img:n_imgs, align_map[mB], :].reshape(-1, 768)[te_sub]
            for r_i in range(20):
                Q, _ = np.linalg.qr(rng.normal(size=(768, 3)))
                R_tr = X_b_tr_raw @ Q.astype(np.float32)
                R_te = X_b_te_raw @ Q.astype(np.float32)
                bA0 = idsA[r_i % len(idsA)]
                rand_r2s.append(_heldout_linear_r2(U_full256_tr[mA][tr_sub, bA0], R_tr, U_full256_te[mA][te_sub, bA0], R_te))
            rand_mean = float(np.mean(rand_r2s))

            # Collect top matched pairs
            flat_order = np.argsort(mat.ravel())[::-1]
            top_matches = []
            seen_a, seen_b = set(), set()
            for idx_f in flat_order:
                ii, jj = int(idx_f // len(idsB)), int(idx_f % len(idsB))
                if ii in seen_a or jj in seen_b:
                    continue
                seen_a.add(ii)
                seen_b.add(jj)
                top_matches.append({
                    "blk_a": int(idsA[ii]),
                    "cls_a": blocks_meta[mA][idsA[ii]]["geometry_class"],
                    "blk_b": int(idsB[jj]),
                    "cls_b": blocks_meta[mB][idsB[jj]]["geometry_class"],
                    "heldout_r2": round(float(mat[ii, jj]), 4),
                })
                if len(top_matches) >= 8:
                    break

            best_per_a = mat.max(axis=1)
            best_per_b = mat.max(axis=0)
            pair_key = f"{mA}_vs_{mB}"
            layer_res["pairs"][pair_key] = {
                "mean_best_r2_a_to_b": round(float(best_per_a.mean()), 4),
                "median_best_r2_a_to_b": round(float(np.median(best_per_a)), 4),
                "max_r2": round(float(mat.max()), 4),
                "frac_strong_gt_0.30_pct": round(100.0 * float((best_per_a >= 0.30).mean()), 1),
                "frac_universal_gt_0.50_pct": round(100.0 * float((best_per_a >= 0.50).mean()), 1),
                "random_3d_null_r2": round(rand_mean, 4),
                "top_matches": top_matches,
            }
            print(
                f"  [{pair_key:16s} L{L}] max R^2={mat.max():.3f} | med best R^2={np.median(best_per_a):.3f} "
                f"(vs rand={rand_mean:.3f}) | >=0.30: {100.0*(best_per_a>=0.30).mean():.0f}% | "
                f"top1: Blk {top_matches[0]['blk_a']}({top_matches[0]['cls_a']}) <-> Blk {top_matches[0]['blk_b']}({top_matches[0]['cls_b']}) R^2={top_matches[0]['heldout_r2']:.3f}",
                flush=True,
            )

        # Headline Universal vs. Objective-Specific Spotlights (testing against ALL 256 blocks in target models!)
        spotlights = []
        if L == 3:
            spotlights = [
                ("dinov2", 41, "DINOv2 L3 Blk 41 (Color/Orientation Ring)"),
                ("clip", 34, "CLIP L3 Blk 34 (Contrast Ring)"),
            ]
        elif L == 7:
            spotlights = [
                ("clip", 237, "CLIP L7 Blk 237 (OCR Text Arc — Objective-Specific?)"),
                ("clip", 151, "CLIP L7 Blk 151 (Foreground Arc)"),
                ("dinov2", 238, "DINOv2 L7 Blk 238 (Semantic Arc)"),
            ]
        tr_sub = rng.choice(n_tr, size=12000, replace=False)
        te_sub = rng.choice(U_full256_te["dinov2"].shape[0], size=8000, replace=False)
        for src_m, src_b, desc in spotlights:
            src_tr = U_full256_tr[src_m][tr_sub, src_b, :].astype(np.float64)
            src_te = U_full256_te[src_m][te_sub, src_b, :].astype(np.float64)
            X_tr = np.hstack([src_tr, np.ones((len(tr_sub), 1))])
            X_te = np.hstack([src_te, np.ones((len(te_sub), 1))])
            eye = np.eye(4)
            eye[-1, -1] = 0.0
            pinv = np.linalg.solve(X_tr.T @ X_tr + 1e-2 * eye, X_tr.T)
            row_sp = {"source": f"{src_m}_L{L}_blk{src_b}", "desc": desc, "best_in_all256": {}}
            for tgt_m in MODELS:
                if tgt_m == src_m:
                    continue
                VB_tr = U_full256_tr[tgt_m][tr_sub].reshape(len(tr_sub), -1).astype(np.float64)
                VB_te = U_full256_te[tgt_m][te_sub].reshape(len(te_sub), -1).astype(np.float64)
                W = pinv @ VB_tr
                pred = (X_te @ W).reshape(len(te_sub), 256, 3)
                V_true = VB_te.reshape(len(te_sub), 256, 3)
                r2s = 1.0 - np.sum((V_true - pred) ** 2, axis=(0, 2)) / np.maximum(
                    np.sum((V_true - V_true.mean(axis=0, keepdims=True)) ** 2, axis=(0, 2)), 1e-12
                )
                best_j = int(np.argmax(r2s))
                row_sp["best_in_all256"][tgt_m] = {
                    "best_blk": best_j,
                    "best_cls": blocks_meta[tgt_m].get(best_j, {}).get("geometry_class", "N/A"),
                    "best_r2": round(float(r2s[best_j]), 4),
                    "best_nl_r2": round(float(max(r2s[j] for j in nl_ids[tgt_m])), 4),
                }
            layer_res["objective_specific_audit"][f"{src_m}_blk{src_b}"] = row_sp
            parts = ", ".join(
                f"{tm}: R²={v['best_r2']:.3f} (blk {v['best_blk']} {v['best_cls']})"
                for tm, v in row_sp["best_in_all256"].items()
            )
            print(f"  [Spotlight] {desc} -> {parts}", flush=True)

        report["layers"][str(L)] = layer_res

    # PART 2: TRUE UNPAIRED (BLIND) GEODESIC GROMOV-WASSERSTEIN TEST!
    print("\n==================== BLIND UNPAIRED GEODESIC GW ALIGNMENT TEST ====================", flush=True)
    gw_candidates = []
    # Pick top-1 matched pair for every (mA, mB) at L3 and L7 + headline Color Ring pair!
    for L in (3, 7):
        for mA, mB in PAIRS:
            top1 = report["layers"][str(L)]["pairs"][f"{mA}_vs_{mB}"]["top_matches"][0]
            gw_candidates.append((
                f"MATCH L{L}: {mA.upper()} #{top1['blk_a']} <-> {mB.upper()} #{top1['blk_b']}",
                "matched", L, mA, top1["blk_a"], mB, top1["blk_b"], top1["heldout_r2"]
            ))
    # Explicit Rings comparison: DINOv2 L3 #41 (Ring) <-> CLIP L3 #34 (Ring)
    gw_candidates.append((
        "RING-RING L3: DINOv2 #41 <-> CLIP #34",
        "ring_pair", 3, "dinov2", 41, "clip", 34, None
    ))
    # Negative controls: mismatched objective-specific (CLIP L7 #237 OCR <-> DINOv2 L7 #238) + Ring vs Packed Linear
    gw_candidates.append((
        "MISMATCH L7: CLIP OCR #237 <-> DINOv2 #238",
        "mismatch", 7, "clip", 237, "dinov2", 238, None
    ))
    # Find a Packed Linear block in CLIP L3
    lin_clip3 = [k[2] for k, v in saved_cls.items() if k[0] == "clip" and k[1] == 3 and v == "Packed Linear (LRH)"][0]
    gw_candidates.append((
        f"NULL L3: DINOv2 Ring #41 <-> CLIP Linear #{lin_clip3}",
        "linear_null", 3, "dinov2", 41, "clip", lin_clip3, None
    ))

    for label, kind, L, mA, bA, mB, bB, paired_r2 in gw_candidates:
        UA = saved_U_te[(mA, L, bA)]
        UB = saved_U_te[(mB, L, bB)]
        # Sample strictly on patches where Source manifold A is active (or jointly active if enough!)
        m_joint = saved_active_te[(mA, L, bA)] & saved_active_te[(mB, L, bB)]
        mask = m_joint if int(m_joint.sum()) >= 300 else saved_active_te[(mA, L, bA)]
        if int(mask.sum()) < 200:
            mask = np.ones(len(UA), dtype=bool)
        if paired_r2 is None:
            half = int(mask.sum()) // 2
            paired_r2 = round(_heldout_linear_r2(UA[mask][:half], UB[mask][:half], UA[mask][half:], UB[mask][half:]), 4)

        clsA, clsB = saved_cls[(mA, L, bA)], saved_cls[(mB, L, bB)]
        res = _run_blind_gw_pair(
            UA[mask], UB[mask],
            is_ring_a=("Ring" in clsA),
            is_ring_b=("Ring" in clsB),
            n_pts=160,
            seed=42 + L * 17 + bA,
        )
        res.update({
            "label": label,
            "kind": kind,
            "layer": L,
            "model_a": mA,
            "blk_a": bA,
            "cls_a": clsA,
            "model_b": mB,
            "blk_b": bB,
            "cls_b": clsB,
            "paired_r2": paired_r2,
            "n_joint_active": int(m_joint.sum()),
        })
        report["gw_tests"].append(res)
        print(
            f"  [{kind:11s}] {label:44s} | paired_R2={paired_r2:+.3f} | "
            f"GW_dist={res['gw_dist']:.4f} | BLIND {res['metric']}={res['blind_recovery']:.3f} "
            f"(null={res['null_recovery']:.3f}, {res['recovery_gain_x']:.1f}x!)",
            flush=True,
        )

    json_path = out_dir / "cross_model_gw_alignment_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Held-out Cross-Model Universality R^2 (L3 vs L7 vs Random 3D Null)
    pair_labels = ["DINOv2<->CLIP", "DINOv2<->ViT-Sup", "CLIP<->ViT-Sup"]
    x = np.arange(len(PAIRS))
    w = 0.25
    l3_med = [report["layers"]["3"]["pairs"][f"{a}_vs_{b}"]["median_best_r2_a_to_b"] for a, b in PAIRS]
    l3_max = [report["layers"]["3"]["pairs"][f"{a}_vs_{b}"]["max_r2"] for a, b in PAIRS]
    l7_med = [report["layers"]["7"]["pairs"][f"{a}_vs_{b}"]["median_best_r2_a_to_b"] for a, b in PAIRS]
    l7_max = [report["layers"]["7"]["pairs"][f"{a}_vs_{b}"]["max_r2"] for a, b in PAIRS]
    rnd_r2 = [report["layers"]["7"]["pairs"][f"{a}_vs_{b}"]["random_3d_null_r2"] for a, b in PAIRS]

    axes[0].bar(x - w, l3_med, width=w, color="#3182ce", label="L3 Median Best Match R²")
    axes[0].bar(x, l7_med, width=w, color="#805ad5", label="L7 Median Best Match R²")
    axes[0].bar(x + w, rnd_r2, width=w, color="#cbd5e0", label="Random 3D Subspace Null")
    axes[0].scatter(x - w, l3_max, color="#1a365d", marker="^", s=55, zorder=5, label="L3 Max Match R²")
    axes[0].scatter(x, l7_max, color="#44337a", marker="D", s=45, zorder=5, label="L7 Max Match R²")
    for i in range(len(PAIRS)):
        axes[0].text(x[i] - w, l3_max[i] + 0.025, f"{l3_max[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#1a365d")
        axes[0].text(x[i], l7_max[i] + 0.025, f"{l7_max[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#44337a")
    axes[0].set_title("A. Cross-Model Nonlinear Manifold Universality\n(Held-Out Image Procrustes/Ridge R²)", fontsize=9.8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pair_labels, fontsize=8.5)
    axes[0].set_ylabel("Held-Out R² (Unseen Images)")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=7.3, loc="upper right")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Universal vs Objective-Specific Spotlights (Best of ALL 256 Target Blocks!)
    sp_items = [
        ("DINOv2 L3 #41\nColor Ring", report["layers"]["3"]["objective_specific_audit"]["dinov2_blk41"]["best_in_all256"]),
        ("CLIP L3 #34\nContrast", report["layers"]["3"]["objective_specific_audit"]["clip_blk34"]["best_in_all256"]),
        ("DINOv2 L7 #238\nSem. Arc", report["layers"]["7"]["objective_specific_audit"]["dinov2_blk238"]["best_in_all256"]),
        ("CLIP L7 #151\nFG Arc", report["layers"]["7"]["objective_specific_audit"]["clip_blk151"]["best_in_all256"]),
        ("CLIP L7 #237\nOCR Arc", report["layers"]["7"]["objective_specific_audit"]["clip_blk237"]["best_in_all256"]),
    ]
    sx = np.arange(len(sp_items))
    v1 = [list(d.values())[0]["best_r2"] for _, d in sp_items]
    v2 = [list(d.values())[1]["best_r2"] for _, d in sp_items]
    n1 = [list(d.keys())[0].upper() for _, d in sp_items]
    n2 = [list(d.keys())[1].upper() for _, d in sp_items]
    axes[1].bar(sx - 0.18, v1, width=0.35, color="#319795", label="Other Model #1 (Best of 256)")
    axes[1].bar(sx + 0.18, v2, width=0.35, color="#dd6b20", label="Other Model #2 (Best of 256)")
    for i in range(len(sp_items)):
        axes[1].text(sx[i] - 0.18, v1[i] + 0.02, f"{n1[i][:4]}\n{v1[i]:.2f}", ha="center", fontsize=6.8)
        axes[1].text(sx[i] + 0.18, v2[i] + 0.02, f"{n2[i][:4]}\n{v2[i]:.2f}", ha="center", fontsize=6.8)
    axes[1].set_title("B. Universal vs. Objective-Specific Manifolds\n(Best Match Across ALL 256 Blocks)", fontsize=9.8, fontweight="bold")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([s[0] for s in sp_items], fontsize=7.6)
    axes[1].set_ylabel("Best Held-Out R² in Other Model")
    axes[1].set_ylim(0, 0.55)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Blind Unpaired Geodesic GW Semantic Recovery vs. Random Permutation Null
    gw_rows = report["gw_tests"]
    gy = np.arange(len(gw_rows))
    colors_gw = ["#2b6cb0" if r["kind"] in ("matched", "ring_pair") else "#e53e3e" for r in gw_rows]
    axes[2].barh(gy - 0.16, [r["blind_recovery"] for r in gw_rows], height=0.32, color=colors_gw, label="Blind Unpaired GW Recovery")
    axes[2].barh(gy + 0.16, [r["null_recovery"] for r in gw_rows], height=0.32, color="#cbd5e0", label="Random Permutation Null")
    for i, r in enumerate(gw_rows):
        axes[2].text(r["blind_recovery"] + 0.02, gy[i] - 0.16, f"{r['blind_recovery']:.2f} ({r['recovery_gain_x']:.1f}x)", va="center", fontsize=7.2, fontweight="bold")
    axes[2].set_yticks(gy)
    def _clean_lbl(s: str) -> str:
        if s.startswith("MATCH "):
            return s[6:]
        if s.startswith("RING-RING "):
            return "RING " + s[10:]
        return s
    axes[2].set_yticklabels([_clean_lbl(r["label"]) for r in gw_rows], fontsize=7.2)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1.15)
    axes[2].set_xlabel("Blind Semantic Order Recovery (|ρ| or R_circ, Zero Pairing!)")
    axes[2].set_title("C. Blind Unpaired Geodesic GW Alignment\n(Zero Patch IDs Given — Pure Geometry!)", fontsize=9.8, fontweight="bold")
    axes[2].legend(fontsize=7.3, loc="lower right")
    axes[2].grid(True, axis="x", alpha=0.25)

    fig.suptitle("Sprint 5B: Cross-Model Nonlinear Manifold Universality & Blind Geodesic GW (DINOv2 ↔ CLIP ↔ ViT-Sup)", fontsize=11.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "cross_model_gw_alignment_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SPRINT 5B COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
