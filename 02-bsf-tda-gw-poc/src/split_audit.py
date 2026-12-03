"""Sibling-Block Splitting & Reassembly Audit for Grassmannian BSF.

Why this exists (Beginner's Guide):
    A 3D BSF block can sometimes *split* one larger concept across 2 or 3
    overlapping subspaces (we saw 122 overlapping pairs with Omega > 0.5 at
    CLIP Layer 11, versus only 2 at DINOv2 Layer 11!).

    This audit script inspects any cached BSF layer (zero retraining needed):
        1. Computes pairwise Grassmannian subspace affinity:
               Omega_gh = ||D_g D_h^T||_F / sqrt(b)  in [0, 1]
           (1.0 = identical subspace, 0.0 = orthogonal).
        2. For high-overlap pairs (Omega_gh > threshold), compares:
               - Patch-level Jaccard overlap (do they fire on the SAME patches?)
               - Image-level correlation across all N photos (do they fire on the
                 SAME objects/scenes, even on mutually exclusive patches?)
           High Omega + Low Patch Jaccard + High Image Corr is the smoking-gun
           signature of a *shattered manifold* (mutually exclusive sibling arcs!).
        3. **Reassembly Test:** For the strongest sibling clusters, takes the union
           of their active patches, projects onto the merged 3D PCA frame inside the
           combined decoder span, and runs `scan_block_geometry` to test whether
           merging sibling blocks reassembles a hidden Closed Ring, Helix, Curved
           Arc, or 2D Sheet!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import torch

from src.bsf_train import GrassmannianBSF, encode_blocks
from src.geom_scanner import compute_subspace_affinity_matrix, scan_block_geometry


def _find_sibling_clusters(omega: np.ndarray, threshold: float = 0.55) -> List[List[int]]:
    """Find connected components of blocks with pairwise Omega_gh >= threshold."""
    n = omega.shape[0]
    visited: Set[int] = set()
    clusters: List[List[int]] = []

    for i in range(n):
        if i in visited:
            continue
        nbrs = np.flatnonzero(omega[i] >= threshold)
        # Ignore self-only nodes
        if len(nbrs) <= 1:
            continue
        comp: List[int] = []
        queue = [int(i)]
        visited.add(int(i))
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nb in np.flatnonzero(omega[cur] >= threshold):
                nb_i = int(nb)
                if nb_i not in visited:
                    visited.add(nb_i)
                    queue.append(nb_i)
        if len(comp) >= 2:
            clusters.append(sorted(comp))

    # Sort by strongest max internal affinity, then cluster size
    def _score(c: List[int]) -> float:
        sub = omega[np.ix_(c, c)]
        off = sub[~np.eye(len(c), dtype=bool)]
        return float(off.max()) if len(off) > 0 else 0.0

    clusters.sort(key=_score, reverse=True)
    return clusters


def audit_layer_splitting(
    model_key: str,
    layer: int,
    cache_dir: Path,
    census_layer: Dict[str, Any] | None = None,
    n_images: int = 3000,
    n_groups: int = 256,
    group_size: int = 3,
    l0: int = 6,
    epochs: int = 120,
    omega_thresh: float = 0.50,
    merge_thresh: float = 0.55,
    max_clusters_to_merge: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """Audit subspace overlap, sibling relationships, and merged-manifold reassembly."""
    norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n{n_images}_norm.npy"
    ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n{n_images}_g{n_groups}_b{group_size}_k{l0}_ep{epochs}.pt"

    norm_arr = np.load(norm_path)
    n_imgs, n_sel, d_in = norm_arr.shape
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, n_groups, group_size, l0).to(device)
    bsf.load_state_dict(ckpt["model"])

    decoder_np = bsf.decoder.detach().cpu().numpy()  # (G, b, d)
    omega = compute_subspace_affinity_matrix(decoder_np)
    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    active_mask = enc["active_mask"]  # (N_patches, G)
    del enc, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    block_class_map: Dict[int, str] = {}
    if census_layer is not None:
        for b in census_layer.get("blocks", []):
            block_class_map[int(b["block_id"])] = str(b["geometry_class"])

    # Collect all overlapping pairs above omega_thresh
    iu, ju = np.triu_indices(n_groups, k=1)
    pair_mask = omega[iu, ju] >= omega_thresh
    pair_is, pair_js = iu[pair_mask], ju[pair_mask]
    pair_vals = omega[pair_is, pair_js]
    order = np.argsort(pair_vals)[::-1]

    # Precompute per-image firing rates ONLY for blocks involved in overlapping pairs
    involved = sorted(set(int(x) for x in pair_is) | set(int(x) for x in pair_js))
    img_profiles: Dict[int, np.ndarray] = {}
    for g in involved:
        img_profiles[g] = active_mask[:, g].reshape(n_imgs, n_sel).mean(axis=1).astype(np.float32)

    top_pairs: List[Dict[str, Any]] = []
    for k_idx in order[:15]:
        gi, gj = int(pair_is[k_idx]), int(pair_js[k_idx])
        mi, mj = active_mask[:, gi], active_mask[:, gj]
        inter = int(np.sum(mi & mj))
        union = int(np.sum(mi | mj))
        jacc = float(inter / max(union, 1))
        pi, pj = img_profiles[gi], img_profiles[gj]
        if float(pi.std()) > 1e-8 and float(pj.std()) > 1e-8:
            img_corr = float(np.corrcoef(pi, pj)[0, 1])
        else:
            img_corr = 0.0
        top_pairs.append({
            "block_a": gi,
            "class_a": block_class_map.get(gi, "unknown"),
            "block_b": gj,
            "class_b": block_class_map.get(gj, "unknown"),
            "omega": round(float(pair_vals[k_idx]), 4),
            "patch_jaccard": round(jacc, 4),
            "image_corr": round(img_corr, 4),
            "n_active_a": int(mi.sum()),
            "n_active_b": int(mj.sum()),
        })

    # Reassembly test on top connected sibling clusters
    clusters = _find_sibling_clusters(omega, threshold=merge_thresh)
    merged_results: List[Dict[str, Any]] = []

    for c_idx, comp in enumerate(clusters[:max_clusters_to_merge]):
        # Cap giant dense clusters to the top-4 tightest members for clean 3D PCA reassembly
        if len(comp) > 4:
            sub_om = omega[np.ix_(comp, comp)]
            deg = sub_om.sum(axis=1)
            comp = [comp[int(i)] for i in np.argsort(deg)[::-1][:4]]

        union_mask = np.zeros(len(flat_acts), dtype=bool)
        for g in comp:
            union_mask |= active_mask[:, g]
        idx = np.flatnonzero(union_mask)
        if len(idx) < 250:
            continue

        # Orthonormal basis for the combined decoder span of the sibling blocks
        stacked_d = np.vstack([decoder_np[g] for g in comp])  # (k*b, d)
        _, s_d, vh_d = np.linalg.svd(stacked_d, full_matrices=False)
        keep_r = int(np.sum(s_d > 0.05 * s_d[0]))
        basis = vh_d[:keep_r]  # (r, d)

        # Project union of active patches into combined span, then take top-3 PCs
        sub_x = flat_acts[idx]
        if len(sub_x) > 12000:
            rng_sub = np.random.default_rng(seed + layer * 100 + c_idx)
            sub_x = sub_x[rng_sub.choice(len(sub_x), size=12000, replace=False)]
        proj = sub_x @ basis.T  # (N_sub, r)
        proj_c = proj - proj.mean(axis=0, keepdims=True)
        _, s_p, vh_p = np.linalg.svd(proj_c, full_matrices=False)
        var_top3 = float(np.sum(s_p[:3] ** 2) / max(float(np.sum(s_p ** 2)), 1e-12))
        merged_3d = (proj_c @ vh_p[:3].T).astype(np.float32)

        scan = scan_block_geometry(merged_3d, n_fps=200, n_null=15, seed=seed + layer * 100 + c_idx)
        member_classes = [block_class_map.get(g, "unknown") for g in comp]
        merged_results.append({
            "blocks": comp,
            "member_classes": member_classes,
            "n_union_active": int(len(idx)),
            "combined_span_rank": keep_r,
            "top3_var_explained": round(var_top3, 4),
            "merged_class": scan["geometry_class"],
            "d_ext": round(scan["d_ext"], 3),
            "geo_stretch": round(scan["geo_stretch"], 3),
            "stretch_z": round(scan["stretch_z"], 2),
            "branch_ratio": round(scan["branch_ratio"], 3),
            "h1_l1": round(scan["h1_l1"], 4),
            "h1_z": round(scan["h1_z"], 2),
            "axis_nongauss_z": round(scan["axis_nongauss_z"], 2),
        })

    del flat_acts, active_mask
    gc.collect()

    off_diag = omega[~np.eye(n_groups, dtype=bool)]
    return {
        "n_pairs_gt_thresh": int(len(pair_is)),
        "omega_threshold": omega_thresh,
        "max_omega": round(float(off_diag.max()), 4),
        "n_sibling_clusters_gt_merge_thresh": int(len(clusters)),
        "top_overlapping_pairs": top_pairs,
        "merged_cluster_reassembly": merged_results,
    }


def run_split_audit(tag: str = "v2_g256", n_images: int = 3000) -> Dict[str, Any]:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    report: Dict[str, Any] = {"tag": tag, "models": {}}
    print("\n" + "=" * 84)
    print("SIBLING-BLOCK SPLITTING & REASSEMBLY AUDIT (DINOV2 vs. CLIP)")
    print("=" * 84)

    for model_key in ("dinov2", "clip"):
        census_path = outputs_dir / f"atlas_{model_key}_{tag}" / f"atlas_{model_key}_census.json"
        census = json.load(open(census_path, encoding="utf-8")) if census_path.exists() else None
        layers = sorted(int(k) for k in census["layers"].keys()) if census else [3, 7, 11]
        report["models"][model_key] = {}

        for L in layers:
            c_layer = census["layers"][str(L)] if census else None
            res = audit_layer_splitting(
                model_key=model_key,
                layer=L,
                cache_dir=cache_dir,
                census_layer=c_layer,
                n_images=n_images,
            )
            report["models"][model_key][str(L)] = res
            print(
                f"\n[{model_key.upper()} Layer {L}] pairs(Omega>=0.50)={res['n_pairs_gt_thresh']} | "
                f"max_Omega={res['max_omega']:.3f} | clusters(>=0.55)={res['n_sibling_clusters_gt_merge_thresh']}"
            )
            for p in res["top_overlapping_pairs"][:3]:
                print(
                    f"  Pair ({p['block_a']:3d} [{p['class_a'][:14]:<14}], {p['block_b']:3d} [{p['class_b'][:14]:<14}]) | "
                    f"Omega={p['omega']:.3f} | patch_Jacc={p['patch_jaccard']:.3f} | img_corr={p['image_corr']:+.3f}"
                )
            for m in res["merged_cluster_reassembly"][:3]:
                print(
                    f"  Merged {m['blocks']} {m['member_classes']} -> {m['merged_class']} "
                    f"(var3={m['top3_var_explained']:.2f}, strZ={m['stretch_z']:.1f}, H1Z={m['h1_z']:.1f}, NGZ={m['axis_nongauss_z']:.1f})"
                )

    report["runtime_sec"] = round(time.time() - t0, 2)
    out_path = outputs_dir / "split_audit_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved split audit report ({report['runtime_sec']}s): {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit sibling-block splitting and merged-manifold reassembly.")
    parser.add_argument("--tag", type=str, default="v2_g256")
    parser.add_argument("--n-images", type=int, default=3000)
    args = parser.parse_args()
    run_split_audit(tag=args.tag, n_images=args.n_images)


if __name__ == "__main__":
    main()
