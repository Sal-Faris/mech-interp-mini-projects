"""Cross-Model Comparison: DINOv2-base vs. CLIP ViT-B/16 Blind Geometric Atlas.

Generates:
    1. `outputs/dinov2_vs_clip_comparison.png`:
       Side-by-side periodic table & depth phase-transition charts for DINOv2
       (self-supervised vision) vs. CLIP (contrastive image-text alignment)
       on the exact same 3,000 Imagenette natural photos.
    2. `outputs/dinov2_vs_clip_gw_report.json`:
       Unpaired multi-start Gromov-Wasserstein comparison between the top
       surviving nontrivial manifolds of DINOv2 and CLIP (at matched depths),
       plus a post-hoc image-activation correlation audit checking whether
       geometrically matched blocks also respond to the same real photos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.bsf_train import GrassmannianBSF, encode_blocks
from src.geom_scanner import CLASS_COLORS, CLASS_ORDER
from src.gw_eval import compare_clouds_gw
from src.tda_filter import preprocess_cloud


def plot_dinov2_vs_clip(
    dino_data: Dict[str, Any],
    clip_data: Dict[str, Any],
    out_path: Path,
) -> None:
    """Plot side-by-side depth periodic tables and grouped phase-transition curves."""
    layers = sorted(int(k) for k in dino_data["layers"].keys() if k in clip_data["layers"])
    colors = CLASS_COLORS

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.6))

    # Panels 0 & 1: Stacked bar charts for DINOv2 and CLIP
    for ax, data, title in [
        (axes[0], dino_data, "DINOv2-base (Self-Supervised)"),
        (axes[1], clip_data, "CLIP ViT-B/16 (Image-Text)"),
    ]:
        x = np.arange(len(layers))
        bottom = np.zeros(len(layers))
        for cls in CLASS_ORDER:
            pcts = [
                100.0 * data["layers"][str(L)]["class_counts"].get(cls, 0)
                / max(data["layers"][str(L)]["n_eligible"], 1)
                for L in layers
            ]
            ax.bar(x, pcts, bottom=bottom, label=cls, color=colors[cls], width=0.55)
            bottom += np.array(pcts)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"L{L}\n(R2={data['layers'][str(L)]['bsf_metrics']['r2']:.2f})" for L in layers],
            fontsize=9.5,
        )
        ax.set_ylim(0, 102)
        ax.set_ylabel("% of Active BSF Blocks")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.25)

    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.5)

    # Panel 2: Direct head-to-head comparison of Nonlinear Manifolds, Packed Linear, & Null
    def _group_pct(data: Dict[str, Any], clist: List[str]) -> List[float]:
        return [
            100.0 * sum(data["layers"][str(L)]["class_counts"].get(c, 0) for c in clist)
            / max(data["layers"][str(L)]["n_eligible"], 1)
            for L in layers
        ]

    nonlinear_cls = [
        "Closed Ring (S1)",
        "Helix / 3D Curve",
        "Curved Arc",
        "Branching / Starburst",
        "2D Sheet / Disk",
        "Discrete Clusters",
    ]
    linear_cls = ["Linear Slider", "Packed Linear (LRH)"]
    null_cls = ["Unstructured / Null-Matched"]

    axes[2].plot(layers, _group_pct(dino_data, nonlinear_cls), "o-", lw=2.3, color="#dd6b20", label="DINOv2: Nonlinear Manifolds")
    axes[2].plot(layers, _group_pct(clip_data, nonlinear_cls), "s--", lw=2.3, color="#e53e3e", label="CLIP: Nonlinear Manifolds")
    axes[2].plot(layers, _group_pct(dino_data, linear_cls), "o-", lw=2.1, color="#805ad5", label="DINOv2: Linear + Packed LRH")
    axes[2].plot(layers, _group_pct(clip_data, linear_cls), "s--", lw=2.1, color="#319795", label="CLIP: Linear + Packed LRH")
    axes[2].plot(layers, _group_pct(dino_data, null_cls), "o:", lw=1.8, color="#718096", label="DINOv2: Unstructured Null")
    axes[2].plot(layers, _group_pct(clip_data, null_cls), "s:", lw=1.8, color="#2d3748", label="CLIP: Unstructured Null")

    axes[2].set_xticks(layers)
    axes[2].set_xlabel("Transformer Layer")
    axes[2].set_ylabel("% of Active BSF Blocks")
    axes[2].set_title("DINOv2 vs. CLIP Across Depth (N=3,000 Photos)", fontsize=11)
    axes[2].legend(fontsize=8, loc="best")
    axes[2].grid(alpha=0.3)

    fig.suptitle("Blind Natural-Image Geometric Atlas: DINOv2-base vs. CLIP ViT-B/16 (G=256)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _extract_top_block_clouds(
    model_key: str,
    layer: int,
    census_layer: Dict[str, Any],
    cache_dir: Path,
    n_images: int = 3000,
    n_groups: int = 256,
    l0: int = 6,
    epochs: int = 120,
    max_blocks: int = 6,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load top surviving nontrivial blocks' 200-pt clouds + per-image activation rates."""
    nontrivial = [
        b for b in census_layer["blocks"]
        if b["geometry_class"] in ("Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "Branching / Starburst", "2D Sheet / Disk")
    ]
    nontrivial.sort(key=lambda b: max(b["h1_z"], b["stretch_z"], abs(b["kurtosis_z"])), reverse=True)
    chosen = nontrivial[:max_blocks]
    if not chosen:
        return []

    norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n{n_images}_norm.npy"
    ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n{n_images}_g{n_groups}_b3_k{l0}_ep{epochs}.pt"

    norm_arr = np.load(norm_path)  # (N_imgs, n_sel, 768)
    n_imgs, n_sel, d_in = norm_arr.shape
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, n_groups, 3, l0).to(device)
    bsf.load_state_dict(ckpt["model"])
    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    del flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    rng = np.random.default_rng(seed + layer)
    out = []
    for b in chosen:
        g = int(b["block_id"])
        active_flat = enc["active_mask"][:, g]
        idx = np.flatnonzero(active_flat)
        raw_pts = enc["z"][idx, g]
        norms = np.linalg.norm(raw_pts, axis=1)
        tau = float(np.percentile(norms, 5.0))
        pts_norm, _ = preprocess_cloud(raw_pts[norms >= tau], n_fps=200, rng=rng)
        # Per-image firing rate vector (length 3000) for post-hoc semantic overlap audit
        img_profile = active_flat.reshape(n_imgs, n_sel).mean(axis=1).astype(np.float32)
        out.append({
            "block_id": g,
            "geometry_class": b["geometry_class"],
            "pts_norm": pts_norm,
            "img_profile": img_profile,
        })
    del enc
    return out


def run_comparison(tag: str = "v2_g256") -> None:
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    dino_json = outputs_dir / f"atlas_dinov2_{tag}" / "atlas_dinov2_census.json"
    clip_json = outputs_dir / f"atlas_clip_{tag}" / "atlas_clip_census.json"

    with open(dino_json, encoding="utf-8") as f:
        dino_data = json.load(f)
    with open(clip_json, encoding="utf-8") as f:
        clip_data = json.load(f)

    # 1. Print side-by-side periodic table
    print("\n" + "=" * 82)
    print("HEAD-TO-HEAD PERIODIC TABLE: DINOV2-BASE vs. CLIP VIT-B/16 (3,000 PHOTOS, G=256)")
    print("=" * 82)
    for L in (3, 7, 11):
        dl = dino_data["layers"][str(L)]
        cl = clip_data["layers"][str(L)]
        print(
            f"\n--- LAYER {L} | DINOv2 R^2={dl['bsf_metrics']['r2']:.3f} ({dl['n_eligible']} blks) "
            f"vs CLIP R^2={cl['bsf_metrics']['r2']:.3f} ({cl['n_eligible']} blks) ---"
        )
        print(f"  {'Geometry Class':<26} {'DINOv2':>14} {'CLIP':>14}")
        for cls in CLASS_ORDER:
            dc = dl["class_counts"].get(cls, 0)
            cc = cl["class_counts"].get(cls, 0)
            dp = 100.0 * dc / max(dl["n_eligible"], 1)
            cp = 100.0 * cc / max(cl["n_eligible"], 1)
            print(f"  {cls:<26} {dc:4d} ({dp:5.1f}%) {cc:4d} ({cp:5.1f}%)")

    chart_path = outputs_dir / "dinov2_vs_clip_comparison.png"
    plot_dinov2_vs_clip(dino_data, clip_data, chart_path)
    print(f"\nSaved side-by-side chart: {chart_path}")

    # 2. Stage-3 Unpaired GW + Post-Hoc Semantic Overlap on surviving nontrivial manifolds
    gw_report: Dict[str, Any] = {"layers": {}}
    print("\n" + "=" * 82)
    print("STAGE-3 CROSS-MODEL UNPAIRED GW + POST-HOC IMAGE-OVERLAP AUDIT")
    print("=" * 82)
    for L in (3, 7, 11):
        d_clouds = _extract_top_block_clouds("dinov2", L, dino_data["layers"][str(L)], cache_dir, max_blocks=5)
        c_clouds = _extract_top_block_clouds("clip", L, clip_data["layers"][str(L)], cache_dir, max_blocks=5)
        if not d_clouds or not c_clouds:
            continue

        pairs = []
        for dc in d_clouds:
            for cc in c_clouds:
                gw = compare_clouds_gw(dc["pts_norm"], cc["pts_norm"], n_restarts=6, knn_k=10, seed=42 + L)
                # Post-hoc Pearson correlation across the 3,000 photos (NEVER fed into GW!)
                corr = float(np.corrcoef(dc["img_profile"], cc["img_profile"])[0, 1])
                pairs.append({
                    "dinov2_block": dc["block_id"],
                    "dinov2_class": dc["geometry_class"],
                    "clip_block": cc["block_id"],
                    "clip_class": cc["geometry_class"],
                    "euc_gw_dist": round(gw["euc_gw_dist"], 5),
                    "geo_gw_dist": round(gw["geo_gw_dist"], 5),
                    "image_corr_posthoc": round(corr, 4),
                })

        pairs_by_geo = sorted(pairs, key=lambda p: p["geo_gw_dist"])
        pairs_by_corr = sorted(pairs, key=lambda p: p["image_corr_posthoc"], reverse=True)
        gw_report["layers"][str(L)] = {
            "top_5_by_unpaired_geo_gw": pairs_by_geo[:5],
            "top_5_by_posthoc_image_corr": pairs_by_corr[:5],
            "mean_geo_gw_same_class": round(
                float(np.mean([p["geo_gw_dist"] for p in pairs if p["dinov2_class"] == p["clip_class"]] or [float("nan")])), 5
            ),
            "mean_geo_gw_diff_class": round(
                float(np.mean([p["geo_gw_dist"] for p in pairs if p["dinov2_class"] != p["clip_class"]] or [float("nan")])), 5
            ),
        }
        print(f"\nLayer {L} — Closest Unpaired Cross-Model Geodesic GW Matches:")
        for p in pairs_by_geo[:3]:
            print(
                f"  DINO Blk {p['dinov2_block']:3d} [{p['dinov2_class']:<20}] <-> "
                f"CLIP Blk {p['clip_block']:3d} [{p['clip_class']:<20}] | "
                f"GeoGW={p['geo_gw_dist']:.4f} | EucGW={p['euc_gw_dist']:.4f} | "
                f"img_corr={p['image_corr_posthoc']:+.3f}"
            )
        print(f"Layer {L} — Highest Post-Hoc Shared-Concept Pairs (across 3,000 photos):")
        for p in pairs_by_corr[:3]:
            print(
                f"  DINO Blk {p['dinov2_block']:3d} [{p['dinov2_class']:<20}] <-> "
                f"CLIP Blk {p['clip_block']:3d} [{p['clip_class']:<20}] | "
                f"img_corr={p['image_corr_posthoc']:+.3f} | GeoGW={p['geo_gw_dist']:.4f}"
            )

    gw_path = outputs_dir / "dinov2_vs_clip_gw_report.json"
    with open(gw_path, "w", encoding="utf-8") as f:
        json.dump(gw_report, f, indent=2)
    print(f"\nSaved cross-model GW report: {gw_path}")


if __name__ == "__main__":
    run_comparison()
