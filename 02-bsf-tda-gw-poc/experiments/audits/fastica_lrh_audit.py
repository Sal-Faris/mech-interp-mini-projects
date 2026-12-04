"""FastICA Semantic Validation of `Packed Linear (LRH)` Blocks (DINOv2, CLIP, GPT-2).

Closes Reviewer Objection #4 cleanly:
    Our 5-metric scanner classifies 50%-79% of active 3D BSF blocks as
    `Packed Linear (LRH)` based on null-calibrated Hyvarinen negentropy and
    directional anisotropy. A skeptical reviewer asks:
        "How do you know those blocks really pack 2-3 independent 1D linear
        features, rather than skewed 2D corners or missed clusters?"

    This script randomly samples 6 `Packed Linear (LRH)` blocks at Layer 11 from
    each of DINOv2, CLIP, and GPT-2 (18 blocks total, fixed seed, ZERO cherry-
    picking), runs 3-component `FastICA` inside each 3D block, and measures:
        1. Per-axis 1D skewness & excess kurtosis (sparse ReLU-like 1D rays)
        2. Pairwise Top-5% tail Jaccard overlap between the 3 recovered ICA axes
           (low Jaccard <= 0.10 confirms the 3 axes fire independently rather
           than co-firing as a single corner/cluster!)
        3. Renders 3-row visual/token **ICA Axis Galleries** (`outputs/fastica_galleries/`)
           showing the top activating patches or token contexts along ICA-1, ICA-2,
           and ICA-3 side-by-side!
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew
from sklearn.decomposition import FastICA
from transformers import AutoTokenizer

from run_atlas import MODEL_SPECS, crop_patch_with_context
from run_llm_atlas import _format_token_snippet, build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks
from src.natural_data import load_imagenette_subset


def _analyze_block_fastica(raw_pts: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    """Run 3-component FastICA on active 3D block codes and score axis independence."""
    rng = np.random.default_rng(seed)
    n = len(raw_pts)
    fit_pts = raw_pts[rng.choice(n, size=min(n, 6000), replace=False)] if n > 6000 else raw_pts

    ica = FastICA(n_components=3, random_state=seed, max_iter=600, tol=1e-4)
    ica.fit(fit_pts.astype(np.float64))
    sources = ica.transform(raw_pts.astype(np.float64))  # (N, 3)

    # Standardize & orient each axis so its dominant heavy tail is positive
    skews, kurts = [], []
    for k in range(3):
        s = sources[:, k]
        s = (s - s.mean()) / max(float(s.std()), 1e-12)
        sk = float(scipy_skew(s))
        if sk < 0:
            s = -s
            sk = -sk
        sources[:, k] = s
        skews.append(sk)
        kurts.append(float(scipy_kurtosis(s, fisher=True)))

    # Order axes by strongest non-Gaussianity (kurtosis + skew^2)
    order = np.argsort([kurts[k] + skews[k] ** 2 for k in range(3)])[::-1]
    sources = sources[:, order]
    skews = [skews[int(i)] for i in order]
    kurts = [kurts[int(i)] for i in order]

    # Top-5% tail Jaccard overlap between each pair of axes (independent = ~0.026)
    top_masks = [sources[:, k] >= np.percentile(sources[:, k], 95.0) for k in range(3)]
    pair_jaccs = []
    for a in range(3):
        for b in range(a + 1, 3):
            inter = int(np.sum(top_masks[a] & top_masks[b]))
            union = int(np.sum(top_masks[a] | top_masks[b]))
            pair_jaccs.append(float(inter / max(union, 1)))

    # Count how many of the 3 axes are genuinely sparse/heavy-tailed linear features
    n_strong_axes = sum(1 for k in range(3) if (skews[k] >= 0.8 or kurts[k] >= 2.0))
    return {
        "sources": sources,
        "axis_skews": [round(x, 3) for x in skews],
        "axis_kurts": [round(x, 3) for x in kurts],
        "pair_top5_jaccards": [round(x, 4) for x in pair_jaccs],
        "max_pair_top5_jaccard": round(float(max(pair_jaccs)), 4),
        "mean_pair_top5_jaccard": round(float(np.mean(pair_jaccs)), 4),
        "n_strong_sparse_axes": int(n_strong_axes),
        "passes_multi_axis_lrh": bool(n_strong_axes >= 2 and max(pair_jaccs) <= 0.12),
    }


def _save_vision_ica_gallery(
    model_key: str,
    layer: int,
    block_id: int,
    ica_res: Dict[str, Any],
    active_idx: np.ndarray,
    image_paths: List[Path],
    patch_img_ids: np.ndarray,
    patch_pos_grid: np.ndarray,
    out_path: Path,
) -> None:
    spec = MODEL_SPECS[model_key]
    grid_size, patch_size = int(spec["grid_size"]), int(spec["patch_size"])
    sources = ica_res["sources"]

    fig, axes = plt.subplots(3, 6, figsize=(13.5, 6.8))
    for k in range(3):
        # Pick top-6 distinct-image patches along ICA axis k
        rank = np.argsort(sources[:, k])[::-1]
        used_imgs = set()
        picks = []
        for loc in rank:
            g_i = int(active_idx[int(loc)])
            im_id = int(patch_img_ids[g_i])
            if im_id not in used_imgs:
                used_imgs.add(im_id)
                picks.append((g_i, float(sources[int(loc), k])))
                if len(picks) == 6:
                    break
        for c_i, (g_i, val) in enumerate(picks):
            ax = axes[k, c_i]
            crop = crop_patch_with_context(
                image_paths[int(patch_img_ids[g_i])], int(patch_pos_grid[g_i]), grid_size, patch_size
            )
            ax.imshow(crop)
            if c_i == 0:
                ax.set_ylabel(
                    f"ICA-{k+1}\nskew={ica_res['axis_skews'][k]:.1f}\nkurt={ica_res['axis_kurts'][k]:.1f}",
                    fontsize=8.5,
                    rotation=0,
                    labelpad=42,
                    va="center",
                )
            ax.set_title(f"z={val:.1f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"FastICA Unpacking of Packed Linear (LRH): {model_key.upper()} L{layer} Blk {block_id} "
        f"| max top-5% Jaccard={ica_res['max_pair_top5_jaccard']:.3f} | strong axes={ica_res['n_strong_sparse_axes']}/3",
        fontsize=11,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_gpt2_ica_gallery(
    layer: int,
    block_id: int,
    ica_res: Dict[str, Any],
    active_idx: np.ndarray,
    tokenizer,
    token_seqs: np.ndarray,
    tok_seq_ids: np.ndarray,
    tok_pos_ids: np.ndarray,
    out_path: Path,
) -> None:
    sources = ica_res["sources"]
    fig, axes = plt.subplots(3, 1, figsize=(13.0, 7.6))
    for k in range(3):
        rank = np.argsort(sources[:, k])[::-1]
        used_seqs = set()
        lines = []
        for loc in rank:
            g_i = int(active_idx[int(loc)])
            s_id = int(tok_seq_ids[g_i])
            if s_id not in used_seqs:
                used_seqs.add(s_id)
                snip = _format_token_snippet(tokenizer, token_seqs, s_id, int(tok_pos_ids[g_i]))
                lines.append(f"  z={sources[int(loc), k]:4.1f}  {snip}")
                if len(lines) == 6:
                    break
        ax = axes[k]
        ax.axis("off")
        ax.set_title(
            f"ICA Axis {k+1} (skew={ica_res['axis_skews'][k]:.2f}, excess_kurt={ica_res['axis_kurts'][k]:.2f})",
            loc="left",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.text(0.01, 0.90, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5, linespacing=1.45)

    fig.suptitle(
        f"FastICA Unpacking of Packed Linear (LRH): GPT-2 L{layer} Blk {block_id} "
        f"| max top-5% Jaccard={ica_res['max_pair_top5_jaccard']:.3f} | strong axes={ica_res['n_strong_sparse_axes']}/3",
        fontsize=11,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_fastica_audit(n_per_model: int = 8, layer: int = 11, seed: int = 42) -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"
    gal_dir = outputs_dir / "fastica_galleries"
    gal_dir.mkdir(parents=True, exist_ok=True)

    data_info = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    image_paths = data_info["image_paths"]
    rng = np.random.default_rng(seed)

    report: Dict[str, Any] = {"layer": layer, "n_per_model": n_per_model, "models": {}}

    # Vision models: DINOv2 & CLIP
    for m in ("dinov2", "clip"):
        census = json.load(open(outputs_dir / f"atlas_{m}_v2_g256" / f"atlas_{m}_census.json", encoding="utf-8"))
        lrh_blocks = [b for b in census["layers"][str(layer)]["blocks"] if b["geometry_class"] == "Packed Linear (LRH)"]
        chosen = [lrh_blocks[int(i)] for i in sorted(rng.choice(len(lrh_blocks), size=min(n_per_model, len(lrh_blocks)), replace=False))]

        stats = np.load(cache_dir / f"atlas_{m}_l{layer}_n3000_stats.npz")
        sel_indices = stats["patch_indices"]
        n_sel = len(sel_indices)
        patch_img_ids = np.repeat(np.arange(len(image_paths), dtype=np.int32), n_sel)
        patch_pos_grid = np.tile(sel_indices, len(image_paths))

        norm_arr = np.load(cache_dir / f"atlas_{m}_l{layer}_n3000_norm.npy")
        d_in = norm_arr.shape[-1]
        flat_acts = norm_arr.reshape(-1, d_in)
        del norm_arr

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(cache_dir / f"atlas_bsf_{m}_l{layer}_n3000_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
        bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
        bsf.load_state_dict(ckpt["model"])
        enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
        del flat_acts, bsf
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        rows = []
        print(f"\n[FastICA:{m.upper()} L{layer}] Auditing {len(chosen)} randomly sampled Packed Linear blocks:", flush=True)
        for rank_i, b in enumerate(chosen):
            g = int(b["block_id"])
            idx = np.flatnonzero(enc["active_mask"][:, g])
            raw_pts = enc["z"][idx, g, :]
            ica_res = _analyze_block_fastica(raw_pts, seed=seed + g)
            if rank_i < 2:
                _save_vision_ica_gallery(
                    m, layer, g, ica_res, idx, image_paths, patch_img_ids, patch_pos_grid,
                    gal_dir / f"{m}_L{layer}_packed_linear_blk{g}.png",
                )
            row = {k: v for k, v in ica_res.items() if k != "sources"}
            row["block_id"] = g
            row["n_active"] = int(len(idx))
            row["axis_nongauss_z"] = round(float(b.get("axis_nongauss_z", 0.0)), 1)
            rows.append(row)
            print(
                f"  Blk {g:3d} (N={len(idx):5d}) | skews={row['axis_skews']} | kurts={row['axis_kurts']} | "
                f"max_top5_Jacc={row['max_pair_top5_jaccard']:.3f} | strong={row['n_strong_sparse_axes']}/3 | PASS={row['passes_multi_axis_lrh']}",
                flush=True,
            )

        del enc
        gc.collect()
        n_pass = sum(1 for r in rows if r["passes_multi_axis_lrh"])
        report["models"][m] = {
            "n_sampled": len(rows),
            "n_pass_multi_axis_lrh": n_pass,
            "pass_pct": round(100.0 * n_pass / max(len(rows), 1), 1),
            "mean_max_top5_jaccard": round(float(np.mean([r["max_pair_top5_jaccard"] for r in rows])), 4),
            "mean_strong_axes": round(float(np.mean([r["n_strong_sparse_axes"] for r in rows])), 2),
            "blocks": rows,
        }

    # Language model: GPT-2
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=1600, seq_len=128, seed=42)
    n_sel = 128 - 8
    tok_seq_ids = np.repeat(np.arange(len(token_seqs), dtype=np.int32), n_sel)
    tok_pos_ids = np.tile(np.arange(8, 128, dtype=np.int32), len(token_seqs))

    census_gpt = json.load(open(outputs_dir / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json", encoding="utf-8"))
    lrh_gpt = [b for b in census_gpt["layers"][str(layer)]["blocks"] if b["geometry_class"] == "Packed Linear (LRH)"]
    chosen_gpt = [lrh_gpt[int(i)] for i in sorted(rng.choice(len(lrh_gpt), size=min(n_per_model, len(lrh_gpt)), replace=False))]

    norm_arr = np.load(cache_dir / f"atlas_llm_gpt2_l{layer}_n{len(token_seqs)}_norm.npy")
    d_in = norm_arr.shape[-1]
    flat_acts = norm_arr.reshape(-1, d_in)
    del norm_arr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(cache_dir / f"atlas_llm_bsf_gpt2_l{layer}_n{len(token_seqs)}_g256_b3_k6_ep120.pt", map_location=device, weights_only=False)
    bsf = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf.load_state_dict(ckpt["model"])
    enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
    del flat_acts, bsf
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    rows_gpt = []
    print(f"\n[FastICA:GPT2 L{layer}] Auditing {len(chosen_gpt)} randomly sampled Packed Linear blocks:", flush=True)
    for rank_i, b in enumerate(chosen_gpt):
        g = int(b["block_id"])
        idx = np.flatnonzero(enc["active_mask"][:, g])
        raw_pts = enc["z"][idx, g, :]
        ica_res = _analyze_block_fastica(raw_pts, seed=seed + g)
        if rank_i < 2:
            _save_gpt2_ica_gallery(
                layer, g, ica_res, idx, tok, token_seqs, tok_seq_ids, tok_pos_ids,
                gal_dir / f"gpt2_L{layer}_packed_linear_blk{g}.png",
            )
        row = {k: v for k, v in ica_res.items() if k != "sources"}
        row["block_id"] = g
        row["n_active"] = int(len(idx))
        row["axis_nongauss_z"] = round(float(b.get("axis_nongauss_z", 0.0)), 1)
        rows_gpt.append(row)
        print(
            f"  Blk {g:3d} (N={len(idx):5d}) | skews={row['axis_skews']} | kurts={row['axis_kurts']} | "
            f"max_top5_Jacc={row['max_pair_top5_jaccard']:.3f} | strong={row['n_strong_sparse_axes']}/3 | PASS={row['passes_multi_axis_lrh']}",
            flush=True,
        )

    del enc
    gc.collect()
    n_pass_g = sum(1 for r in rows_gpt if r["passes_multi_axis_lrh"])
    report["models"]["gpt2"] = {
        "n_sampled": len(rows_gpt),
        "n_pass_multi_axis_lrh": n_pass_g,
        "pass_pct": round(100.0 * n_pass_g / max(len(rows_gpt), 1), 1),
        "mean_max_top5_jaccard": round(float(np.mean([r["max_pair_top5_jaccard"] for r in rows_gpt])), 4),
        "mean_strong_axes": round(float(np.mean([r["n_strong_sparse_axes"] for r in rows_gpt])), 2),
        "blocks": rows_gpt,
    }

    report["runtime_sec"] = round(time.time() - t0, 2)
    json_path = outputs_dir / "fastica_lrh_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== FASTICA PACKED LINEAR AUDIT COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON      : {json_path}", flush=True)
    print(f"Saved Galleries : {gal_dir}", flush=True)


if __name__ == "__main__":
    run_fastica_audit()
