"""Fast Re-scoring of cached DINOv2 & CLIP checkpoints (9-class scanner) + Causal LRH Audit.

Why this runs in ~45 seconds instead of 18 minutes (zero BSF retraining, zero redundant Ripser):
    The cached `atlas_<model>_census.json` files ALREADY contain every block's
    null-calibrated `d_ext`, `d_int`, `geo_stretch`, `stretch_z`, `branch_ratio`,
    `h0_z`, `h1_l1`, `h1_z`, `d1_over_b1`, and `kurtosis_z`!

    This script:
    1. Computes the new null-calibrated directional non-Gaussianity metrics
       (`axis_nongauss`, `null_axis_nongauss_mean`, `axis_nongauss_z`,
       `axis_skew_frac`, `axis_aniso`) across all 256 blocks at Layers 3, 7, 11
       for both DINOv2 and CLIP (~3 seconds per layer!).
    2. Re-runs `classify_geometry(metrics)` on every block — cleanly splitting the
       old "Gaussian / Top-K Artifact" catch-all into:
           - `Packed Linear (LRH)`: 2-3 sparse/ReLU 1D linear features sharing a 3D block
           - `Unstructured / Null-Matched`: genuinely isotropic Gaussian / Top-K null clouds
    3. Updates each model's `atlas_<model>_census.json`, depth periodic table chart,
       and the head-to-head `outputs/dinov2_vs_clip_comparison.png`.
    4. Runs a **Causal Sensitivity Spot-Check** at Layer 7 -> Layer 11 comparing:
           - 6 `Packed Linear (LRH)` blocks (strongest `axis_nongauss_z`)
           - 6 `Unstructured / Null-Matched` blocks (weakest `axis_nongauss_z`)
       Measures downstream L11 shift ratio (`block_shift / equal_norm_random_shift`)
       to test whether Packed Linear blocks carry stronger causal signal than null blobs!
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from run_atlas import (
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _run_block,
    plot_depth_periodic_table,
)
from src.bsf_train import GrassmannianBSF, encode_blocks
from experiments.sweeps.compare_models import plot_dinov2_vs_clip
from src.geom_scanner import (
    CLASS_ORDER,
    classify_geometry,
    compute_axis_nongaussianity,
)
from src.natural_data import load_center_cropped_224, load_imagenette_subset
from src.tda_filter import sample_radial_shell_null


def _score_block_axis_nongauss(
    raw_points: np.ndarray,
    n_null: int = 15,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute null-calibrated directional non-Gaussianity for one block (~10 ms)."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(raw_points, axis=1)
    tau = float(np.percentile(norms, 5.0))
    real_cut = raw_points[norms >= tau]

    dens_n = min(len(real_cut), 1500)
    if len(real_cut) > dens_n:
        real_dens = real_cut[rng.choice(len(real_cut), size=dens_n, replace=False)]
    else:
        real_dens = real_cut

    axis_ng, axis_skew_frac, axis_aniso = compute_axis_nongaussianity(real_dens)
    null_ng = np.empty(n_null, dtype=np.float64)
    for trial in range(n_null):
        null_raw = sample_radial_shell_null(raw_points, n_target=dens_n, rng=rng)
        n_ng, _, _ = compute_axis_nongaussianity(null_raw)
        null_ng[trial] = n_ng

    axis_nongauss_z = float((axis_ng - null_ng.mean()) / (null_ng.std() + 0.005))
    return {
        "axis_nongauss": float(axis_ng),
        "null_axis_nongauss_mean": float(null_ng.mean()),
        "axis_nongauss_z": float(axis_nongauss_z),
        "axis_skew_frac": float(axis_skew_frac),
        "axis_aniso": float(axis_aniso),
    }


@torch.no_grad()
def run_lrh_vs_null_causal_spotcheck(
    model_key: str,
    layer: int,
    target_layer: int,
    lrh_blocks: List[Dict[str, Any]],
    null_blocks: List[Dict[str, Any]],
    model_bsf: GrassmannianBSF,
    x_slices: Dict[int, np.ndarray],
    idx_slices: Dict[int, np.ndarray],
    global_rms: float,
    image_paths: List[Path],
    patch_img_ids: np.ndarray,
    patch_pos_grid: np.ndarray,
    n_samples_per_block: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare L11 downstream causal sensitivity of Packed Linear vs Unstructured blocks."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, vit = _load_vision_model(model_key, device=device)
    enc_layers = _get_encoder_layers(vit)
    n_registers = int(getattr(vit.config, "num_register_tokens", 0) or 0)
    n_prefix = 1 + n_registers
    decoder_np = model_bsf.decoder.detach().cpu().numpy()
    rng = np.random.default_rng(seed)

    def _run_from_layer(h_in: torch.Tensor) -> torch.Tensor:
        h = h_in
        for blk in enc_layers[layer:target_layer]:
            h = _run_block(blk, h)
        return h

    h_cache: Dict[int, torch.Tensor] = {}
    ht_cache: Dict[int, torch.Tensor] = {}

    def _get_clean(img_id: int):
        if img_id not in h_cache:
            im = load_center_cropped_224(image_paths[img_id])
            pv = processor(images=im, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(vit, pv)
            for blk in enc_layers[:layer]:
                h = _run_block(blk, h)
            ht = _run_from_layer(h)
            h_cache[img_id] = h
            ht_cache[img_id] = ht
        return h_cache[img_id], ht_cache[img_id]

    def _eval_group(blocks: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
        rows = []
        for entry in blocks:
            g = int(entry["block_id"])
            ds_idx = idx_slices[g]
            x_pts = x_slices[g]
            d_g = decoder_np[g]
            u_pts = x_pts @ d_g.T
            sample_locals = rng.choice(len(ds_idx), size=min(n_samples_per_block, len(ds_idx)), replace=False)

            in_shifts, rand_shifts = [], []
            for loc_i in sample_locals:
                loc_j = int(rng.integers(0, len(ds_idx)))
                if loc_j == loc_i:
                    loc_j = (loc_i + 1) % len(ds_idx)

                du = u_pts[loc_j] - u_pts[loc_i]
                step_norm = float(np.linalg.norm(du))
                if step_norm < 1e-6:
                    continue

                dx_in = (du @ d_g) * global_rms
                rand_v = rng.normal(0.0, 1.0, size=d_g.shape[1]).astype(np.float32)
                rand_v = rand_v - (rand_v @ d_g.T) @ d_g
                rand_v = rand_v / max(float(np.linalg.norm(rand_v)), 1e-8)
                dx_rand = rand_v * float(np.linalg.norm(dx_in))

                gi = int(ds_idx[loc_i])
                img_i, pos_i = int(patch_img_ids[gi]), int(patch_pos_grid[gi])
                h_i, ht_i = _get_clean(img_i)
                tok_i = n_prefix + pos_i

                h_batch = h_i.repeat(2, 1, 1).clone()
                h_batch[0, tok_i] += torch.as_tensor(dx_in, dtype=h_batch.dtype, device=device)
                h_batch[1, tok_i] += torch.as_tensor(dx_rand, dtype=h_batch.dtype, device=device)
                ht_batch = _run_from_layer(h_batch)

                base_vec = ht_i[0, tok_i]
                in_shifts.append(float(torch.linalg.norm(ht_batch[0, tok_i] - base_vec).item()))
                rand_shifts.append(float(torch.linalg.norm(ht_batch[1, tok_i] - base_vec).item()))

            if in_shifts:
                ratio = float(np.mean(in_shifts)) / max(float(np.mean(rand_shifts)), 1e-8)
                row = {
                    "block_id": g,
                    "group": label,
                    "n_active": int(entry["n_active"]),
                    "axis_nongauss": round(float(entry["axis_nongauss"]), 4),
                    "axis_nongauss_z": round(float(entry["axis_nongauss_z"]), 2),
                    "axis_aniso": round(float(entry["axis_aniso"]), 2),
                    "shift_l11": round(float(np.mean(in_shifts)), 3),
                    "rand_shift_l11": round(float(np.mean(rand_shifts)), 3),
                    "shift_over_rand": round(ratio, 3),
                }
                rows.append(row)
                print(
                    f"    [{model_key.upper()} L{layer} {label:<12}] Blk {g:3d} | "
                    f"NG_Z={row['axis_nongauss_z']:6.1f} aniso={row['axis_aniso']:.2f} | "
                    f"L11 shift={row['shift_over_rand']:.2f}x rand (N={row['n_active']})",
                    flush=True,
                )
        return rows

    lrh_rows = _eval_group(lrh_blocks, "PackedLinear")
    null_rows = _eval_group(null_blocks, "Unstructured")

    del vit, h_cache, ht_cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "packed_linear_mean_ratio": round(float(np.mean([r["shift_over_rand"] for r in lrh_rows])) if lrh_rows else 0.0, 3),
        "unstructured_mean_ratio": round(float(np.mean([r["shift_over_rand"] for r in null_rows])) if null_rows else 0.0, 3),
        "packed_linear_blocks": lrh_rows,
        "unstructured_blocks": null_rows,
    }


def rescore_all(tag: str = "v2_g256", n_images: int = 3000, n_groups: int = 256, l0: int = 6, epochs: int = 120) -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    data_info = load_imagenette_subset(cache_dir, n_images=n_images, seed=42)
    image_paths = data_info["image_paths"]

    audit_report: Dict[str, Any] = {"models": {}}
    updated_censuses: Dict[str, Dict[str, Any]] = {}

    for model_key in ("dinov2", "clip"):
        census_path = outputs_dir / f"atlas_{model_key}_{tag}" / f"atlas_{model_key}_census.json"
        with open(census_path, encoding="utf-8") as f:
            census = json.load(f)

        print("\n" + "=" * 84, flush=True)
        print(f"FAST RE-SCORE: {model_key.upper()} ({tag}) WITH 9-CLASS SCANNER (PACKED LINEAR + NULL)", flush=True)
        print("=" * 84, flush=True)

        layers = sorted(int(k) for k in census["layers"].keys())
        layer_summaries: Dict[int, Dict[str, Any]] = {}
        model_audit: Dict[str, Any] = {"layers": {}}

        for L in layers:
            norm_path = cache_dir / f"atlas_{model_key}_l{L}_n{n_images}_norm.npy"
            stats_path = cache_dir / f"atlas_{model_key}_l{L}_n{n_images}_stats.npz"
            ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{L}_n{n_images}_g{n_groups}_b3_k{l0}_ep{epochs}.pt"

            stats = np.load(stats_path)
            sel_indices = stats["patch_indices"]
            global_rms = float(stats["global_rms"])
            n_sel = len(sel_indices)
            patch_img_ids = np.repeat(np.arange(len(image_paths), dtype=np.int32), n_sel)
            patch_pos_grid = np.tile(sel_indices, len(image_paths))

            norm_arr = np.load(norm_path)
            d_in = norm_arr.shape[-1]
            flat_acts = norm_arr.reshape(-1, d_in)
            del norm_arr

            device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            bsf = GrassmannianBSF(d_in, n_groups, 3, l0).to(device)
            bsf.load_state_dict(ckpt["model"])

            enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
            z_codes = enc["z"]
            active_mask = enc["active_mask"]

            old_layer = census["layers"][str(L)]
            updated_blocks = []
            class_counts = {c: 0 for c in CLASS_ORDER}
            active_indices_map: Dict[int, np.ndarray] = {}

            for row in old_layer["blocks"]:
                g = int(row["block_id"])
                idx = np.flatnonzero(active_mask[:, g])
                raw_pts = z_codes[idx, g, :]
                ng_stats = _score_block_axis_nongauss(raw_pts, n_null=15, seed=42 + L + g * 31)
                row.update(ng_stats)
                row["geometry_class"] = classify_geometry(row)
                class_counts[row["geometry_class"]] = class_counts.get(row["geometry_class"], 0) + 1
                updated_blocks.append(row)
                if L == 7:
                    active_indices_map[g] = idx

            del enc, z_codes, active_mask
            gc.collect()

            print(f"\n[{model_key.upper()} Layer {L}] Updated 9-Class Breakdown ({len(updated_blocks)} eligible blocks):", flush=True)
            for c in CLASS_ORDER:
                cnt = class_counts[c]
                pct = 100.0 * cnt / max(len(updated_blocks), 1)
                print(f"  - {c:<28}: {cnt:3d} ({pct:5.1f}%)", flush=True)

            # Causal spot-check at Layer 7 -> Layer 11 comparing Packed Linear vs Unstructured!
            if L == 7:
                lrh_cands = sorted(
                    [r for r in updated_blocks if r["geometry_class"] == "Packed Linear (LRH)"],
                    key=lambda r: r["axis_nongauss_z"],
                    reverse=True,
                )[:6]
                null_cands = sorted(
                    [r for r in updated_blocks if r["geometry_class"] == "Unstructured / Null-Matched"],
                    key=lambda r: r["axis_nongauss_z"],
                )[:6]

                rng_sl = np.random.default_rng(42 + L)
                x_slices: Dict[int, np.ndarray] = {}
                idx_slices: Dict[int, np.ndarray] = {}
                for r in (lrh_cands + null_cands):
                    g = int(r["block_id"])
                    idx = active_indices_map[g]
                    if len(idx) > 200:
                        idx = idx[rng_sl.choice(len(idx), size=200, replace=False)]
                    idx_slices[g] = idx
                    x_slices[g] = flat_acts[idx].copy()

                del flat_acts, active_indices_map
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                gc.collect()

                print(f"\n  [Causal Audit] {model_key.upper()} L7 -> L11: Packed Linear (LRH) vs Unstructured:", flush=True)
                causal_cmp = run_lrh_vs_null_causal_spotcheck(
                    model_key=model_key,
                    layer=7,
                    target_layer=11,
                    lrh_blocks=lrh_cands,
                    null_blocks=null_cands,
                    model_bsf=bsf,
                    x_slices=x_slices,
                    idx_slices=idx_slices,
                    global_rms=global_rms,
                    image_paths=image_paths,
                    patch_img_ids=patch_img_ids,
                    patch_pos_grid=patch_pos_grid,
                    n_samples_per_block=20,
                    seed=42 + L,
                )
                print(
                    f"  >>> {model_key.upper()} L7 Causal Mean Shift/Rand: "
                    f"Packed Linear = {causal_cmp['packed_linear_mean_ratio']:.2f}x  vs  "
                    f"Unstructured = {causal_cmp['unstructured_mean_ratio']:.2f}x <<<",
                    flush=True,
                )
                model_audit["l7_causal_lrh_vs_null"] = causal_cmp
                del x_slices, idx_slices
            else:
                del flat_acts

            del bsf
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()

            old_layer["class_counts"] = class_counts
            old_layer["blocks"] = updated_blocks
            layer_summaries[L] = old_layer
            model_audit["layers"][str(L)] = {
                "n_eligible": len(updated_blocks),
                "class_counts": class_counts,
            }

        with open(census_path, "w", encoding="utf-8") as f:
            json.dump(census, f, indent=2)
        chart_path = outputs_dir / f"atlas_{model_key}_{tag}" / f"atlas_{model_key}_depth_table.png"
        plot_depth_periodic_table(model_key, n_images, n_groups, layer_summaries, chart_path)
        updated_censuses[model_key] = census
        audit_report["models"][model_key] = model_audit

    cmp_chart = outputs_dir / "dinov2_vs_clip_comparison.png"
    plot_dinov2_vs_clip(updated_censuses["dinov2"], updated_censuses["clip"], cmp_chart)

    audit_path = outputs_dir / "packed_linear_audit.json"
    audit_report["runtime_sec"] = round(time.time() - t0, 2)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print("\n" + "=" * 84, flush=True)
    print(f"FAST RE-SCORING + PACKED LINEAR CAUSAL AUDIT COMPLETE in {audit_report['runtime_sec']}s!", flush=True)
    print(f"Saved audit JSON  : {audit_path}", flush=True)
    print(f"Updated chart     : {cmp_chart}", flush=True)
    print("=" * 84, flush=True)


if __name__ == "__main__":
    rescore_all()
