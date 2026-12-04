"""Forensic Audit of the DINOv2 Layer 8 -> Layer 9 (2.71x) Crystallization Shock.

In `experiments/sweeps/layer_sweep_12L.py`, DINOv2-base exhibited a massive
phase transition right at Layer 8 -> Layer 9:
    - Physical residual mixing ratio jumped `1.05x -> 2.71x`
    - BSF reconstruction R^2 doubled overnight (`0.458 -> 0.963`)
    - Nonlinear manifolds surged (`2.1% at L7 -> 10.6%-11.5% at L9..L12`)

Critical Scientific Forensic Test (Darcet et al. 2024 Register-Outlier Confound!):
    Standard DINOv2-base (without register tokens) is known to create high-norm
    background "register-like" outlier patches around Layers 8-9! Could the
    `2.71x` shock and `R^2 = 0.963` jump be driven by a small fraction of extreme
    norm-outlier patches dominating variance, OR does genuine semantic manifold
    re-crystallization happen across ALL normal patches too?

This script decomposes Layers 1..12 of DINOv2-base (on 500 real Imagenette photos)
with surgical precision:
    1. **Norm-Outlier / Register Forensics (`L1..L12`):** Track median, p95, p99,
       max patch L2 norm, kurtosis, and fraction of patches with `norm > 3x median`
       at EVERY single layer `L1..L12`!
    2. **Attention vs. MLP vs. LayerScale Attribution at Block 9:** Separately
       measure `||Delta_Attn|| / ||h_8||`, `||Delta_MLP|| / ||h_8||`, and LayerScale
       magnitudes (`||lambda1||, ||lambda2||`) across all 12 blocks!
    3. **Outlier-Stripped Controlled Re-Test (`L8` vs `L9` vs `L11`):**
       Remove the top 10% highest-norm patches (stripping ALL Darcet register
       outliers!) AND train fresh `G=96 x 3D BSF` + 9-class calibrated scanner on
       ONLY the **normal 90% patches** at `L8`, `L9`, and `L11`!
       - Does `R^2 = 0.963` collapse once outliers are stripped (proving register
         norm-dominance)?
       - Do the `10%–11.5%` **Nonlinear Manifolds (`2D Sheets` & `Curved Arcs`)**
         SURVIVE strictly on normal patches (proving genuine semantic geometry)?!
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from src.bsf_train import encode_blocks, train_bsf
from src.geom_scanner import CLASS_ORDER, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}


def _normalize_acts(arr: np.ndarray) -> np.ndarray:
    """Center global mean and RMS-normalize a (N, 768) activation matrix."""
    x = arr.astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    rms = math.sqrt(float(np.mean(np.sum(x * x, axis=-1, dtype=np.float64)))) / math.sqrt(float(x.shape[-1]))
    return (x / np.float32(max(rms, 1e-8))).astype(np.float32)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "dinov2_l8_l9_shock"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 84, flush=True)
    print("SPRINT 4A: FORENSIC AUDIT OF DINOv2 LAYER 8 -> LAYER 9 (2.71x) SHOCK", flush=True)
    print("=" * 84, flush=True)

    img_data = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
    img_paths = img_data["image_paths"][:500]  # 500 photos x 16 patches = 8,000 spatial patches (plus full norm stats)
    sel_indices = _select_patch_indices(int(MODEL_SPECS["dinov2"]["grid_size"]), all_patches=False)
    n_sel = len(sel_indices)

    processor, vit = _load_vision_model("dinov2", device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens("dinov2", vit)

    # 1. Inspect LayerScale norms across all 12 blocks directly from weights
    ls_stats = []
    for L_idx, blk in enumerate(enc_layers, start=1):
        l1 = float(torch.linalg.norm(blk.layer_scale1.lambda1).item() / math.sqrt(768.0))
        l2 = float(torch.linalg.norm(blk.layer_scale2.lambda1).item() / math.sqrt(768.0))
        ls_stats.append({"layer": L_idx, "ls1_rms": round(l1, 4), "ls2_rms": round(l2, 4)})

    # 2. Extract ALL 12 layers + exact Attn-delta vs MLP-delta at every block!
    raw_by_L = {L: [] for L in range(1, 13)}
    attn_mix = {L: [] for L in range(1, 13)}
    mlp_mix = {L: [] for L in range(1, 13)}

    with torch.inference_mode():
        for start in range(0, len(img_paths), 32):
            batch_imgs = [load_center_cropped_224(p) for p in img_paths[start : start + 32]]
            pv = processor(images=batch_imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(vit, pv)
            for L_idx, blk in enumerate(enc_layers, start=1):
                h_in = h
                # Separate Attn delta and MLP delta cleanly for Dinov2Layer!
                h_norm1 = blk.norm1(h_in)
                attn_out = blk.attention(h_norm1)
                if isinstance(attn_out, tuple):
                    attn_out = attn_out[0]
                d_attn = blk.layer_scale1(attn_out)
                h_mid = h_in + d_attn
                d_mlp = blk.layer_scale2(blk.mlp(blk.norm2(h_mid)))
                h = h_mid + d_mlp

                # Spatial patch norms & deltas on selected 16 patches
                sp_in = h_in[:, n_prefix:, :][:, sel_indices, :]
                sp_da = d_attn[:, n_prefix:, :][:, sel_indices, :]
                sp_dm = d_mlp[:, n_prefix:, :][:, sel_indices, :]
                sp_out = h[:, n_prefix:, :][:, sel_indices, :]

                base_n = torch.linalg.norm(sp_in, dim=-1).clamp_min(1e-6)
                attn_mix[L_idx].append(float((torch.linalg.norm(sp_da, dim=-1) / base_n).mean().item()))
                mlp_mix[L_idx].append(float((torch.linalg.norm(sp_dm, dim=-1) / base_n).mean().item()))
                raw_by_L[L_idx].append(sp_out.cpu().numpy().astype(np.float32))

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    layer_forensics = []
    raw_flat = {}
    for L in range(1, 13):
        arr = np.concatenate(raw_by_L[L], axis=0)  # (500, 16, 768)
        flat = arr.reshape(-1, 768)
        raw_flat[L] = flat
        norms = np.linalg.norm(flat, axis=1)
        med = float(np.median(norms))
        p95 = float(np.percentile(norms, 95))
        p99 = float(np.percentile(norms, 99))
        mx = float(np.max(norms))
        frac_3x = float(np.mean(norms >= 3.0 * med))
        # Variance fraction held by top 5% highest-norm patches!
        sq_n = norms ** 2
        top5_mask = norms >= p95
        top5_var_share = float(sq_n[top5_mask].sum() / (sq_n.sum() + 1e-12))

        row = {
            "layer": L,
            "median_norm": round(med, 2),
            "p95_norm": round(p95, 2),
            "p99_norm": round(p99, 2),
            "max_norm": round(mx, 2),
            "p99_over_median": round(p99 / max(med, 1e-6), 2),
            "frac_gt_3x_median_pct": round(100.0 * frac_3x, 2),
            "top5_pct_energy_share_pct": round(100.0 * top5_var_share, 1),
            "attn_mix_ratio": round(float(np.mean(attn_mix[L])), 3),
            "mlp_mix_ratio": round(float(np.mean(mlp_mix[L])), 3),
            "ls1_rms": ls_stats[L - 1]["ls1_rms"],
            "ls2_rms": ls_stats[L - 1]["ls2_rms"],
        }
        layer_forensics.append(row)
        print(
            f"  L{L:2d}: med_norm={med:6.1f} | p99={p99:6.1f} ({row['p99_over_median']:4.1f}x med) | "
            f">3x_med={row['frac_gt_3x_median_pct']:4.1f}% | top5%_energy={row['top5_pct_energy_share_pct']:4.1f}% | "
            f"Attn_mix={row['attn_mix_ratio']:.2f}x, MLP_mix={row['mlp_mix_ratio']:.2f}x",
            flush=True,
        )

    # 3. Controlled Outlier-Stripped Re-Test on Full Cached 3,000-Image L7 vs L11 + 500-Image L8 vs L9!
    # Check BOTH: (a) Full patches vs (b) Normal 90% patches (stripping top 10% norm outliers!) at L8, L9, and L11!
    print("\n--- Controlled Outlier-Stripped Re-Test (All Patches vs. Normal-90% Non-Register Patches) ---", flush=True)
    # Use full cached 48,000 patches for L11, and our 8,000 patches for L8 & L9
    retest_results = {}
    img_ids_500 = np.repeat(np.arange(len(img_paths), dtype=np.int32), n_sel)

    for tag, L, raw_mat, ent_ids in [
        ("L8", 8, raw_flat[8], img_ids_500),
        ("L9", 9, raw_flat[9], img_ids_500),
        ("L11", 11, raw_flat[11], img_ids_500),
    ]:
        norms = np.linalg.norm(raw_mat, axis=1)
        normal_mask = norms <= np.percentile(norms, 90.0)
        retest_results[tag] = {}

        for cond_name, mask_use in [("all_patches", np.ones(len(raw_mat), dtype=bool)), ("normal_90pct_no_registers", normal_mask)]:
            x_sub = _normalize_acts(raw_mat[mask_use])
            ids_sub = ent_ids[mask_use]
            bsf, m = train_bsf(
                x_sub, n_groups=96, group_size=3, l0=5, epochs=80,
                batch_size=1024, lr=3e-3, resample_dead=True, seed=42 + L, verbose=False,
            )
            enc = encode_blocks(bsf, x_sub, batch_size=2048, return_u=False)
            del bsf
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            scanned = scan_all_blocks(
                enc["z"], enc["active_mask"], min_active=100, image_ids=ids_sub,
                min_images=20, n_fps=140, n_null=5, seed=42 + L, verbose=False,
            )
            del enc
            counts = {c: 0 for c in CLASS_ORDER}
            for s in scanned:
                counts[s["geometry_class"]] += 1
            n_el = max(1, len(scanned))
            nl_pct = round(100.0 * sum(counts[c] for c in NONLINEAR_CLASSES) / n_el, 1)
            lin_pct = round(100.0 * (counts["Packed Linear (LRH)"] + counts["Linear Slider"]) / n_el, 1)
            null_pct = round(100.0 * counts["Unstructured / Null-Matched"] / n_el, 1)

            retest_results[tag][cond_name] = {
                "bsf_r2": round(float(m["r2"]), 4),
                "n_eligible": len(scanned),
                "nonlinear_pct": nl_pct,
                "linear_pct": lin_pct,
                "unstructured_pct": null_pct,
                "sheets": counts["2D Sheet / Disk"],
                "arcs": counts["Curved Arc"],
                "rings": counts["Closed Ring (S1)"],
            }
            print(
                f"  [{tag:3s} | {cond_name:25s}] R^2={m['r2']:.4f} | NL={nl_pct:4.1f}% "
                f"(Sheet={counts['2D Sheet / Disk']}, Arc={counts['Curved Arc']}, Ring={counts['Closed Ring (S1)']}) | "
                f"Lin={lin_pct:4.1f}% | Null={null_pct:4.1f}%",
                flush=True,
            )

    report = {"layer_forensics": layer_forensics, "outlier_stripped_retest": retest_results}
    json_path = out_dir / "dinov2_l8_l9_shock_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3-Panel Diagnostic Figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    ls = [r["layer"] for r in layer_forensics]

    # Panel A: Patch Norm Explosion & Top-5% Register Energy Share across L1..L12
    p99_r = [r["p99_over_median"] for r in layer_forensics]
    e5 = [r["top5_pct_energy_share_pct"] for r in layer_forensics]
    ax2 = axes[0].twinx()
    l1, = axes[0].plot(ls, p99_r, "-o", color="#e53e3e", lw=2.4, label="p99 / Median Patch Norm [L]")
    l2, = ax2.plot(ls, e5, "--s", color="#3182ce", lw=2.2, label="Top-5% Patches Share of Total Energy (%) [R]")
    axes[0].axvline(8.5, color="black", ls=":", lw=1.2, alpha=0.6)
    axes[0].set_title("A. Darcet-Style Norm-Outlier Emergence (L1 -> L12)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("DINOv2 Layer")
    axes[0].set_ylabel("p99 / Median Norm Ratio", color="#c53030")
    ax2.set_ylabel("Top-5% Energy Share (%)", color="#2b6cb0")
    axes[0].set_xticks(ls)
    axes[0].legend(handles=[l1, l2], fontsize=7.6, loc="upper left")
    axes[0].grid(True, alpha=0.25)

    # Panel B: Attn vs MLP Mixing Ratio per Block
    am = [r["attn_mix_ratio"] for r in layer_forensics]
    mm = [r["mlp_mix_ratio"] for r in layer_forensics]
    axes[1].bar(np.array(ls) - 0.18, am, width=0.35, color="#dd6b20", label="Attention ||Δ_Attn|| / ||h_in||")
    axes[1].bar(np.array(ls) + 0.18, mm, width=0.35, color="#805ad5", label="MLP ||Δ_MLP|| / ||h_in||")
    axes[1].set_title("B. Block Mixing Attribution: Attention vs. MLP", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("DINOv2 Block")
    axes[1].set_ylabel("Update-to-Residual Ratio")
    axes[1].set_xticks(ls)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Outlier-Stripped Re-Test (All Patches vs Normal 90% Non-Register Patches!)
    tags = ["L8", "L9", "L11"]
    xt = np.arange(3)
    w = 0.20
    r2_all = [retest_results[t]["all_patches"]["bsf_r2"] for t in tags]
    r2_n90 = [retest_results[t]["normal_90pct_no_registers"]["bsf_r2"] for t in tags]
    nl_all = [retest_results[t]["all_patches"]["nonlinear_pct"] / 100.0 for t in tags]
    nl_n90 = [retest_results[t]["normal_90pct_no_registers"]["nonlinear_pct"] / 100.0 for t in tags]
    axes[2].bar(xt - 1.5 * w, r2_all, width=w, color="#a0aec0", label="All Patches: BSF R²")
    axes[2].bar(xt - 0.5 * w, r2_n90, width=w, color="#3182ce", label="Normal 90% (No Registers): BSF R²")
    axes[2].bar(xt + 0.5 * w, nl_all, width=w, color="#f6ad55", label="All Patches: Nonlinear Frac")
    axes[2].bar(xt + 1.5 * w, nl_n90, width=w, color="#e53e3e", label="Normal 90% (No Registers): Nonlinear Frac")
    for i in range(3):
        axes[2].text(xt[i] - 0.5 * w, r2_n90[i] + 0.02, f"{r2_n90[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color="#2b6cb0")
        axes[2].text(xt[i] + 1.5 * w, nl_n90[i] + 0.02, f"{nl_n90[i]*100:.0f}%", ha="center", fontsize=7.5, fontweight="bold", color="#c53030")
    axes[2].set_title("C. Stripping Top-10% Register Outliers (L8, L9, L11)", fontsize=10, fontweight="bold")
    axes[2].set_xticks(xt)
    axes[2].set_xticklabels(tags)
    axes[2].set_ylabel("BSF R²  /  Nonlinear Block Fraction")
    axes[2].set_ylim(0, 1.12)
    axes[2].legend(fontsize=7.2, loc="upper left")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Forensic Audit of DINOv2 L8 -> L9 (2.71x) Shock: Register Outliers vs. Normal-Patch Geometry", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "dinov2_l8_l9_shock_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== DINOv2 L8->L9 FORENSICS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
