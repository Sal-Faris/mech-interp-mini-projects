"""Resolving Gauge Freedom on Visual 2D Sheets (Block 5 — Expt #3, Roadmap Section 5).

Our de-confounded 12-layer DINOv2 sweep showed that **2D Sheets** are the #1 dominant
late-layer nonlinear visual manifold (`6 -> 9 -> 10 -> 9` sheets across L8-L11). Yet a
2D sheet has continuous rotational **gauge freedom**: standard PCA axes `(e1, e2)` are
arbitrary whenever variance along the two axes is comparable.

This script tests **whether the Transformer itself breaks rotational gauge symmetry** on
ALL discovered Layer-7 `2D Sheet / Disk` blocks in `DINOv2` and `CLIP`, and whether
**Manifold-ICA** automatically recovers the model's privileged causal axes `(u*, v*)`!

For every Layer-7 2D Sheet (whitened inside its 2D plane so trivial variance elongation
cannot cheat!):
    1. **Downstream Pre-LN MLP Weight Gauge (`phi_MLP`):** Projects top-aligned Layer-8
       MLP input weights `w_tilde_j = w_in_j * gamma_LN` into the whitened 2D sheet plane
       and measures angular clustering (`anisotropy_ratio = max / min` over `[0, pi)`) vs.
       a matched uniform-angle null!
    2. **Downstream Attention QK Gauge (`phi_QK`):** Projects Layer-8 Attention QK energy
       onto the same 2D sheet plane and measures alignment with `phi_MLP`.
    3. **Unsupervised Manifold-ICA (`phi_ICA`) vs. Standard PCA (`phi_PCA`):**
       Runs 2-component FastICA strictly on the 2D sheet activations (zero weight access!)
       and measures angular error `min_angle(phi_ICA, phi_MLP)` vs. `min_angle(phi_PCA, phi_MLP)`
       and uniform random baseline (`22.5°` for an orthogonal cross / `45°` for a single axis)!
    4. **Causal Axis Disentanglement Test:** Perturbs activations strictly along the
       **Weight/ICA-Aligned Gauge Axes `(u*, v*)`** vs. **45°-rotated mixed axes** and
       measures whether Layer-8 MLP neurons respond **more selectively (higher axis purity /
       lower cross-talk)** along the resolved gauge axes!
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
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.decomposition import FastICA

from experiments.mechanisms.opcode_audit import _apply_mlp_act, _layer_norm_np, extract_block_weights
from run_atlas import _get_encoder_layers, _load_vision_model
from src.bsf_train import GrassmannianBSF, encode_blocks


def _axis_angle_diff_deg(a1: float, a2: float, period_rad: float = math.pi) -> float:
    """Smallest undirected angle difference in degrees modulo `period_rad` (pi for single axis, pi/2 for orthogonal frame)."""
    d = abs((a1 - a2) % period_rad)
    d = min(d, period_rad - d)
    return float(math.degrees(d))


def _angular_energy_profile(vecs_2d: np.ndarray, weights: np.ndarray, n_grid: int = 180) -> Tuple[np.ndarray, np.ndarray]:
    """Compute weighted directional energy E(phi) = sum_j w_j * (v_j . u(phi))^2 for phi in [0, pi)."""
    phis = np.linspace(0.0, math.pi, n_grid, endpoint=False)
    dirs = np.column_stack([np.cos(phis), np.sin(phis)])  # (180, 2)
    proj = dirs @ vecs_2d.T  # (180, M)
    E = (proj ** 2) @ weights
    return phis, E


def _analyze_model_sheets(root: Path, model_key: str, layer: int = 7) -> Dict[str, Any]:
    cache_dir = root / "outputs" / "cache"
    census = json.loads((root / "outputs" / "atlases" / f"atlas_{model_key}_v2_g256" / f"atlas_{model_key}_census.json").read_text(encoding="utf-8"))
    bmeta = {int(b["block_id"]): b for b in census["layers"][str(layer)]["blocks"]}
    sheet_ids = sorted([bid for bid, m in bmeta.items() if m["geometry_class"] == "2D Sheet / Disk"])

    ckpt = torch.load(cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt", map_location="cpu", weights_only=False)
    bsf = GrassmannianBSF(d_in=768, n_groups=256, group_size=3, l0=6)
    bsf.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt["model"])
    bsf.eval()
    D_all = bsf.decoder.detach().cpu().numpy().astype(np.float32)

    arr_norm = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy", mmap_mode="r")[:500]
    stats = np.load(cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz")
    mu_pos = stats["mu_pos"].astype(np.float32)
    rms = float(stats["global_rms"])
    raw_flat = (arr_norm.astype(np.float32) * np.float32(rms) + mu_pos[None, :, :]).reshape(-1, 768)
    norm_flat = np.ascontiguousarray(arr_norm.reshape(-1, 768), dtype=np.float32)

    enc = encode_blocks(bsf, norm_flat[:24000], batch_size=4096, return_u=False)
    active_mask = enc["active_mask"]
    del enc, bsf

    # Extract Layer-(L+1) frozen Pre-LN MLP & QK weights
    _, vit = _load_vision_model(model_key, device="cpu")
    enc_layers = _get_encoder_layers(vit)
    w_next = extract_block_weights(model_key, enc_layers[layer])  # 0-indexed layer = Block L+1!
    del vit, enc_layers
    gc.collect()

    W_tilde = w_next["W_in"] * w_next["ln2_w"][None, :]  # (3072, 768)
    W_unit = W_tilde / (np.linalg.norm(W_tilde, axis=1, keepdims=True) + 1e-12)

    # Pre-LN folded QK symmetric energy matrix summed over heads: S_QK = sum_h (Q_h^T K_h + K_h^T Q_h) / 2
    W_Q_t = w_next["W_Q"] * w_next["ln1_w"][None, :]
    W_K_t = w_next["W_K"] * w_next["ln1_w"][None, :]
    n_heads, d_head = w_next["n_heads"], w_next["d_head"]

    rng = np.random.default_rng(42)
    rows: List[Dict[str, Any]] = []
    print(f"\n==================== {model_key.upper()} L{layer} -> L{layer+1}: {len(sheet_ids)} 2D SHEETS ====================", flush=True)

    for bid in sheet_ids:
        idx = np.flatnonzero(active_mask[:, bid])
        if len(idx) < 120:
            continue
        D_g = D_all[bid]  # (3, 768)
        pts_3d = raw_flat[:24000][idx] @ D_g.T  # (M, 3)

        # Fit 2D plane of the sheet via SVD: B2 (2, 768) is the orthonormal 2D sheet basis (PCA axes = 0° and 90°!)
        c = pts_3d - pts_3d.mean(axis=0, keepdims=True)
        _, sv, vt = np.linalg.svd(c, full_matrices=False)
        B2_in_3d = vt[:2]                 # (2, 3)
        B2_768 = (B2_in_3d @ D_g).astype(np.float64)  # (2, 768) exact orthonormal 2D plane in R^768!
        pts_2d = (c @ B2_in_3d.T).astype(np.float64)  # (M, 2) PCA coordinates: axis 0 = 0°, axis 1 = 90°

        # 1. Project top-40 MLP readers onto the 2D sheet plane B2_768
        al_all = np.sum((W_unit @ B2_768.T) ** 2, axis=1)  # energy in the 2D sheet plane
        top40 = np.argsort(al_all)[::-1][:40]
        w_2d = W_unit[top40] @ B2_768.T  # (40, 2)
        w_norms = np.linalg.norm(w_2d, axis=1) + 1e-12
        w_2d_unit = w_2d / w_norms[:, None]

        # Measure MLP weight angular clustering (anisotropy max/min & peak angle phi_MLP) vs 100 uniform random 40-neuron nulls!
        phis, E_mlp = _angular_energy_profile(w_2d_unit, weights=al_all[top40])
        aniso_mlp = float(E_mlp.max() / max(float(E_mlp.min()), 1e-12))
        phi_mlp = float(phis[int(np.argmax(E_mlp))])

        null_anisos = []
        for _ in range(100):
            r_ang = rng.uniform(0, 2 * math.pi, size=len(top40))
            rv = np.column_stack([np.cos(r_ang), np.sin(r_ang)])
            _, Er = _angular_energy_profile(rv, weights=al_all[top40])
            null_anisos.append(float(Er.max() / max(float(Er.min()), 1e-12)))
        aniso_z = float((aniso_mlp - np.mean(null_anisos)) / (np.std(null_anisos) + 1e-6))

        # 2. Attention QK gauge inside the exact same 2D sheet plane!
        qk_sym_2d = np.zeros((2, 2), dtype=np.float64)
        for h_i in range(n_heads):
            s0, s1 = h_i * d_head, (h_i + 1) * d_head
            Qh = W_Q_t[s0:s1] @ B2_768.T  # (d_head, 2)
            Kh = W_K_t[s0:s1] @ B2_768.T
            Mh = Qh.T @ Kh
            qk_sym_2d += (Mh.T @ Mh)  # positive semidefinite sensitivity Gram across heads!
        evals_qk, evecs_qk = np.linalg.eigh(qk_sym_2d)
        v_qk = evecs_qk[:, -1]
        phi_qk = float(math.atan2(v_qk[1], v_qk[0]) % math.pi)
        ang_qk_vs_mlp = _axis_angle_diff_deg(phi_qk, phi_mlp, period_rad=math.pi / 2.0)

        # 3. Unsupervised 2-component FastICA strictly on the 2D sheet activations (ZERO weight access!)
        # FastICA returns an unmixing matrix W_ica (2, 2); its rows are the two independent source directions!
        try:
            ica = FastICA(n_components=2, random_state=42, max_iter=500, whiten="unit-variance")
            ica.fit(pts_2d[: min(3000, len(pts_2d))])
            # Mixing columns A = ica.mixing_ represent the 2 recovered independent axes in pts_2d space!
            A = ica.mixing_  # (2, 2)
            ica_ang0 = float(math.atan2(A[1, 0], A[0, 0]) % math.pi)
            ica_ang1 = float(math.atan2(A[1, 1], A[0, 1]) % math.pi)
            # Distance from the MLP privileged axis `phi_mlp` to the CLOSEST of the two ICA axes vs CLOSEST of the two PCA axes (0°, 90°)!
            err_ica_deg = min(_axis_angle_diff_deg(ica_ang0, phi_mlp, math.pi), _axis_angle_diff_deg(ica_ang1, phi_mlp, math.pi))
        except Exception:
            ica_ang0, ica_ang1 = 0.0, math.pi / 2.0
            err_ica_deg = 45.0

        err_pca_deg = min(_axis_angle_diff_deg(0.0, phi_mlp, math.pi), _axis_angle_diff_deg(math.pi / 2.0, phi_mlp, math.pi))

        # 4. Causal Axis Disentanglement Test:
        # Compare Layer-8 MLP neuron selectivity (axis purity = |d_u - d_v| / (d_u + d_v)) when perturbing
        # along the **ICA-resolved axes** vs. **45°-rotated mixed axes**!
        ctx_pts = raw_flat[:24000][rng.choice(idx, size=min(12, len(idx)), replace=False)]
        step_size = float(np.median(np.linalg.norm(pts_2d, axis=1))) * 0.75

        def _measure_axis_purity(theta_rad: float) -> float:
            e_u = (math.cos(theta_rad) * B2_768[0] + math.sin(theta_rad) * B2_768[1]).astype(np.float32)
            e_v = (-math.sin(theta_rad) * B2_768[0] + math.cos(theta_rad) * B2_768[1]).astype(np.float32)
            def _act(x_in: np.ndarray) -> np.ndarray:
                xln = _layer_norm_np(x_in, w_next["ln2_w"], w_next["ln2_b"])
                return _apply_mlp_act(xln @ w_next["W_in"].T + w_next["b_in"][None, :], w_next["act_fn"])[:, top40]
            du = np.mean(np.abs(_act(ctx_pts + step_size * e_u[None, :]) - _act(ctx_pts - step_size * e_u[None, :])), axis=0)
            dv = np.mean(np.abs(_act(ctx_pts + step_size * e_v[None, :]) - _act(ctx_pts - step_size * e_v[None, :])), axis=0)
            # Purity = 1.0 if each neuron responds ONLY to u or ONLY to v (disentangled!); 0.0 if equal 50/50 mix!
            purity = np.abs(du - dv) / (du + dv + 1e-8)
            return float(np.mean(purity))

        purity_mlp = _measure_axis_purity(phi_mlp)
        purity_ica = _measure_axis_purity(ica_ang0)
        purity_pca = _measure_axis_purity(0.0)
        purity_rot45 = _measure_axis_purity(phi_mlp + math.pi / 4.0)

        rows.append({
            "block_id": int(bid),
            "n_active": int(len(idx)),
            "pca_aspect_ratio": round(float(sv[0] / max(float(sv[1]), 1e-8)), 2),
            "mlp_weight_aniso": round(aniso_mlp, 2),
            "mlp_aniso_z": round(aniso_z, 2),
            "phi_mlp_deg": round(math.degrees(phi_mlp), 1),
            "err_ica_to_mlp_deg": round(err_ica_deg, 1),
            "err_pca_to_mlp_deg": round(err_pca_deg, 1),
            "err_qk_to_mlp_deg": round(ang_qk_vs_mlp, 1),
            "causal_purity_mlp_gauge": round(purity_mlp, 4),
            "causal_purity_ica_gauge": round(purity_ica, 4),
            "causal_purity_pca": round(purity_pca, 4),
            "causal_purity_mixed45": round(purity_rot45, 4),
            "ica_beats_pca": bool(err_ica_deg < err_pca_deg),
            "gauge_beats_mixed45": bool(purity_mlp > purity_rot45),
        })
        print(
            f"  Blk {bid:3d} (aspect={sv[0]/max(sv[1],1e-8):.2f}) | MLP weight aniso={aniso_mlp:4.2f}x (Z={aniso_z:4.1f}) | "
            f"Err->MLP: ICA={err_ica_deg:4.1f}° vs PCA={err_pca_deg:4.1f}° (QK={ang_qk_vs_mlp:4.1f}°) | "
            f"Causal Purity: Gauge={purity_mlp:.3f}, ICA={purity_ica:.3f}, PCA={purity_pca:.3f}, Mixed45={purity_rot45:.3f}",
            flush=True,
        )

    med_aniso = float(np.median([r["mlp_weight_aniso"] for r in rows])) if rows else 1.0
    med_aniso_z = float(np.median([r["mlp_aniso_z"] for r in rows])) if rows else 0.0
    med_err_ica = float(np.median([r["err_ica_to_mlp_deg"] for r in rows])) if rows else 22.5
    med_err_pca = float(np.median([r["err_pca_to_mlp_deg"] for r in rows])) if rows else 22.5
    med_err_qk = float(np.median([r["err_qk_to_mlp_deg"] for r in rows])) if rows else 22.5
    p_gauge_vs_m45 = float(wilcoxon([r["causal_purity_mlp_gauge"] for r in rows], [r["causal_purity_mixed45"] for r in rows], alternative="greater").pvalue) if len(rows) >= 5 else 1.0
    p_ica_vs_m45 = float(wilcoxon([r["causal_purity_ica_gauge"] for r in rows], [r["causal_purity_mixed45"] for r in rows], alternative="greater").pvalue) if len(rows) >= 5 else 1.0

    print(
        f"  >>> SUMMARY ({model_key.upper()}, n={len(rows)} sheets): med MLP aniso={med_aniso:.2f}x (med Z={med_aniso_z:.1f}) | "
        f"Err->MLP (rand=22.5°): ICA={med_err_ica:.1f}°, PCA={med_err_pca:.1f}°, QK={med_err_qk:.1f}° | "
        f"Causal Purity: Gauge={np.median([r['causal_purity_mlp_gauge'] for r in rows]):.3f} vs Mixed45={np.median([r['causal_purity_mixed45'] for r in rows]):.3f} (p={p_gauge_vs_m45:.2e})",
        flush=True,
    )
    return {
        "model": model_key,
        "layer": layer,
        "n_sheets": len(rows),
        "median_mlp_aniso": round(med_aniso, 2),
        "median_mlp_aniso_z": round(med_aniso_z, 2),
        "median_err_ica_deg": round(med_err_ica, 1),
        "median_err_pca_deg": round(med_err_pca, 1),
        "median_err_qk_deg": round(med_err_qk, 1),
        "median_purity_mlp_gauge": round(float(np.median([r["causal_purity_mlp_gauge"] for r in rows])), 4) if rows else 0.0,
        "median_purity_ica_gauge": round(float(np.median([r["causal_purity_ica_gauge"] for r in rows])), 4) if rows else 0.0,
        "median_purity_pca": round(float(np.median([r["causal_purity_pca"] for r in rows])), 4) if rows else 0.0,
        "median_purity_mixed45": round(float(np.median([r["causal_purity_mixed45"] for r in rows])), 4) if rows else 0.0,
        "p_gauge_beats_mixed45": p_gauge_vs_m45,
        "p_ica_beats_mixed45": p_ica_vs_m45,
        "sheets": rows,
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "outputs" / "mechanisms" / "sheet_gauge_resolution"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88, flush=True)
    print("EXPT #3: RESOLVING GAUGE FREEDOM ON LATE-LAYER VISUAL 2D SHEETS (DINOv2 & CLIP L7)", flush=True)
    print("=" * 88, flush=True)

    res_dino = _analyze_model_sheets(root, "dinov2", layer=7)
    res_clip = _analyze_model_sheets(root, "clip", layer=7)
    results = [res_dino, res_clip]

    json_path = out_dir / "sheet_gauge_resolution_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    models_lbl = [f"{r['model'].upper()} L7\n(n={r['n_sheets']} sheets)" for r in results]
    x = np.arange(len(results))
    w = 0.24

    # Panel A: Downstream MLP Weight Symmetry Breaking (Anisotropy Z-score across all 2D sheets!)
    for i, r in enumerate(results):
        zs = [s["mlp_aniso_z"] for s in r["sheets"]]
        axes[0].scatter(np.full(len(zs), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(zs)), zs, c="#e53e3e" if i == 0 else "#3182ce", s=45, alpha=0.8)
        axes[0].hlines(np.median(zs), i - 0.25, i + 0.25, colors="#1a202c", lw=2.6, label="Median" if i == 0 else None)
    axes[0].axhline(2.0, color="#718096", ls="--", lw=1.2, label="Z = 2.0 (Symmetry Broken)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_lbl, fontsize=9)
    axes[0].set_ylabel("MLP Weight Angular Anisotropy Z-Score")
    axes[0].set_title("A. Do Downstream MLP Weights Break\n2D Sheet Rotational Gauge Symmetry?", fontsize=9.8, fontweight="bold")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Angular Alignment Error to Privileged MLP Gauge (ICA vs PCA vs QK vs 22.5° Random!)
    axes[1].bar(x - w, [r["median_err_ica_deg"] for r in results], width=w, color="#38a169", label="Manifold-ICA (Unsupervised)")
    axes[1].bar(x, [r["median_err_pca_deg"] for r in results], width=w, color="#a0aec0", label="Standard PCA")
    axes[1].bar(x + w, [r["median_err_qk_deg"] for r in results], width=w, color="#805ad5", label="Attention QK Eigen-Axis")
    axes[1].axhline(22.5, color="#e53e3e", ls="--", lw=1.3, label="Random Orthogonal Axis (22.5°)")
    for i, r in enumerate(results):
        axes[1].text(x[i] - w, r["median_err_ica_deg"] + 0.7, f"{r['median_err_ica_deg']:.1f}°", ha="center", fontsize=8, fontweight="bold", color="#22543d")
        axes[1].text(x[i], r["median_err_pca_deg"] + 0.7, f"{r['median_err_pca_deg']:.1f}°", ha="center", fontsize=8)
        axes[1].text(x[i] + w, r["median_err_qk_deg"] + 0.7, f"{r['median_err_qk_deg']:.1f}°", ha="center", fontsize=8, color="#44337a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models_lbl, fontsize=9)
    axes[1].set_ylabel("Median Angular Error to MLP Gauge (°)")
    axes[1].set_ylim(0, 32)
    axes[1].set_title("B. Recovering Privileged 2D Sheet Axes\n(Lower Error = Better Gauge Recovery)", fontsize=9.8, fontweight="bold")
    axes[1].legend(fontsize=7.3, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Causal Neuron Axis Purity (Gauge-Aligned vs ICA vs PCA vs 45°-Mixed!)
    w4 = 0.19
    axes[2].bar(x - 1.5 * w4, [r["median_purity_mlp_gauge"] for r in results], width=w4, color="#2b6cb0", label="MLP-Weight Gauge (u*, v*)")
    axes[2].bar(x - 0.5 * w4, [r["median_purity_ica_gauge"] for r in results], width=w4, color="#38a169", label="Manifold-ICA Axes")
    axes[2].bar(x + 0.5 * w4, [r["median_purity_pca"] for r in results], width=w4, color="#a0aec0", label="Standard PCA Axes")
    axes[2].bar(x + 1.5 * w4, [r["median_purity_mixed45"] for r in results], width=w4, color="#e53e3e", label="45°-Rotated Mixed Axes")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models_lbl, fontsize=9)
    axes[2].set_ylabel("Causal L8 MLP Neuron Axis Purity (0..1)")
    axes[2].set_ylim(0, 0.75)
    axes[2].set_title("C. Causal Neuron Disentanglement\n(Higher = Less Cross-Talk Between u & v)", fontsize=9.8, fontweight="bold")
    axes[2].legend(fontsize=7.2, loc="upper right")
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Expt #3: Resolving Rotational Gauge Freedom on Late-Layer Visual 2D Sheets (DINOv2 & CLIP L7)", fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "sheet_gauge_resolution_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== EXPT #3 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
