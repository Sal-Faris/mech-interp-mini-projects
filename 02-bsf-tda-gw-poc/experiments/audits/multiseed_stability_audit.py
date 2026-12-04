"""Multi-Seed Stability & Subspace Identifiability Audit (Sprint 9).

Tests the fundamental reproducibility question for unsupervised GrassmannianBSF:
    Are discovered nonlinear manifolds (e.g., DINOv2 L3 #41 Color Wheel,
    CLIP L7 #237 OCR Arc, GPT-2 L7 #158 Infinitive-Negation Curve, and the
    full nonlinear population) **identifiable, reproducible geometric objects**
    across completely independent random initializations (`seed = 42, 137, 2025`),
    or are they artifacts of one lucky random seed?

For each of 3 flagship layers (`DINOv2 L3`, `CLIP L7`, `GPT-2 L7`):
    1. Load existing `seed=42` checkpoint (`G=256, b=3, l0=6`) so exact headline
       block IDs are audited directly.
    2. Train 2 completely independent fresh seeds (`seed=137`, `seed=2025`) on
       the exact same activation distribution.
    3. Run the imposter-hardened unified geometric scanner (`src/unified_scanner.py`)
       on all 3 seeds to measure macro census stability (`mean ± std` of `R^2`,
       `True Nonlinear %`, `Packed Linear %`, `Unstructured %`).
    4. Compute exact Grassmannian subspace overlap `Sim(U, V) = ||U^T V||_F / sqrt(3)`
       between Seed 42 and Seeds {137, 2025}, comparing:
           - True Nonlinear Manifolds vs. Packed Linear vs. Unstructured / Null
           - Against an exact empirical 256-block Random-3D max-overlap baseline
           - Plus Hungarian 1-to-1 optimal dictionary matching & twin topology preservation!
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
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, spearmanr

from src.bsf_train import GrassmannianBSF, encode_blocks, train_bsf
from src.geom_scanner import scan_all_blocks
from src.unified_scanner import fit_k_ray_linear_cone


BENCHMARKS = [
    {
        "key": "dinov2_l3",
        "label": "DINOv2 L3",
        "norm_file": "atlas_dinov2_l3_n3000_norm.npy",
        "ckpt_42": "atlas_bsf_dinov2_l3_n3000_g256_b3_k6_ep120.pt",
        "spotlight_blk": 41,
        "spotlight_name": "DINOv2 L3 #41\n(Color Wheel)",
    },
    {
        "key": "clip_l7",
        "label": "CLIP L7",
        "norm_file": "atlas_clip_l7_n3000_norm.npy",
        "ckpt_42": "atlas_bsf_clip_l7_n3000_g256_b3_k6_ep120.pt",
        "spotlight_blk": 237,
        "spotlight_name": "CLIP L7 #237\n(OCR Text Arc)",
    },
    {
        "key": "gpt2_l7",
        "label": "GPT-2 L7",
        "norm_file": "atlas_llm_gpt2_l7_n1600_norm.npy",
        "ckpt_42": "atlas_llm_bsf_gpt2_l7_n1600_g256_b3_k6_ep120.pt",
        "spotlight_blk": 158,
        "spotlight_name": "GPT-2 L7 #158\n(Infinitive-Neg)",
    },
]


def _load_bsf_checkpoint(ckpt_path: Path, device: str) -> GrassmannianBSF:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    d_in = int(ckpt.get("d_in", 768))
    n_groups = int(ckpt.get("n_groups", 256))
    group_size = int(ckpt.get("group_size", 3))
    l0 = int(ckpt.get("l0", 6))
    model = GrassmannianBSF(d_in=d_in, n_groups=n_groups, group_size=group_size, l0=l0).to(device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def _grassmann_sim_matrix(dec_a: np.ndarray, dec_b: np.ndarray) -> np.ndarray:
    """Compute exact chordal Grassmannian overlap ||U_g^T V_h||_F / sqrt(b) in [0, 1]."""
    b = dec_a.shape[1]
    overlaps = np.einsum("gbd,hcd->ghbc", dec_a, dec_b, optimize=True)
    frob = np.sqrt(np.maximum(np.sum(overlaps * overlaps, axis=(2, 3)), 0.0))
    return (frob / math.sqrt(float(b))).astype(np.float32)


def _principal_cos1(u: np.ndarray, v: np.ndarray) -> float:
    """Largest principal cosine cos(theta_1) between two orthonormal 3D frames (3, d)."""
    sv = np.linalg.svd(u @ v.T, compute_uv=False)
    return float(np.clip(sv[0], 0.0, 1.0))


def _random_3d_max_baseline(d_in: int = 768, n_groups: int = 256, b: int = 3, seed: int = 999) -> Tuple[float, float]:
    """Empirical max-of-256 and Hungarian-matched Grassmannian overlap between two random 3D dictionaries."""
    rng = np.random.default_rng(seed)

    def _rand_dict() -> np.ndarray:
        raw = rng.normal(0.0, 1.0, size=(n_groups, b, d_in)).astype(np.float32)
        out = np.empty_like(raw)
        for g in range(n_groups):
            q, _ = np.linalg.qr(raw[g].T)
            out[g] = q[:, :b].T
        return out

    da, db = _rand_dict(), _rand_dict()
    sim = _grassmann_sim_matrix(da, db)
    max_med = float(np.median(sim.max(axis=1)))
    ri, ci = linear_sum_assignment(-sim)
    hung_mean = float(np.mean(sim[ri, ci]))
    return max_med, hung_mean


RAW_NONLINEAR_3D = {
    "Closed Ring (S1)",
    "Curved 1D Arc",
    "3D Curve / Helix",
    "Flat 2D Sheet / Disk",
    "Curved 2D Surface",
    "Branching / Starburst",
}


def _bucket(gcls: str) -> str:
    if gcls in RAW_NONLINEAR_3D:
        return "True Nonlinear"
    if gcls in ("Unstructured / Null-Matched", "Too Sparse"):
        return "Unstructured"
    return "Packed Linear"


def _scan_3d_imposter_hardened(
    z_codes: np.ndarray,
    active_mask: np.ndarray,
    ent_sub: np.ndarray,
    seed: int,
) -> Dict[int, Dict[str, Any]]:
    """Fast 3D H_1 scanner + exact k-ray L-shape/starburst imposter filter (25x faster than H_2)."""
    scanned = scan_all_blocks(
        z_codes=z_codes,
        active_mask=active_mask,
        min_active=150,
        image_ids=ent_sub,
        min_images=25,
        n_fps=110,
        n_null=6,
        seed=seed,
        verbose=False,
    )
    rng = np.random.default_rng(seed + 101)
    by_blk: Dict[int, Dict[str, Any]] = {}
    for rec in scanned:
        g = int(rec["block_id"])
        gcls = str(rec["geometry_class"])
        if gcls in RAW_NONLINEAR_3D:
            idx = np.flatnonzero(active_mask[:, g])
            pts = np.ascontiguousarray(z_codes[idx, g, :], dtype=np.float32)
            norms = np.linalg.norm(pts, axis=1)
            tau = float(np.percentile(norms, 25))
            pts_hi = pts[norms >= tau]
            if len(pts_hi) > 1500:
                pts_hi = pts_hi[rng.choice(len(pts_hi), size=1500, replace=False)]
            radial_span = float(np.percentile(norms[norms >= tau], 90) / (np.percentile(norms[norms >= tau], 10) + 1e-8))
            fit2 = fit_k_ray_linear_cone(pts_hi, k=2, n_restarts=5, seed=seed + g * 7)
            fit3 = fit_k_ray_linear_cone(pts_hi, k=3, n_restarts=5, seed=seed + g * 13)
            is_l = (
                fit2["cone_r2"] >= 0.88
                and fit2["ray_angle_deg"] >= 35.0
                and (fit2["mid_frac"] < 0.14 or fit2["r_mid_ratio"] < 0.55)
                and radial_span >= 2.2
            )
            is_star3 = (fit3["cone_r2"] >= 0.92 and fit3["p25_cos"] >= 0.93)
            if is_star3 or (gcls in ("Curved 1D Arc", "Branching / Starburst") and is_l):
                rec["geometry_class"] = "Packed Multi-Linear (LRH)"
        by_blk[g] = rec
    return by_blk


def _eval_r2(model: GrassmannianBSF, x_eval: np.ndarray, device: str) -> float:
    with torch.no_grad():
        xb = torch.from_numpy(x_eval).to(device)
        x_hat, _, _, _ = model(xb)
        mse = float(torch.mean((xb - x_hat) ** 2).item())
        var = float(torch.mean((xb - xb.mean(dim=0, keepdim=True)) ** 2).item())
    return float(1.0 - mse / max(var, 1e-8))


def run_audit() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parents[2]
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "audits" / "multiseed_stability"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== SPRINT 9: MULTI-SEED BSF STABILITY & IDENTIFIABILITY AUDIT ({device}) ===", flush=True)

    rand_max_med, rand_hung_mean = _random_3d_max_baseline(d_in=768, n_groups=256, b=3, seed=999)
    print(f"Empirical Random-3D (G=256, d=768): max-of-256 median={rand_max_med:.4f}, Hungarian mean={rand_hung_mean:.4f}", flush=True)

    all_reports: List[Dict[str, Any]] = []
    scatter_s42: List[float] = []
    scatter_twin: List[float] = []
    scatter_model: List[str] = []

    for bench in BENCHMARKS:
        t_b = time.time()
        print(f"\n================ {bench['label']} ================", flush=True)
        arr = np.load(cache_dir / bench["norm_file"]).astype(np.float32)
        n_ent, n_tok, d_in = arr.shape
        flat_all = arr.reshape(-1, d_in)
        ent_all = np.repeat(np.arange(n_ent, dtype=np.int32), n_tok)

        # Deterministic 80k sample for training/scanning across all 3 seeds (identical data!)
        rng_sub = np.random.default_rng(777)
        n_use = min(80000, len(flat_all))
        sub_idx = rng_sub.choice(len(flat_all), size=n_use, replace=False)
        x_sub = np.ascontiguousarray(flat_all[sub_idx], dtype=np.float32)
        ent_sub = ent_all[sub_idx]
        x_eval = np.ascontiguousarray(x_sub[:12000], dtype=np.float32)
        del arr, flat_all, ent_all
        gc.collect()

        seeds = [42, 137, 2025]
        seed_models: Dict[int, Dict[str, Any]] = {}

        for s in seeds:
            if s == 42:
                model = _load_bsf_checkpoint(cache_dir / bench["ckpt_42"], device=device)
                r2 = _eval_r2(model, x_eval, device=device)
                print(f"  [Seed 42] Loaded saved checkpoint | eval R^2={r2:.4f}", flush=True)
            else:
                model, metrics = train_bsf(
                    x_sub,
                    n_groups=256,
                    group_size=3,
                    l0=6,
                    epochs=100,
                    batch_size=2048,
                    lr=3e-3,
                    resample_dead=True,
                    seed=s,
                    device=device,
                    verbose=False,
                )
                r2 = _eval_r2(model, x_eval, device=device)
                print(f"  [Seed {s}] Trained fresh GrassmannianBSF (100 ep) | eval R^2={r2:.4f}", flush=True)

            dec = model.decoder.detach().cpu().numpy().astype(np.float32)
            enc = encode_blocks(model, x_sub, batch_size=4096)
            z_codes, active_mask = enc["z"], enc["active_mask"]
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            by_blk = _scan_3d_imposter_hardened(
                z_codes=z_codes,
                active_mask=active_mask,
                ent_sub=ent_sub,
                seed=s * 17 + 5,
            )
            scanned = list(by_blk.values())
            n_elig = max(1, len(scanned))
            n_nl = sum(1 for r in scanned if _bucket(r["geometry_class"]) == "True Nonlinear")
            n_lin = sum(1 for r in scanned if _bucket(r["geometry_class"]) == "Packed Linear")
            n_un = sum(1 for r in scanned if _bucket(r["geometry_class"]) == "Unstructured")
            print(
                f"    Scanned {n_elig}/256 active blocks -> True NL={100*n_nl/n_elig:.1f}% ({n_nl}) | "
                f"Packed Lin={100*n_lin/n_elig:.1f}% ({n_lin}) | Unstruct={100*n_un/n_elig:.1f}% ({n_un})",
                flush=True,
            )
            seed_models[s] = {
                "r2": round(r2, 4),
                "decoder": dec,
                "scanned": by_blk,
                "n_elig": n_elig,
                "nl_pct": round(100.0 * n_nl / n_elig, 2),
                "lin_pct": round(100.0 * n_lin / n_elig, 2),
                "un_pct": round(100.0 * n_un / n_elig, 2),
            }
            del z_codes, active_mask
            gc.collect()

        # Cross-seed subspace identifiability (Seed 42 -> Seeds 137 & 2025)
        dec42 = seed_models[42]["decoder"]
        scan42 = seed_models[42]["scanned"]

        sim_42_137 = _grassmann_sim_matrix(dec42, seed_models[137]["decoder"])
        sim_42_2025 = _grassmann_sim_matrix(dec42, seed_models[2025]["decoder"])
        sim_137_2025 = _grassmann_sim_matrix(seed_models[137]["decoder"], seed_models[2025]["decoder"])

        hung_scores = []
        for sm in (sim_42_137, sim_42_2025, sim_137_2025):
            ri, ci = linear_sum_assignment(-sm)
            hung_scores.append(float(np.mean(sm[ri, ci])))

        # Per-block max similarity averaged across the 2 independent target seeds
        bucket_sims: Dict[str, List[float]] = {"True Nonlinear": [], "Packed Linear": [], "Unstructured": []}
        nl_twin_preserved = 0
        nl_twin_total = 0
        nl_high_match = 0  # >= 0.50 Grassmannian overlap

        for g, rec42 in scan42.items():
            bkt = _bucket(rec42["geometry_class"])
            h137 = int(np.argmax(sim_42_137[g]))
            h2025 = int(np.argmax(sim_42_2025[g]))
            s137 = float(sim_42_137[g, h137])
            s2025 = float(sim_42_2025[g, h2025])
            avg_sim = 0.5 * (s137 + s2025)
            bucket_sims[bkt].append(avg_sim)

            if bkt == "True Nonlinear":
                if avg_sim >= 0.50:
                    nl_high_match += 1
                for target_s, h_idx, s_val in ((137, h137, s137), (2025, h2025, s2025)):
                    trec = seed_models[target_s]["scanned"].get(h_idx)
                    if trec is not None:
                        nl_twin_total += 1
                        if _bucket(trec["geometry_class"]) == "True Nonlinear":
                            nl_twin_preserved += 1
                        scatter_s42.append(float(rec42["geo_stretch"]))
                        scatter_twin.append(float(trec["geo_stretch"]))
                        scatter_model.append(bench["label"])

        nl_arr = np.array(bucket_sims["True Nonlinear"], dtype=np.float64)
        lin_arr = np.array(bucket_sims["Packed Linear"], dtype=np.float64)
        un_arr = np.array(bucket_sims["Unstructured"], dtype=np.float64)

        p_nl_vs_un = (
            float(mannwhitneyu(nl_arr, un_arr, alternative="greater").pvalue)
            if len(nl_arr) >= 3 and len(un_arr) >= 3
            else 1.0
        )
        p_nl_vs_lin = (
            float(mannwhitneyu(nl_arr, lin_arr, alternative="greater").pvalue)
            if len(nl_arr) >= 3 and len(lin_arr) >= 3
            else 1.0
        )

        # Headline spotlight block check!
        sp_g = int(bench["spotlight_blk"])
        sp_h137 = int(np.argmax(sim_42_137[sp_g]))
        sp_h2025 = int(np.argmax(sim_42_2025[sp_g]))
        sp_s137 = float(sim_42_137[sp_g, sp_h137])
        sp_s2025 = float(sim_42_2025[sp_g, sp_h2025])
        sp_cos1_137 = _principal_cos1(dec42[sp_g], seed_models[137]["decoder"][sp_h137])
        sp_cos1_2025 = _principal_cos1(dec42[sp_g], seed_models[2025]["decoder"][sp_h2025])
        sp_cls42 = scan42[sp_g]["geometry_class"] if sp_g in scan42 else "N/A"
        sp_cls137 = seed_models[137]["scanned"][sp_h137]["geometry_class"] if sp_h137 in seed_models[137]["scanned"] else "N/A"
        sp_cls2025 = seed_models[2025]["scanned"][sp_h2025]["geometry_class"] if sp_h2025 in seed_models[2025]["scanned"] else "N/A"

        macro_r2 = [seed_models[s]["r2"] for s in seeds]
        macro_nl = [seed_models[s]["nl_pct"] for s in seeds]
        macro_lin = [seed_models[s]["lin_pct"] for s in seeds]
        macro_un = [seed_models[s]["un_pct"] for s in seeds]

        rep = {
            "key": bench["key"],
            "label": bench["label"],
            "spotlight_blk": sp_g,
            "spotlight_name": bench["spotlight_name"],
            "macro": {
                "r2_mean": round(float(np.mean(macro_r2)), 4),
                "r2_std": round(float(np.std(macro_r2)), 4),
                "nl_pct_mean": round(float(np.mean(macro_nl)), 2),
                "nl_pct_std": round(float(np.std(macro_nl)), 2),
                "lin_pct_mean": round(float(np.mean(macro_lin)), 2),
                "lin_pct_std": round(float(np.std(macro_lin)), 2),
                "un_pct_mean": round(float(np.mean(macro_un)), 2),
                "un_pct_std": round(float(np.std(macro_un)), 2),
                "per_seed": {
                    str(s): {k: seed_models[s][k] for k in ("r2", "nl_pct", "lin_pct", "un_pct", "n_elig")}
                    for s in seeds
                },
            },
            "identifiability": {
                "hungarian_mean": round(float(np.mean(hung_scores)), 4),
                "hungarian_vs_rand_x": round(float(np.mean(hung_scores) / rand_hung_mean), 2),
                "nl_count": int(len(nl_arr)),
                "nl_med_sim": round(float(np.median(nl_arr)), 4) if len(nl_arr) else 0.0,
                "nl_mean_sim": round(float(np.mean(nl_arr)), 4) if len(nl_arr) else 0.0,
                "nl_vs_rand_x": round(float(np.median(nl_arr) / rand_max_med), 2) if len(nl_arr) else 0.0,
                "nl_pct_ge_050": round(100.0 * nl_high_match / max(1, len(nl_arr)), 1),
                "lin_count": int(len(lin_arr)),
                "lin_med_sim": round(float(np.median(lin_arr)), 4) if len(lin_arr) else 0.0,
                "un_count": int(len(un_arr)),
                "un_med_sim": round(float(np.median(un_arr)), 4) if len(un_arr) else 0.0,
                "p_nl_gt_un": p_nl_vs_un,
                "p_nl_gt_lin": p_nl_vs_lin,
                "nl_twin_preserved_pct": round(100.0 * nl_twin_preserved / max(1, nl_twin_total), 1),
                "nl_twin_preserved_n": f"{nl_twin_preserved}/{nl_twin_total}",
            },
            "spotlight": {
                "blk42": sp_g,
                "cls42": sp_cls42,
                "twin137_blk": sp_h137,
                "twin137_sim": round(sp_s137, 4),
                "twin137_cos1": round(sp_cos1_137, 4),
                "twin137_cls": sp_cls137,
                "twin2025_blk": sp_h2025,
                "twin2025_sim": round(sp_s2025, 4),
                "twin2025_cos1": round(sp_cos1_2025, 4),
                "twin2025_cls": sp_cls2025,
                "mean_sim": round(0.5 * (sp_s137 + sp_s2025), 4),
                "vs_rand_x": round(0.5 * (sp_s137 + sp_s2025) / rand_max_med, 2),
            },
            "elapsed_sec": round(time.time() - t_b, 1),
        }
        all_reports.append(rep)

        print(
            f"  >> Macro (3 seeds): R^2={rep['macro']['r2_mean']:.3f}±{rep['macro']['r2_std']:.3f} | "
            f"NL={rep['macro']['nl_pct_mean']:.1f}±{rep['macro']['nl_pct_std']:.1f}% | "
            f"Lin={rep['macro']['lin_pct_mean']:.1f}±{rep['macro']['lin_pct_std']:.1f}%",
            flush=True,
        )
        print(
            f"  >> Identifiability: NL med={rep['identifiability']['nl_med_sim']:.3f} ({rep['identifiability']['nl_vs_rand_x']:.1f}x rand) "
            f"vs Lin={rep['identifiability']['lin_med_sim']:.3f} vs Unstruct={rep['identifiability']['un_med_sim']:.3f} "
            f"(NL>Unstruct p={p_nl_vs_un:.2e}) | Hungarian={rep['identifiability']['hungarian_mean']:.3f} ({rep['identifiability']['hungarian_vs_rand_x']:.1f}x rand)",
            flush=True,
        )
        print(
            f"  >> Spotlight #{sp_g} ({sp_cls42}): "
            f"Seed137->#{sp_h137} sim={sp_s137:.3f} (cos1={sp_cos1_137:.3f}, {sp_cls137}) | "
            f"Seed2025->#{sp_h2025} sim={sp_s2025:.3f} (cos1={sp_cos1_2025:.3f}, {sp_cls2025})",
            flush=True,
        )
        print(
            f"  >> Twin Nonlinear Preservation: {rep['identifiability']['nl_twin_preserved_n']} "
            f"({rep['identifiability']['nl_twin_preserved_pct']:.1f}%)",
            flush=True,
        )

    rho_stretch, p_stretch = (
        spearmanr(scatter_s42, scatter_twin) if len(scatter_s42) >= 5 else (0.0, 1.0)
    )
    summary = {
        "random_3d_max256_median": round(rand_max_med, 4),
        "random_3d_hungarian_mean": round(rand_hung_mean, 4),
        "cross_seed_stretch_spearman_r": round(float(rho_stretch), 4),
        "cross_seed_stretch_spearman_p": float(p_stretch),
        "benchmarks": all_reports,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }

    rep_path = out_dir / "multiseed_stability_report.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # --- 4-Panel Publication Summary Plot ---
    _plot_summary(summary, scatter_s42, scatter_twin, scatter_model, out_dir / "multiseed_stability_summary.png")
    print(f"\nSaved report -> {rep_path}", flush=True)
    print(f"Saved figure -> {out_dir / 'multiseed_stability_summary.png'}", flush=True)
    print(f"Total elapsed: {time.time() - t0:.1f}s", flush=True)


def _plot_summary(
    summary: Dict[str, Any],
    scatter_s42: List[float],
    scatter_twin: List[float],
    scatter_model: List[str],
    png_path: Path,
) -> None:
    all_reports = summary["benchmarks"]
    rand_max_med = float(summary["random_3d_max256_median"])
    rand_hung_mean = float(summary["random_3d_hungarian_mean"])
    rho_stretch = float(summary["cross_seed_stretch_spearman_r"])
    p_stretch = float(summary["cross_seed_stretch_spearman_p"])

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panel A: Macro Census Reproducibility (mean ± std across 3 independent seeds)
    ax = axes[0, 0]
    xs = np.arange(len(all_reports))
    w = 0.25
    nl_m = [r["macro"]["nl_pct_mean"] for r in all_reports]
    nl_s = [r["macro"]["nl_pct_std"] for r in all_reports]
    lin_m = [r["macro"]["lin_pct_mean"] for r in all_reports]
    lin_s = [r["macro"]["lin_pct_std"] for r in all_reports]
    un_m = [r["macro"]["un_pct_mean"] for r in all_reports]
    un_s = [r["macro"]["un_pct_std"] for r in all_reports]

    ax.bar(xs - w, nl_m, w, yerr=nl_s, capsize=4, color="#e53e3e", label="True Nonlinear %")
    ax.bar(xs, lin_m, w, yerr=lin_s, capsize=4, color="#805ad5", label="Packed Linear %")
    ax.bar(xs + w, un_m, w, yerr=un_s, capsize=4, color="#a0aec0", label="Unstructured %")
    for i, r in enumerate(all_reports):
        ax.text(xs[i] - w, nl_m[i] + nl_s[i] + 2.0, f"{nl_m[i]:.1f}±{nl_s[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#c53030")
        ax.text(xs[i], 100.5, f"R²={r['macro']['r2_mean']:.3f}±{r['macro']['r2_std']:.3f}", ha="center", fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="#f7fafc", ec="#cbd5e0"))
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in all_reports], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("% of Active Blocks (mean ± std, 3 seeds)")
    ax.set_ylim(0, 122)
    ax.set_title("A. Macro Geometry Census Stability (Seeds 42, 137, 2025)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper center", ncol=3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-Seed Grassmannian Subspace Identifiability by Geometry Class
    ax = axes[0, 1]
    nl_id = [r["identifiability"]["nl_med_sim"] for r in all_reports]
    lin_id = [r["identifiability"]["lin_med_sim"] for r in all_reports]
    un_id = [r["identifiability"]["un_med_sim"] for r in all_reports]
    ax.bar(xs - w, nl_id, w, color="#e53e3e", label="True Nonlinear")
    ax.bar(xs, lin_id, w, color="#805ad5", label="Packed Linear")
    ax.bar(xs + w, un_id, w, color="#718096", label="Unstructured / CLT")
    ax.axhline(rand_max_med, color="#1a202c", linestyle="--", linewidth=1.4, label=f"Random 3D Max-of-256 ({rand_max_med:.3f})")
    for i, r in enumerate(all_reports):
        pv = r["identifiability"]["p_nl_gt_un"]
        p_txt = f"p={pv:.1e}" if pv < 0.01 else f"p={pv:.2f}"
        ax.text(xs[i] - w, nl_id[i] + 0.02, f"{nl_id[i]:.2f}\n({r['identifiability']['nl_vs_rand_x']:.1f}×)", ha="center", fontsize=8, fontweight="bold", color="#c53030")
        ax.text(xs[i] + w, un_id[i] + 0.02, f"{un_id[i]:.2f}", ha="center", fontsize=8, color="#4a5568")
        ax.text(xs[i], max(nl_id[i], lin_id[i], un_id[i]) + 0.12, f"NL>Unst: {p_txt}", ha="center", fontsize=7.8, style="italic")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"] for r in all_reports], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Median Best-Match Grassmannian Sim ||U^T V||_F / √3")
    ax.set_ylim(0, 1.05)
    ax.set_title("B. Subspace Identifiability: Nonlinear vs. Linear vs. Unstructured", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Headline Spotlight Manifolds Reproducibility Across Independent Seeds
    ax = axes[1, 0]
    s137_vals = [r["spotlight"]["twin137_sim"] for r in all_reports]
    s2025_vals = [r["spotlight"]["twin2025_sim"] for r in all_reports]
    c1_vals = [0.5 * (r["spotlight"]["twin137_cos1"] + r["spotlight"]["twin2025_cos1"]) for r in all_reports]
    w2 = 0.25
    ax.bar(xs - w2, s137_vals, w2, color="#3182ce", label="3D Frame Sim (Seed 42 ↔ 137)")
    ax.bar(xs, s2025_vals, w2, color="#2b6cb0", label="3D Frame Sim (Seed 42 ↔ 2025)")
    ax.bar(xs + w2, c1_vals, w2, color="#38a169", label="Top Principal Axis cos(θ₁)")
    ax.axhline(rand_max_med, color="#1a202c", linestyle="--", linewidth=1.3, label=f"Random 3D Max ({rand_max_med:.3f})")
    for i, r in enumerate(all_reports):
        sp = r["spotlight"]
        ax.text(xs[i] - w2, sp["twin137_sim"] + 0.02, f"{sp['twin137_sim']:.2f}", ha="center", fontsize=8, fontweight="bold", color="#2b6cb0")
        ax.text(xs[i], sp["twin2025_sim"] + 0.02, f"{sp['twin2025_sim']:.2f}", ha="center", fontsize=8, fontweight="bold", color="#1a365d")
        ax.text(xs[i] + w2, c1_vals[i] + 0.02, f"{c1_vals[i]:.2f}", ha="center", fontsize=8, fontweight="bold", color="#276749")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["spotlight_name"] for r in all_reports], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Cross-Seed Similarity [0, 1]")
    ax.set_ylim(0, 1.24)
    ax.set_title("C. Headline Spotlight Manifolds: Strong Axis Lock, Spare-Axis Split", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=7.7, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Global 1-to-1 Hungarian Match vs. Fixed-3D Twin Nonlinear Preservation
    ax = axes[1, 1]
    if scatter_s42:
        colors_m = {"DINOv2 L3": "#3182ce", "CLIP L7": "#e53e3e", "GPT-2 L7": "#805ad5"}
        for lbl, col in colors_m.items():
            pts_x = [x for x, m in zip(scatter_s42, scatter_model) if m == lbl]
            pts_y = [y for y, m in zip(scatter_twin, scatter_model) if m == lbl]
            if pts_x:
                ax.scatter(pts_x, pts_y, alpha=0.72, s=34, color=col, edgecolors="white", linewidth=0.4, label=lbl)
        lo = min(min(scatter_s42), min(scatter_twin)) * 0.95
        hi = max(max(scatter_s42), max(scatter_twin)) * 1.05
        ax.plot([lo, hi], [lo, hi], "--", color="#718096", linewidth=1.2, label="Identity (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Seed 42 Geodesic Stretch (Curvature)")
        ax.set_ylabel("Matched Independent-Seed Twin Geodesic Stretch")
        ax.set_title(f"D. Cross-Seed Curvature Consistency (Spearman ρ={rho_stretch:.3f}, p={p_stretch:.1e})", fontsize=10.2, fontweight="bold")
    else:
        hung = [r["identifiability"]["hungarian_mean"] for r in all_reports]
        nl50 = [r["identifiability"]["nl_pct_ge_050"] / 100.0 for r in all_reports]
        pres = [r["identifiability"]["nl_twin_preserved_pct"] / 100.0 for r in all_reports]
        ax.bar(xs - w, hung, w, color="#3182ce", label="Hungarian 1-to-1 Dict Sim (all 256 blks)")
        ax.bar(xs, nl50, w, color="#38a169", label="Frac. Nonlinear Blks w/ Sim ≥ 0.50")
        ax.bar(xs + w, pres, w, color="#dd6b20", label="Fixed-3D Twin Stays Pure Nonlinear")
        ax.axhline(rand_hung_mean, color="#1a202c", linestyle="--", linewidth=1.3, label=f"Random 3D Hungarian ({rand_hung_mean:.3f})")
        for i, r in enumerate(all_reports):
            ax.text(xs[i] - w, hung[i] + 0.025, f"{hung[i]:.2f}\n({r['identifiability']['hungarian_vs_rand_x']:.1f}×)", ha="center", fontsize=8, fontweight="bold", color="#2b6cb0")
            ax.text(xs[i], nl50[i] + 0.025, f"{100*nl50[i]:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#276749")
            ax.text(xs[i] + w, pres[i] + 0.025, f"{100*pres[i]:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#c05621")
        ax.set_xticks(xs)
        ax.set_xticklabels([r["label"] for r in all_reports], fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Fraction / Similarity [0, 1]")
        ax.set_ylim(0, 1.24)
        ax.set_title("D. Global 1-to-1 Match vs. Fixed-3D Spare-Axis Splitting", fontsize=10.3, fontweight="bold")
        ax.text(0.5, 0.04, f"Cross-seed twin stretch ρ={rho_stretch:.3f} (p={p_stretch:.2f}): fixed-3D spare axes repack nonlinear planes",
                transform=ax.transAxes, ha="center", fontsize=7.6, style="italic",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fffaf0", ec="#dd6b20"))
        ax.legend(fontsize=7.6, loc="upper left", ncol=1, frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Multi-Seed GrassmannianBSF Stability & Subspace Identifiability Audit (3 Independent Seeds × 3 Architectures)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        root = Path(__file__).resolve().parents[2]
        out_dir = root / "outputs" / "audits" / "multiseed_stability"
        summary = json.loads((out_dir / "multiseed_stability_report.json").read_text(encoding="utf-8"))
        _plot_summary(summary, [], [], [], out_dir / "multiseed_stability_summary.png")
        print("Replotted cleanly!", flush=True)
    else:
        run_audit()
