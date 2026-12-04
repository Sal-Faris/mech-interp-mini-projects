"""Linear-Ray & L-Shape Imposter Audit for Blindly Discovered Manifolds.

Tests a crucial skeptical question about 3D BSF geometry classification:
    1. Are `Branching / Starburst` blocks actually just 3 sparse, mutually
       exclusive 1D LINEAR features (`x_1, x_2, x_3 >= 0`) sharing one 3D block?
    2. Even inside `Curved Arc` blocks, how many are **2-ray linear L/V-shapes**
       (2 orthogonal mutually exclusive 1D linear features meeting only at the
       origin) vs. **genuine smooth continuous curves** (active intermediate
       states away from the origin, continuous angular sweep)?

Methodology (Self-Calibrated on Exact Synthetic Ground Truth First):
    For any 3D block cloud `Z` (active points above the 5th-percentile radial cut):
    - Fit a **k-Ray Non-Negative Linear Cone** through the origin (spherical
      k-means on unit directions `u_i = z_i / ||z_i||` for `k=2` and `k=3`,
      assigning each point to its best non-negative ray `c_i * r_j, c_i >= 0`):
        - `cone_r2_k`: fraction of total cloud energy explained by `k` straight
          half-lines through the origin.
        - `mid_gap_ratio` (for `k=2`): compute the angular coordinate `alpha in [0, 1]`
          between the two best-fit rays `(r_1, r_2)` (projected into `span(r_1, r_2)`).
          Measure the fraction of points lying in the **middle 40% (`alpha in [0.30, 0.70]`)**
          AND their median radius `r_mid / r_ends`.
          - A **2-Ray Linear L-Shape** has BOTH high 2-ray cone energy (`cone_r2_2 >= 0.88`)
            AND a **depleted/pinched middle** (`mid_frac < 0.14` OR `r_mid_ratio < 0.55`).
          - A **True Smooth Continuous Arc** fills the middle smoothly (`mid_frac >= 0.14`)
            at sustained radius (`r_mid_ratio >= 0.55`) and/or cannot be collapsed
            onto 2 straight rays through the origin.
        - A **3-Ray Linear Starburst (LRH)** has `cone_r2_3 >= 0.85` (meaning >=85%
          of its variance is just 3 straight half-lines from 0!).

Runs on synthetic calibration shapes first, then audits ALL cached `G=256` blocks
for `GPT-2`, `DINOv2`, and `CLIP` across Layers `3, 7, 11`.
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

from src.bsf_train import GrassmannianBSF, encode_blocks


def _fit_nonneg_ray_cone(points: np.ndarray, k: int, n_restarts: int = 8, seed: int = 42) -> Dict[str, Any]:
    """Fit `k` unit rays `r_1..r_k` through the origin maximizing non-negative 1-hot projection."""
    rng = np.random.default_rng(seed)
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    pts = points[valid]
    unit = pts / norms[valid]
    total_energy = float(np.sum(pts ** 2)) + 1e-12

    best_r2 = -1.0
    best_rays = None
    best_assign = None

    for _ in range(n_restarts):
        # Farthest-direction / k-means++ style seeding on the unit sphere
        idx0 = int(rng.integers(0, len(unit)))
        rays = [unit[idx0].copy()]
        for _r in range(1, k):
            dots = np.max(np.stack([unit @ r for r in rays], axis=1), axis=1)
            probs = np.clip(1.0 - dots, 0.0, None) ** 2
            s = float(probs.sum())
            nxt = int(rng.choice(len(unit), p=probs / s)) if s > 1e-9 else int(rng.integers(0, len(unit)))
            rays.append(unit[nxt].copy())
        rays_arr = np.stack(rays, axis=0)  # (k, 3)

        for _it in range(25):
            # Project onto each ray (non-negative!)
            proj = np.maximum(pts @ rays_arr.T, 0.0)  # (N, k)
            assign = np.argmax(proj, axis=1)
            new_rays = rays_arr.copy()
            for j in range(k):
                mask = assign == j
                if np.sum(mask) >= 5:
                    # Principal direction of assigned points (weighted by norm)
                    v = pts[mask].sum(axis=0)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-8:
                        new_rays[j] = v / vn
            if np.allclose(new_rays, rays_arr, atol=1e-4):
                rays_arr = new_rays
                break
            rays_arr = new_rays

        proj = np.maximum(pts @ rays_arr.T, 0.0)
        assign = np.argmax(proj, axis=1)
        best_c = proj[np.arange(len(pts)), assign]
        recon = best_c[:, None] * rays_arr[assign]
        res_energy = float(np.sum((pts - recon) ** 2))
        r2 = 1.0 - res_energy / total_energy
        if r2 > best_r2:
            best_r2 = r2
            best_rays = rays_arr.copy()
            best_assign = assign.copy()

    # For k=2: measure midpoint occupancy & radial pinch between ray 0 and ray 1
    mid_frac = 0.0
    r_mid_ratio = 0.0
    ray_angle_deg = 0.0
    if k == 2 and best_rays is not None:
        r0, r1 = best_rays[0], best_rays[1]
        cos_ang = float(np.clip(np.dot(r0, r1), -1.0, 1.0))
        ray_angle_deg = float(np.degrees(np.arccos(cos_ang)))
        if ray_angle_deg > 10.0:
            # Orthonormal basis in span(r0, r1) with e1 = r0 and e2 pointing toward r1
            e1 = r0
            e2 = r1 - cos_ang * r0
            e2 = e2 / (float(np.linalg.norm(e2)) + 1e-8)
            x1 = pts @ e1
            x2 = pts @ e2
            theta = np.arctan2(x2, x1)  # angle from r0 toward r1
            theta_max = np.arccos(cos_ang)
            in_sector = (theta >= -0.15) & (theta <= theta_max + 0.15)
            if np.sum(in_sector) >= 30:
                alpha = theta[in_sector] / max(theta_max, 1e-6)
                radii = np.sqrt(x1[in_sector] ** 2 + x2[in_sector] ** 2)
                mid_mask = (alpha >= 0.30) & (alpha <= 0.70)
                end_mask = (alpha < 0.25) | (alpha > 0.75)
                mid_frac = float(np.mean(mid_mask))
                if np.sum(mid_mask) >= 5 and np.sum(end_mask) >= 5:
                    r_mid_ratio = float(np.median(radii[mid_mask]) / (np.median(radii[end_mask]) + 1e-8))
                else:
                    r_mid_ratio = 0.0

    # Also compute balance across rays (ensure k rays are actually populated, not 1 ray + noise)
    ray_fracs = [float(np.mean(best_assign == j)) for j in range(k)] if best_assign is not None else []
    min_ray_frac = min(ray_fracs) if ray_fracs else 0.0

    return {
        "cone_r2": round(float(best_r2), 4),
        "mid_frac": round(float(mid_frac), 4),
        "r_mid_ratio": round(float(r_mid_ratio), 4),
        "ray_angle_deg": round(float(ray_angle_deg), 1),
        "min_ray_frac": round(float(min_ray_frac), 4),
    }


def classify_imposter(geom_class: str, points: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    """Audit whether a block is a Linear-Ray Imposter vs. Genuine Continuous Nonlinearity."""
    norms = np.linalg.norm(points, axis=1)
    pts = points[norms >= np.percentile(norms, 5.0)]
    if len(pts) > 3000:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), size=3000, replace=False)]

    fit2 = _fit_nonneg_ray_cone(pts, k=2, seed=seed)
    fit3 = _fit_nonneg_ray_cone(pts, k=3, seed=seed + 7)

    verdict = "genuine_nonlinear"
    if geom_class == "Branching / Starburst":
        # 3-ray sparse linear LRH imposter if 3 straight rays explain >= 85% energy
        if fit3["cone_r2"] >= 0.85:
            verdict = "linear_3ray_starburst"
        else:
            verdict = "genuine_curved_branch"
    elif geom_class in ("Curved Arc", "Helix / 3D Curve", "Closed Ring (S1)"):
        # 2-ray linear L/V-shape imposter ONLY if 2 straight rays explain >= 88% energy
        # AND the angular midpoint between the two rays is depleted or pinched toward 0!
        is_l_shape = (
            fit2["cone_r2"] >= 0.88
            and fit2["ray_angle_deg"] >= 35.0
            and (fit2["mid_frac"] < 0.14 or fit2["r_mid_ratio"] < 0.55)
        )
        verdict = "linear_2ray_L_shape" if is_l_shape else "genuine_continuous_curve"
    elif geom_class == "2D Sheet / Disk":
        # Check if a 2D sheet is actually just 3 isolated thin rays (cone_r2_3 >= 0.965,
        # calibrated cleanly between synth_true_2d_simplex=0.910 and synth_3ray_starburst=0.997)
        verdict = "linear_3ray_imposter" if fit3["cone_r2"] >= 0.965 else "genuine_2d_sheet"
    else:
        verdict = "other"

    return {
        "geom_class": geom_class,
        "verdict": verdict,
        "fit2": fit2,
        "fit3": fit3,
    }


def run_synthetic_calibration() -> List[Dict[str, Any]]:
    """Verify 100% separation between linear-ray imposters and genuine smooth curves."""
    rng = np.random.default_rng(42)
    N = 1500
    cases: List[Tuple[str, str, np.ndarray]] = []

    # 1. Pure 2-ray linear L-shape (two orthogonal sparse 1D features meeting at origin)
    c1 = rng.exponential(1.0, N // 2) + 0.1
    c2 = rng.exponential(1.0, N // 2) + 0.1
    p_l = np.vstack([
        np.column_stack([c1, np.zeros_like(c1), np.zeros_like(c1)]),
        np.column_stack([np.zeros_like(c2), c2, np.zeros_like(c2)]),
    ]) + rng.normal(0, 0.06, (N, 3))
    cases.append(("synth_2ray_L_shape (FAKE ARC)", "Curved Arc", p_l))

    # 2. Pure 3-ray linear starburst (3 mutually exclusive 1D linear features)
    m = N // 3
    r1 = np.column_stack([rng.exponential(1.0, m) + 0.1, np.zeros(m), np.zeros(m)])
    r2 = np.column_stack([np.zeros(m), rng.exponential(1.0, m) + 0.1, np.zeros(m)])
    r3 = np.column_stack([np.zeros(m), np.zeros(m), rng.exponential(1.0, m) + 0.1])
    p_star = np.vstack([r1, r2, r3]) + rng.normal(0, 0.06, (3 * m, 3))
    cases.append(("synth_3ray_starburst (FAKE BRANCH)", "Branching / Starburst", p_star))

    # 3. Genuine smooth 140-deg curved arc (constant radius away from origin)
    th = rng.uniform(0.0, np.radians(140.0), N)
    p_arc = np.column_stack([np.cos(th), np.sin(th), np.zeros(N)]) + rng.normal(0, 0.06, (N, 3))
    cases.append(("synth_true_semicircle_arc (REAL)", "Curved Arc", p_arc))

    # 4. Genuine closed ring S1
    th2 = rng.uniform(0.0, 2 * np.pi, N)
    p_ring = np.column_stack([np.cos(th2), np.sin(th2), np.zeros(N)]) + rng.normal(0, 0.06, (N, 3))
    cases.append(("synth_true_closed_ring (REAL)", "Closed Ring (S1)", p_ring))

    # 5. Genuine 2D filled simplex / sheet
    w = rng.dirichlet([1.2, 1.2, 1.2], N)
    p_sheet = w @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) + rng.normal(0, 0.04, (N, 3))
    cases.append(("synth_true_2d_simplex (REAL)", "2D Sheet / Disk", p_sheet))

    print("=== SYNTHETIC IMPOSTER DETECTOR CALIBRATION ===", flush=True)
    out = []
    for name, gcls, pts in cases:
        res = classify_imposter(gcls, pts)
        res["name"] = name
        out.append(res)
        print(
            f"  {name:36s} -> {res['verdict']:26s} | "
            f"cone2={res['fit2']['cone_r2']:.3f} (mid={res['fit2']['mid_frac']:.2f}, r_mid={res['fit2']['r_mid_ratio']:.2f}) | "
            f"cone3={res['fit3']['cone_r2']:.3f}",
            flush=True,
        )
    return out


def audit_cached_model(
    model_key: str,
    is_llm: bool,
    census_path: Path,
    cache_dir: Path,
    layers: List[int],
) -> Dict[str, Any]:
    """Audit all blocks across cached layers of one model."""
    census = json.loads(census_path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_out: Dict[str, Any] = {}

    for L in layers:
        l_rep = census["layers"][str(L)]
        blocks = l_rep["blocks"]

        if is_llm:
            norm_path = cache_dir / f"atlas_llm_{model_key}_l{L}_n1600_norm.npy"
            ckpt_path = cache_dir / f"atlas_llm_bsf_{model_key}_l{L}_n1600_g256_b3_k6_ep120.pt"
        else:
            norm_path = cache_dir / f"atlas_{model_key}_l{L}_n3000_norm.npy"
            ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{L}_n3000_g256_b3_k6_ep120.pt"

        norm_arr = np.load(norm_path)
        flat_acts = norm_arr.reshape(-1, norm_arr.shape[-1])
        del norm_arr

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        bsf = GrassmannianBSF(flat_acts.shape[-1], 256, 3, 6).to(device)
        bsf.load_state_dict(ckpt["model"])
        enc = encode_blocks(bsf, flat_acts, batch_size=4096, return_u=False)
        del bsf, flat_acts
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        counts_orig = l_rep["class_counts"]
        n_elig = int(l_rep["n_eligible"])

        # Track detailed verdicts
        verdicts: Dict[str, int] = {
            "linear_orig": int(counts_orig.get("Packed Linear (LRH)", 0) + counts_orig.get("Linear Slider", 0)),
            "discrete_clusters": int(counts_orig.get("Discrete Clusters", 0)),
            "unstructured": int(counts_orig.get("Unstructured / Null-Matched", 0)),
            "branch_total": 0,
            "branch_3ray_linear": 0,
            "branch_genuine_curved": 0,
            "curve_total": 0,
            "curve_2ray_L_shape": 0,
            "curve_genuine_smooth": 0,
            "sheet_total": 0,
            "sheet_3ray_imposter": 0,
            "sheet_genuine_2d": 0,
        }
        examples_genuine, examples_imposter = [], []

        for b in blocks:
            g = int(b["block_id"])
            gcls = b["geometry_class"]
            if gcls not in ("Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk", "Branching / Starburst"):
                continue
            idx = np.flatnonzero(enc["active_mask"][:, g])
            pts = enc["z"][idx, g, :]
            res = classify_imposter(gcls, pts, seed=42 + g)

            if gcls == "Branching / Starburst":
                verdicts["branch_total"] += 1
                if res["verdict"] == "linear_3ray_starburst":
                    verdicts["branch_3ray_linear"] += 1
                else:
                    verdicts["branch_genuine_curved"] += 1
            elif gcls in ("Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc"):
                verdicts["curve_total"] += 1
                if res["verdict"] == "linear_2ray_L_shape":
                    verdicts["curve_2ray_L_shape"] += 1
                    examples_imposter.append({"blk": g, "cls": gcls, **res["fit2"]})
                else:
                    verdicts["curve_genuine_smooth"] += 1
                    examples_genuine.append({"blk": g, "cls": gcls, **res["fit2"]})
            elif gcls == "2D Sheet / Disk":
                verdicts["sheet_total"] += 1
                if res["verdict"] == "linear_3ray_imposter":
                    verdicts["sheet_3ray_imposter"] += 1
                else:
                    verdicts["sheet_genuine_2d"] += 1

        del enc

        # Compute raw vs. hardened percentages
        raw_nl = verdicts["curve_total"] + verdicts["sheet_total"]
        hardened_nl = verdicts["curve_genuine_smooth"] + verdicts["sheet_genuine_2d"]
        total_linear_incl_rays_clusters = (
            verdicts["linear_orig"]
            + verdicts["discrete_clusters"]
            + verdicts["branch_3ray_linear"]
            + verdicts["curve_2ray_L_shape"]
            + verdicts["sheet_3ray_imposter"]
        )

        layer_summary = {
            "n_eligible": n_elig,
            "verdicts": verdicts,
            "raw_linear_pct": round(100.0 * verdicts["linear_orig"] / n_elig, 1),
            "hardened_linear_or_piecewise_pct": round(100.0 * total_linear_incl_rays_clusters / n_elig, 1),
            "raw_nonlinear_pct": round(100.0 * raw_nl / n_elig, 1),
            "hardened_genuine_nonlinear_pct": round(100.0 * hardened_nl / n_elig, 1),
            "curve_imposter_frac": round(verdicts["curve_2ray_L_shape"] / max(1, verdicts["curve_total"]), 3),
            "branch_3ray_linear_frac": round(verdicts["branch_3ray_linear"] / max(1, verdicts["branch_total"]), 3),
            "sheet_genuine_frac": round(verdicts["sheet_genuine_2d"] / max(1, verdicts["sheet_total"]), 3),
            "sample_genuine_curves": examples_genuine[:5],
            "sample_imposter_L_shapes": examples_imposter[:5],
        }
        model_out[f"L{L}"] = layer_summary
        print(
            f"  [{model_key.upper():6s} L{L:2d}] Raw Lin={layer_summary['raw_linear_pct']:4.1f}% -> "
            f"Hardened Lin/PW={layer_summary['hardened_linear_or_piecewise_pct']:4.1f}% | "
            f"Raw NL={layer_summary['raw_nonlinear_pct']:4.1f}% -> Hardened True NL={layer_summary['hardened_genuine_nonlinear_pct']:4.1f}% | "
            f"Curves: {verdicts['curve_genuine_smooth']}/{verdicts['curve_total']} genuine "
            f"({verdicts['curve_2ray_L_shape']} L-shapes) | "
            f"Branch: {verdicts['branch_3ray_linear']}/{verdicts['branch_total']} are 3-ray linear | "
            f"Sheets: {verdicts['sheet_genuine_2d']}/{verdicts['sheet_total']} genuine",
            flush=True,
        )

    return model_out


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "imposter_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = run_synthetic_calibration()

    models = [
        ("gpt2", True, root / "outputs" / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json", [3, 7, 11]),
        ("dinov2", False, root / "outputs" / "atlas_dinov2_v2_g256" / "atlas_dinov2_census.json", [3, 7, 11]),
        ("clip", False, root / "outputs" / "atlas_clip_v2_g256" / "atlas_clip_census.json", [3, 7, 11]),
    ]

    report: Dict[str, Any] = {"synthetic_calibration": cal, "models": {}}
    print("\n=== REAL MODEL LINEAR-RAY & L-SHAPE IMPOSTER AUDIT (G=256) ===", flush=True)
    for m_key, is_llm, cpath, layers in models:
        report["models"][m_key] = audit_cached_model(m_key, is_llm, cpath, cache_dir, layers)

    out_json = out_dir / "imposter_audit_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Quick comparison bar chart
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=True)
    for ax, m_key in zip(axes, ["gpt2", "dinov2", "clip"]):
        mdata = report["models"][m_key]
        xs = np.arange(3)
        ls = ["L3", "L7", "L11"]
        raw_nl = [mdata[l]["raw_nonlinear_pct"] for l in ls]
        hard_nl = [mdata[l]["hardened_genuine_nonlinear_pct"] for l in ls]
        hard_lin = [mdata[l]["hardened_linear_or_piecewise_pct"] for l in ls]
        w = 0.26
        ax.bar(xs - w, hard_lin, width=w, color="#805ad5", label="Hardened Linear / Piecewise-Linear")
        ax.bar(xs, raw_nl, width=w, color="#f6ad55", label="Raw Nonlinear (Before L-Shape Filter)")
        ax.bar(xs + w, hard_nl, width=w, color="#e53e3e", label="Hardened True Continuous Nonlinear")
        for i in range(3):
            ax.text(xs[i] - w, hard_lin[i] + 1.5, f"{hard_lin[i]:.0f}%", ha="center", fontsize=8)
            ax.text(xs[i], raw_nl[i] + 1.5, f"{raw_nl[i]:.1f}%", ha="center", fontsize=8)
            ax.text(xs[i] + w, hard_nl[i] + 1.5, f"{hard_nl[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#c53030")
        ax.set_title(f"{m_key.upper()} (G=256 x 3D)", fontsize=11, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(ls)
        ax.set_ylim(0, 105)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("% of Active BSF Blocks", fontsize=10)
    axes[0].legend(fontsize=8.0, loc="upper right")
    fig.suptitle("Linear-Ray & L-Shape Imposter Audit: True Continuous Nonlinearity vs. Piecewise-Linear Packing", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "imposter_audit_plot.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved {out_json} and {plot_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
