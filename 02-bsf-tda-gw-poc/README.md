# 02 — De-superposed TDA + Restricted Optimal Transport (BSF + PH + GW)

A clean, readable Phase 1 mechanistic interpretability proof-of-concept testing whether:

1. **Unmixing superposed manifolds (BSF):** A 3D Grassmannian Block-Sparse Featurizer (`GrassmannianBSF`) can separate overlapping low-dimensional concept manifolds into orthonormal 3D subspaces ($D_g D_g^T = I_3$).
2. **Automated loop detection (PH + Radial-Shell Null):** Persistent Homology (`ripser`) calibrated against a covariance-matched radial-shell null can separate genuine cyclic $S^1$ manifolds from open arcs, 1D intervals, discrete clusters, and Block Top-K annulus artifacts.
3. **Unpaired geometric alignment (GW):** Multi-start Euclidean and geodesic Gromov-Wasserstein optimal transport (`POT`) can match topologically equivalent manifolds without paired samples.

See **[notes.md](notes.md)** for a plain-English walkthrough of the math, every file, full Phase 1A & 1B results, and our diagnostic findings on DINOv2 Layer 8.

## Project Layout

```text
02-bsf-tda-gw-poc/
├── run_poc.py          # End-to-end Phase 1A + Phase 1B runner
├── notes.md            # Beginner-friendly walkthrough + Phase 1A/1B findings
├── requirements.txt    # Python dependencies
├── src/
│   ├── toy_check.py    # Phase 1A: Pure-math sanity check (6 superposed 3D manifolds)
│   ├── synth_data.py   # Phase 1B Step 1: 1,000 synthetic RGB stimuli + 16x16 fg_mask
│   ├── extract_acts.py # Phase 1B Step 2: Frozen DINOv2-base layer 8 sharded caching
│   ├── bsf_train.py    # Phase 1B Step 3: Local GrassmannianBSF + polar retraction
│   ├── tda_filter.py   # Phase 1B Step 4: Outlier trim, FPS, Ripser PH, radial-shell null, probes
│   ├── gw_eval.py      # Phase 1B Step 5: Multi-start Euclidean + geodesic GW & circular align
│   └── diagnose_1b.py  # Deep diagnostic script for DINOv2 variance, splitting, & image-mean hue
└── outputs/
    ├── gate1a_toy_report.json
    ├── gate1a_toy_clouds.png
    ├── phase1b_sample_stimuli.png
    ├── gate1b_dinov2_leaderboard.json
    ├── gate1b_top_blocks_3d.png
    ├── gate1b_gw_matrix.json
    ├── gate1b_gw_coupling.png
    ├── gate1b_diagnostic_hue_and_top.png
    └── cache/          # Cached DINOv2 shards, norm_stats.npz, and BSF checkpoints
```

## Quick Start

```powershell
# Activate the local virtual environment
.\.venv\Scripts\Activate.ps1

# Run only Phase 1A (30-second math gate)
python run_poc.py --phase1a-only

# Run Phase 1A + Phase 1B end-to-end
python run_poc.py

# Run Phase 1B diagnostic breakdown (on cached activations & BSF checkpoint)
python -m src.diagnose_1b
```

## Phase 1 Summary

- **Phase 1A (Pure Math Gate): PASSED** — Exact 1-to-1 recovery of all 6 manifolds (`capture = 0.983–0.995`, $R^2 = 0.964$). `circle_sym` ($Z_{H_1} = 25.17$) and `circle_warp` ($Z_{H_1} = 18.26$) rank #1 and #2; `disk_2d` ($Z_{H_1} = 0.69$), `line_1d` ($0.30$), `blobs_4` ($-2.90$), and `arc_open` ($-14.40$) are cleanly rejected. Unpaired Geodesic GW matches `circle_sym` $\leftrightarrow$ `circle_warp` at `0.0108` with circular coherence $R_{\text{circ}} = 0.982$ (7×–26× below controls).
- **Phase 1B (DINOv2-base Layer 8): NEEDS INSPECTION (Diagnostic Findings Logged)** — BSF reached $R^2 = 0.765$ with 0/192 dead blocks and **unsupervisedly isolated a pure global Hue subspace (Block 36, firing on 75.4% of foreground patches)**. Diagnostics revealed *two specific mechanisms*:
  1. **Patch-level Hue is a filled 2D HSV disk** (boundary patches pull inward toward gray; `polar_rad R^2 = 0.477`), which immediately snaps into a sharp **$S^1$ color wheel ($Z_{H_1} = +18.19$, Hue $R^2 = 0.867$)** when averaged per image.
  2. **Layer-8 Orientation suffers feature splitting by shape & frequency** across 8+ narrow-arc blocks (`0.7%–2.9%` of patches each), preventing a single closed orientation loop at Layer 8.
