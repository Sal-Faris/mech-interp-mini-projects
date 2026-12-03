# 02 — De-superposed TDA + Restricted Optimal Transport (BSF + PH + GW)

A clean, readable Phase 1 mechanistic interpretability proof-of-concept testing whether:

1. **Unmixing superposed manifolds (BSF):** A 3D Grassmannian Block-Sparse Featurizer (`GrassmannianBSF`) can separate overlapping low-dimensional concept manifolds into orthonormal 3D subspaces ($D_g D_g^T = I_3$).
2. **Automated loop detection (PH + Radial-Shell Null):** Persistent Homology (`ripser`) calibrated against a covariance-matched radial-shell null can separate genuine cyclic $S^1$ manifolds from open arcs, 1D intervals, discrete clusters, and Block Top-K annulus artifacts.
3. **Unpaired geometric alignment (GW):** Multi-start Euclidean and geodesic Gromov-Wasserstein optimal transport (`POT`) can match topologically equivalent manifolds without paired samples.

See **[notes.md](notes.md)** for a plain-English walkthrough of the math, every file, full Phase 1A & 1B results, and our diagnostic findings on DINOv2 Layer 8.

## Project Layout

```text
02-bsf-tda-gw-poc/
├── run_poc.py          # Phase 1: Toy math gate (1A) + Synthetic DINOv2 PoC (1B)
├── run_atlas.py        # Blind Natural-Image Geometric Atlas (DINOv2, CLIP, ViT-Sup, SigLIP)
├── run_llm_atlas.py    # Blind Natural-Language Geometric Atlas (GPT-2, Pythia-160M)
├── colab_stage3.ipynb  # Turnkey Colab Pro Stage 3 launcher (COCO val2017, FineWeb, G=512-1024, 12L)
├── notes.md            # Beginner-friendly walkthrough + all Phase 1, Stage 2, & Stress-Test findings
├── requirements.txt    # Python dependencies
├── src/
│   ├── toy_check.py    # Phase 1A: Pure-math sanity check (6 superposed 3D manifolds)
│   ├── synth_data.py   # Phase 1B Step 1: 1,000 synthetic RGB stimuli + 16x16 fg_mask
│   ├── extract_acts.py # Phase 1B Step 2: Frozen DINOv2-base layer 8 sharded caching
│   ├── bsf_train.py    # Phase 1B Step 3: Local GrassmannianBSF + polar retraction
│   ├── tda_filter.py   # Phase 1B Step 4: Outlier trim, FPS, Ripser PH, radial-shell null, probes
│   ├── gw_eval.py      # Phase 1B Step 5: Multi-start Euclidean + geodesic GW & circular align
│   ├── diagnose_1b.py  # Deep diagnostic script for DINOv2 variance, splitting, & image-mean hue
│   ├── geom_scanner.py # Calibrated 9-class geometric + directional non-Gaussianity (LRH) scanner
│   ├── calib_atlas.py  # Step 0 calibration benchmark verifying scanner on 10 known shapes
│   ├── natural_data.py # Swap-ready dataset loader ('imagenette' or 'folder:<path>')
│   ├── compare_models.py       # Head-to-head DINOv2 vs. CLIP periodic tables + cross-model GW
│   ├── compare_cross_modal.py  # 4-Model Cross-Modal Atlas comparison (DINOv2, CLIP, ViT-Sup, GPT-2)
│   ├── rescore_and_audit.py    # Fast re-scoring of cached checkpoints + L7 causal LRH vs. Null audit
│   ├── split_audit.py          # Sibling-block overlap (Omega_gh) & merged-manifold reassembly audit
│   ├── causal_isonorm_audit.py # Full-population iso-norm Curve-vs-Chord + CLIP/GPT-2 logit readouts
│   ├── fastica_lrh_audit.py    # 3-component FastICA semantic validation of Packed Linear (LRH) blocks
│   ├── negative_controls.py    # Random-input & untrained-model Layer 7 negative controls
│   ├── sensitivity_sweep.py    # Overcompleteness (G=512), block-size (b=2/3/4), & 3-seed sweep
│   ├── manifold_viz_and_probes.py # Fourier Manifold Feature Viz + GPT-2 calendar & task-loss ablation
│   ├── adaptive_bsf.py         # Dynamic SVD Rank-Pruning Adaptive-Rank BSF (b_g in {1, 2, 3})
│   ├── chart_compiler.py       # Typed bidirectional chart compiler (S1/Curve/Sheet) & geodesic steering
│   ├── manifold_circuits.py    # Tangent-space pushforward Jacobian manifold-to-manifold circuit tracer
│   └── verify_system.py        # Fast 6-check automated sanity/regression verification suite
└── outputs/
    ├── gate1a_toy_report.json
    ├── gate1a_toy_clouds.png
    ├── phase1b_sample_stimuli.png
    ├── gate1b_dinov2_leaderboard.json
    ├── gate1b_top_blocks_3d.png
    ├── gate1b_gw_matrix.json
    ├── gate1b_gw_coupling.png
    ├── gate1b_diagnostic_hue_and_top.png
    ├── step0_scanner_calibration.json / .png
    ├── atlas_dinov2_v2_g256/  # DINOv2 9-class census, depth chart, & patch galleries
    ├── atlas_clip_v2_g256/    # CLIP 9-class census, depth chart, & patch galleries
    ├── atlas_vit_sup_v2_g256/ # Supervised ViT-B/16 census, depth chart, & patch galleries
    ├── atlas_gpt2_v2_g256/    # GPT-2 Small census, depth chart, & token-context galleries
    ├── dinov2_vs_clip_comparison.png
    ├── dinov2_vs_clip_gw_report.json
    ├── cross_modal_4model_atlas.png
    ├── cross_modal_summary.json
    ├── packed_linear_audit.json
    ├── split_audit_report.json
    └── cache/          # Ignored by git: cached activations (.npy) & BSF checkpoints (.pt)
```

## Quick Start

```powershell
# Activate the local virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Run the fast automated system verification suite (5 checks, ~25s)
python -m src.verify_system

# 2. Run Phase 1A (30-second math gate) or full Phase 1A + 1B
python run_poc.py --phase1a-only
python run_poc.py

# 3. Run the Blind Natural-Image & Language Geometric Atlases (resumable per layer!)
python run_atlas.py --model dinov2  --n-images 3000 --n-groups 256 --l0 6 --tag v2_g256
python run_atlas.py --model clip    --n-images 3000 --n-groups 256 --l0 6 --tag v2_g256
python run_atlas.py --model vit_sup --n-images 3000 --n-groups 256 --l0 6 --tag v2_g256
python run_llm_atlas.py --model gpt2 --n-sequences 1600 --n-groups 256 --l0 6 --tag v2_g256

# 4. Run cross-modal comparison, Packed Linear causal audit, & split-reassembly audit
python -m src.compare_cross_modal
python -m src.compare_models
python -m src.rescore_and_audit
python -m src.split_audit

# 5. Swap-ready scaling examples (any folder, all layers, dense patches, SigLIP)
python run_atlas.py --model dinov2 --dataset folder:D:\datasets\imagenet\val --layers 1 2 3 4 5 6 7 8 9 10 11 --n-images 10000 --all-patches --tag imagenet_full
python run_atlas.py --model siglip --n-images 3000 --n-groups 256 --l0 6 --tag v2_g256
```

## Phase 1 Summary

- **Phase 1A (Pure Math Gate): PASSED** — Exact 1-to-1 recovery of all 6 manifolds (`capture = 0.983–0.995`, $R^2 = 0.964$). `circle_sym` ($Z_{H_1} = 25.17$) and `circle_warp` ($Z_{H_1} = 18.26$) rank #1 and #2; `disk_2d` ($Z_{H_1} = 0.69$), `line_1d` ($0.30$), `blobs_4` ($-2.90$), and `arc_open` ($-14.40$) are cleanly rejected. Unpaired Geodesic GW matches `circle_sym` $\leftrightarrow$ `circle_warp` at `0.0108` with circular coherence $R_{\text{circ}} = 0.982$ (7×–26× below controls).
- **Phase 1B (DINOv2-base Layer 8): NEEDS INSPECTION (Diagnostic Findings Logged)** — BSF reached $R^2 = 0.765$ with 0/192 dead blocks and **unsupervisedly isolated a pure global Hue subspace (Block 36, firing on 75.4% of foreground patches)**. Diagnostics revealed *two specific mechanisms*:
  1. **Patch-level Hue is a filled 2D HSV disk** (boundary patches pull inward toward gray; `polar_rad R^2 = 0.477`), which immediately snaps into a sharp **$S^1$ color wheel ($Z_{H_1} = +18.19$, Hue $R^2 = 0.867$)** when averaged per image.
  2. **Layer-8 Orientation suffers feature splitting by shape & frequency** across 8+ narrow-arc blocks (`0.7%–2.9%` of patches each), preventing a single closed orientation loop at Layer 8.
