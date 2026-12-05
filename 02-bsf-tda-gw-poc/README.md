# Blind Geometric Atlas — Research Sprint (BSF + TDA + Opcodes + Manifold Circuits)

A mechanistic interpretability research sprint investigating **nonlinear geometric representations in Vision and Language Transformers** (`DINOv2-base`, `CLIP ViT-B/16`, `Supervised ViT-B/16`, `GPT-2 Small`), bridging:

1. **Unsupervised Manifold Discovery (`GrassmannianBSF` & `DynamicAdaptiveBSF`, `1D..6D`):** Orthonormal block-sparse featurizers with Polar SVD retraction and dynamic SVD rank-pruning (`src/bsf_train.py`, `src/adaptive_bsf.py`).
2. **Null-Calibrated Higher-Dim & Imposter-Hardened Scanning (`H_0 + H_1 + H_2` + `k`-Ray Cone Filter):** Separates genuine `2-Tori (T^2)`, `Hollow 2-Spheres (S^2)`, `Closed Rings (S^1)`, `Curved 2D/3D Surfaces`, and `Curved Arcs` from `2-ray L-shapes`, `k-ray linear starbursts`, `Packed Multi-Linear (LRH)`, and radial-shell null artifacts (`src/geom_scanner.py`, `src/unified_scanner.py`).
3. **Weight-Level Opcodes & Coordinated Neuron Cliques:** Proves downstream Pre-LN-folded MLP weights (`18×–101×` random, `Z = 13–105`) and Attention QK matrices (`4.1×–9.6×` null, `Z = 12–34`) actively read curved manifolds via **Local Spotlights**, **Two-Tip U-Cuts**, **C-Cut Ramps**, **Geometric AND-Gates**, **QK Similarity Matchers**, and **Rotation Lookups**, organized into causally sufficient neuron cliques (`1.3%–5.2%` of MLP neurons recovering up to `R² = 0.921`).
4. **Manifold-Aware Circuits, Chart Compilation & Residual Peeling:** Typed bidirectional charts (`src/chart_compiler.py`), tangent-space Jacobian circuits, **Geodesic vs. Euclidean EAP-IG**, and **Iterative Residual Peeling** with anti-ghost joint refinement and unpeeled causal guardrails.

See **[docs/GRAND_VISION.md](docs/GRAND_VISION.md)** for the consolidated 5-stage Geometric Neural Decompilation vision & weight-accounting framework, **[docs/CLEAN_REWRITE_ARCHITECTURE.md](docs/CLEAN_REWRITE_ARCHITECTURE.md)** for the clean from-scratch pipeline blueprint, **[docs/RESEARCH_GRAPH.md](docs/RESEARCH_GRAPH.md)** for the living macro-block dependency graph, **[docs/EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md)** for the Sprints 1–9 capstone synthesis, **[notes.md](notes.md)** for the chronological lab notebook (Sections 1–26), and **[docs/RESEARCH_ROADMAP.md](docs/RESEARCH_ROADMAP.md)** for the full theoretical roadmap.

---

## Research-Sprint Directory Layout

```text
02-bsf-tda-gw-poc/
├── run_atlas.py              # Fixed-rank (3D) Blind Vision Geometric Atlas CLI
├── run_llm_atlas.py          # Fixed-rank (3D) Blind Language Geometric Atlas CLI
├── run_unified_atlas.py      # Master v3 CLI: Overcomplete + Adaptive 1D..6D + H_2 + Imposter + --strip-registers
├── README.md                 # Executive overview & quickstart
├── notes.md                  # Full chronological lab notebook (Sections 1–26)
├── requirements.txt          # Python dependencies
├── docs/
│   ├── GRAND_VISION.md       # Consolidated 5-stage Geometric Neural Decompilation & weight-accounting vision
│   ├── PERIODIC_TABLE_AND_HYPOTHESES.md # First-principles Periodic Table of 8 geometries & frontier hypotheses
│   ├── CLEAN_REWRITE_ARCHITECTURE.md # Clean from-scratch Core Engine + 19 extension probes diagram
│   ├── RESEARCH_GRAPH.md     # Living macro-block dependency graph, motivations & sub-questions
│   ├── EXECUTIVE_SUMMARY.md  # Full research synthesis, key findings & forensic caveats
│   └── RESEARCH_ROADMAP.md   # Theoretical roadmap (Opcodes, Cliques, Geodesic Circuits, Peeling)
├── notebooks/
│   └── colab_stage3.ipynb    # Turnkey Colab Pro launcher (COCO val2017, FineWeb-Edu, G=512-1024, SD-VAE)
├── src/                      # Core reusable library (11 modules)
│   ├── bsf_train.py          # GrassmannianBSF with exact Polar SVD retraction
│   ├── adaptive_bsf.py       # Dynamic SVD Rank-Pruning Adaptive-Rank BSF (1D..6D)
│   ├── tda_filter.py         # FPS preprocessing & covariance-matched radial-shell null
│   ├── geom_scanner.py       # 9-class calibrated 3D geometric + directional negentropy scanner
│   ├── unified_scanner.py    # 1D..6D H_0+H_1+H_2 + generalized k-ray imposter scanner (multicore)
│   ├── chart_compiler.py     # Bidirectional CircleChart / CurveChart / SheetChart + geodesic steering
│   ├── gw_eval.py            # Multi-start Euclidean & geodesic Gromov-Wasserstein alignment
│   ├── natural_data.py       # Swap-ready dataset loader ('imagenette' or 'folder:<path>')
│   ├── calib_atlas.py        # Synthetic ground-truth manifold generator
│   └── verify_system.py      # 6-check automated regression & math verification suite
├── experiments/
│   ├── mechanisms/           # Sprint 2–8 core mechanism, universality, circuits, transcoder & gauge probes
│   │   ├── opcode_audit.py             # Pre-LN MLP weights, multiplexing, 1D tuning curves, QK M_g scan
│   │   ├── opcode_zoo_population.py    # Full 768-block population weight-opcode census (DINOv2/CLIP/GPT-2)
│   │   ├── dinov2_l8_l9_shock.py       # DINOv2 L8->L9 shock forensics (Darcet register-outlier catch)
│   │   ├── cross_model_gw_alignment.py # DINOv2<->CLIP<->ViT-Sup universality + blind unpaired geodesic GW
│   │   ├── manifold_birth_and_opcodes.py # Residual decomposition (Attn vs MLP) & "Impossible in 1 Block" test
│   │   ├── other_side_and_multi_shape.py # Dual-shape neuron cuts & emergent L->L+1 complexity audit
│   │   ├── global_manifold_circuits.py # Global SO(2) manifold circuits vs. shattered 1D SAE graphs
│   │   ├── closed_loop_bootstrap.py    # Closed-loop geometric hole completion & sleeping neuron wake-up
│   │   ├── coupled_layer_transcoder.py # Coupled L->L+1 3D Geometric Transcoder vs. 1D SAE Transcoder
│   │   ├── hybrid_transcoder_benchmark.py # Capacity-matched Hybrid 1D+3D Geometric Transcoder benchmark
│   │   ├── gw_cross_model_porting.py   # Behavior-calibrated DINOv2->CLIP Geodesic GW causal steering porting
│   │   ├── mixed_rank_zoo_test.py      # End-to-end Mixed-Rank BSF (RMS + Group-Lasso) on 1D/2D/4D/6D zoo
│   │   ├── population_erasure_and_autointerp.py # 50-block erasure benchmark & output trajectory auto-interp
│   │   ├── sheet_gauge_resolution.py   # Rotational gauge breaking & Manifold-ICA on visual 2D sheets
│   │   ├── ov_opcodes.py           # Pre-LN Attention OV opcodes & variance-preserving averaging
│   │   ├── neuron_cliques.py       # Goodfire-style modularity cliques + necessity & sufficiency
│   │   ├── geodesic_eap_ig.py      # Geodesic vs. Euclidean straight-chord EAP-IG faithfulness
│   │   ├── residual_peeling.py     # Pass-2 residual peeling + anti-ghost joint refine + unpeeled causal
│   │   ├── active_dark_matter.py   # Weight-driven QK key, AND-gate partner, & W_U output radar
│   │   ├── llm_prompt_funnel.py    # 2-Stage LLM counterfactual prompt funnel (cycles, horseshoe, Blk 158)
│   │   ├── downstream_lrh_apps.py  # Geodesic steering, manifold-union OOD AUROC, & nonlinear erasure
│   │   └── manifold_circuits.py    # Tangent-space pushforward Jacobian circuit tracer
│   ├── audits/               # Causal, semantic, multi-seed, & methodological hardening audits
│   │   ├── causal_isonorm_audit.py
│   │   ├── fastica_lrh_audit.py
│   │   ├── imposter_audit.py
│   │   ├── multiseed_stability_audit.py # 3-seed BSF stability, principal-axis lock & spare-axis split audit
│   │   ├── negative_controls.py
│   │   ├── rescore_and_audit.py
│   │   └── split_audit.py
│   └── sweeps/               # Depth, scaling, block-size, & higher-dim sweeps
│       ├── layer_sweep_12L.py
│       ├── dinov2_register_clean_12L.py # De-confounded 12-layer DINOv2 sweep (register-stripped <= 3x med)
│       ├── sensitivity_sweep.py
│       ├── higher_dim_probe.py
│       ├── compare_cross_modal.py
│       └── compare_models.py
├── viz/                      # Manifold feature visualization & natural-prior interpreters
│   ├── generative_manifold_viz.py  # Pretrained SD-VAE latent-space natural-image prior visualizer
│   ├── manifold_interpreter.py     # General YCbCr-MACO + Layer-L Mahalanobis interpreter
│   ├── manifold_viz_in_dist.py     # Real-photo counterfactual morph + MACO comparison
│   ├── manifold_viz_batch.py       # Color-decorrelated multi-scale Fourier gallery
│   └── manifold_viz_and_probes.py  # Initial Fourier viz + GPT-2 calendar circles & ablation
├── archive/phase1_poc/       # Early Phase 1A/1B proof-of-concept scripts
└── outputs/
    ├── atlases/              # 4-model censuses, unified v3 runs, depth tables, patch galleries
    ├── audits/               # Iso-norm causal, FastICA, imposter audit, negative controls
    ├── sweeps/               # All-12-layer sweep, sensitivity sweep, 6D higher-dim probe
    ├── mechanisms/           # Opcodes, neuron cliques, geodesic EAP-IG, peeling, charts, circuits
    ├── viz/                  # Manifold feature visualization galleries
    ├── archive_phase1/       # Early Phase 1A/1B artifacts
    └── cache/                # Gitignored: cached activations (.npy), datasets, checkpoints (.pt)
```

---

## Quick Start

```powershell
# Activate the local virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Run automated verification (6 core checks + 8-shape 6D/H2/imposter calibration)
python -m src.verify_system
python run_unified_atlas.py --calibrate

# 2. Run the Unified Overcomplete Adaptive-Rank Atlas v3 (1D..6D + H_2 + Imposter Filter)
python run_unified_atlas.py --modality vision --model dinov2 --layers 11 --n-groups 256 --max-rank 6 --tag v3_g256_r6
python run_unified_atlas.py --modality language --model gpt2 --layers 7 --n-groups 256 --max-rank 6 --tag v3_g256_r6

# 3. Run Sprint 2 Mechanism Experiments (Opcodes, Cliques, Geodesic EAP-IG, Residual Peeling)
python -m experiments.mechanisms.opcode_audit
python -m experiments.mechanisms.neuron_cliques
python -m experiments.mechanisms.geodesic_eap_ig
python -m experiments.mechanisms.residual_peeling
```
