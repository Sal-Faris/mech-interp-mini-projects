# Blind Geometric Atlas — Research Dependency Graph & Motivation Map

A living map of the **macro research blocks**, **why each jump follows the previous one**, and the **smaller research questions investigated inside each block** (`[DONE]`, `[PARTIAL]`, `[NEXT]`).

---

## 1. High-Level Dependency Graph (Macro Blocks & Jump Motivations)

```mermaid
flowchart TD
    B0["Block 0: Core Problem<br/>Linear Representation Hypothesis (LRH)<br/>vs. Nonlinear Geometry"]
    B1["Block 1: Unsupervised Shape Discovery<br/>(BSF + Null-Calibrated TDA + Imposter Filter)<br/>[DONE locally | SCALE NEXT]"]
    B2["Block 2: Shape Interpretation &<br/>Cross-Model Universality<br/>(Visualizers, Prompt Funnel, Blind GW, Auto-Interp)<br/>[DONE locally]"]
    B3["Block 3: Weight-Level Opcodes,<br/>Cliques & Manifold Birth<br/>(Do Neurons/Attn Actively Use Shapes?)<br/>[DONE on 74+768 blks]"]
    B4["Block 4: Manifold-Aware Global Circuits<br/>(Global SO(2) Ops, Hybrid 1D+3D Transcoder, Geodesic IG)<br/>[DONE locally]"]
    B5["Block 5: Manifold-Aware SAE<br/>('Hybrid Sparse Atlas', Mixed-Rank RMS, Sheet Gauge)<br/>[DONE locally]"]
    B6["Block 6: Active Dark-Matter Exploration<br/>& Iterative Residual Peeling<br/>[DONE locally]"]
    B7["Block 7: Downstream LRH Applications<br/>(50-Blk Erasure, Steering, OOD, GW Policy Porting)<br/>[DONE locally]"]

    B0 -->|"Motivation: 1D SAEs force straight lines;<br/>need a rigid blind microscope"| B1

    B1 -->|"Motivation: Once shapes are found,<br/>what concepts do they mean & are they universal?"| B2
    B1 -->|"Motivation: Kill 'passive Diaconis byproduct'<br/>objection — prove weights read & build shapes"| B3
    B1 -->|"Motivation: Pass-1 BSF leaves ~40% residual<br/>& static corpora miss rare concepts"| B6
    B1 -->|"Motivation: Fixed 3D blocks waste slots on 1D<br/>rays & miss 4D tori; need invertible coords"| B5

    B3 -->|"Motivation: Single neurons are multiplexed;<br/>do teams + typed ops collapse circuit complexity?"| B4
    B5 -->|"Motivation: Intrinsic coords & charts enable<br/>geodesic paths, typed edges & clean edits"| B4
    B5 -->|"Motivation: Invertible charts unlock steering,<br/>OOD distance & on-manifold erasure"| B7

    B2 -->|"Motivation: Blind GW + light anchoring<br/>could port steering/erasure across models"| B7
    B4 -->|"Motivation: Circuit edges reveal missing keys<br/>& partners to bootstrap new data"| B6
```

---

## 2. Detailed Breakdown: Macro Blocks, Jump Motivations & Sub-Question Compartments

### Block 1 — Unsupervised Shape Discovery & Methodological Hardening
* **Core Motivation:** Standard 1D SAEs assume all features are 1D straight rays. To test whether transformers actually contain continuous nonlinear manifolds without hand-picking concepts, we need a **rigid orthonormal** block discoverer (`GrassmannianBSF`) that cannot bend lines into fake curves, paired with null-calibrated topology.
* **Sub-Question Compartments:**
  1. `[DONE]` **Rigid 3D discovery & hollow-shell null calibration:** Fixed Top-K hollow-origin false positives (`10/10` synthetic calibration) — [src/bsf_train.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/src/bsf_train.py), [src/tda_filter.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/src/tda_filter.py), [src/geom_scanner.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/src/geom_scanner.py).
  2. `[DONE]` **Cross-modal 4-architecture & 12-layer census:** DINOv2, CLIP, ViT-Sup, GPT-2 + negative controls (white noise, random tokens, untrained models) — [experiments/sweeps/layer_sweep_12L.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/sweeps/layer_sweep_12L.py), [experiments/audits/negative_controls.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/audits/negative_controls.py).
  3. `[DONE]` **Linear-ray & L-shape imposter audit:** Caught `94%–100%` starbursts and `80%` of CLIP L11 raw arcs as linear ray collisions; hardened true nonlinear = `7%–18%` (complete) / `~22%` (overcomplete) — [experiments/audits/imposter_audit.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/audits/imposter_audit.py).
  4. `[DONE]` **DINOv2 register-outlier forensic catch & clean 12L sweep:** Caught `2.9%` Darcet register tokens (`49×` norm, `98%` energy at L9–L11), built `--strip-registers`, and unmasked the true M-shaped visual curve (early 1D curves → late 2D sheets) — [experiments/mechanisms/dinov2_l8_l9_shock.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/dinov2_l8_l9_shock.py), [experiments/sweeps/dinov2_register_clean_12L.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/sweeps/dinov2_register_clean_12L.py).
  5. `[DONE]` **Higher-dim (`1D..6D` + $H_2$) & overcomplete scanner:** `8/8` synthetic calibration (`T^2, S^2, S^1`, L-shape, 4-ray starburst) — [src/unified_scanner.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/src/unified_scanner.py), [run_unified_atlas.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/run_unified_atlas.py).
  6. `[DONE]` **Multi-seed stability & subspace identifiability audit (`3 seeds × 3 models`):** Macro censuses are tightly reproducible (`R² std ≤ 0.008`, `Lin std ≤ 2.0%`), Hungarian 1-to-1 dictionary match hits `4.4×–5.4×` random (`0.449–0.551`), and headline principal axes lock at `cos(θ₁) = 0.73–0.98`, while honestly exposing fixed-3D spare-axis splitting (`7%–20%` standalone twin preservation) that motivates Hybrid `1D` + Mixed-Rank — [experiments/audits/multiseed_stability_audit.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/audits/multiseed_stability_audit.py).
  7. `[NEXT]` **Publication-scale sweep (Colab Pro):** `G=512–1024` on COCO `val2017` + FineWeb-Edu + SigLIP + Gemma 2 2B + SD-VAE viz — [notebooks/colab_stage3.ipynb](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/notebooks/colab_stage3.ipynb).

---

### Block 2 — Shape Interpretation & Cross-Model Universality
* **Jump Motivation (from Block 1):** Finding a curved 3D point cloud means nothing unless we know **what human concept** varies along it, rule out dataset shortcuts, and test whether the shape is a universal feature of the data or a quirk of one training run.
* **Sub-Question Compartments:**
  1. `[DONE]` **In-distribution vision feature visualization:** YCbCr-MACO + Layer-$L$ Mahalanobis prior & SD-VAE latent prior — [viz/manifold_interpreter.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/viz/manifold_interpreter.py), [viz/generative_manifold_viz.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/viz/generative_manifold_viz.py).
  2. `[DONE]` **2-Stage LLM counterfactual prompt funnel:** Filling sparse WikiText spokes into clean Weekdays (`R_circ=0.991`), Months (`0.990`), and Counting `1..12` horseshoe (`ρ=0.972`) — [experiments/mechanisms/llm_prompt_funnel.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/llm_prompt_funnel.py).
  3. `[DONE]` **Cross-model universality & blind unpaired Geodesic GW:** `DINOv2 ↔ CLIP ↔ ViT-Sup` share universal L3 manifolds (`5×` rand), blind GW recovers patch ordering `9×–10.6×` with zero labels, while CLIP OCR Arc is objective-specific — [experiments/mechanisms/cross_model_gw_alignment.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/cross_model_gw_alignment.py).
  4. `[DONE]` **Output-side Trajectory Auto-Interp:** Causal TipA → Mid → TipB next-token logit sweeps across top 12 blind GPT-2 L7 curved blocks (`Blk 158`: infinitive verbs `prioritize/seek/obey` → negation `'t/NOT`, `mid+12.8`; `Blk 203`: `Corporation/Investors` → `altitude/level`) — [experiments/mechanisms/population_erasure_and_autointerp.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/population_erasure_and_autointerp.py).

---

### Block 3 — Weight-Level Opcodes, Neuron Cliques & Manifold Birth
* **Jump Motivation (from Block 1):** Even if curves exist in activations, a skeptic can argue they are passive Diaconis horseshoes (byproducts of LayerNorm + localized detectors) that downstream layers ignore. We must look directly at **frozen weights and causal interventions** to prove active computation.
* **Sub-Question Compartments:**
  1. `[DONE]` **Post-step iso-norm causal verification:** `96/105` (`91.4%`) curved blocks beat exact norm-matched off-manifold perturbations — [experiments/audits/causal_isonorm_audit.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/audits/causal_isonorm_audit.py).
  2. `[DONE]` **Pre-LN MLP cut taxonomy & QK scan (7 headlines + 768-block population census):** `~20×` median MLP alignment across all 74 L7 nonlinear blocks (`p < 10^-11`, peak `101×`); directly observed Spotlights, C-Cuts, Two-Tip U-Cuts (`GPT-2 n585`), Context AND-Gates, and QK similarity/rotation matrices — [experiments/mechanisms/opcode_audit.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/opcode_audit.py), [experiments/mechanisms/opcode_zoo_population.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/opcode_zoo_population.py).
  3. `[DONE]` **Attention OV variance-preserving averaging:** `7/7` manifolds keep 50/50 tip blends separable from mid-apex through frozen OV heads and downstream MLPs — [experiments/mechanisms/ov_opcodes.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/ov_opcodes.py).
  4. `[DONE]` **Coordinated neuron cliques:** `1.3%–3.5%` of MLP neurons pass strict held-out sufficiency (`R²` up to `0.921`) — [experiments/mechanisms/neuron_cliques.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/neuron_cliques.py).
  5. `[DONE]` **Manifold birth & "Impossible in 1 Block" rules:** Exact `0.00`-error residual decomposition proves MLPs drive `92.4%` of 1D curve bend (`p=1.6e-27`), Attention OV drives `~2×` (`5×` in CLIP) more 2D sheet bend (`p=0.022`), and `80%` are Read-Only/Bypass at `L+1` — [experiments/mechanisms/manifold_birth_and_opcodes.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/manifold_birth_and_opcodes.py).
  6. `[DONE]` **Multi-shape polysemanticity & "other side" audit:** Proved neurons cut multiple shapes differently (combinatorial AND `lift=4.9×` vs. polysemantic reuse `0.0–0.2×`) AND revealed the key open challenge: single-layer MLP outputs smear across `16–69` *independent* unsupervised L+1 blocks — [experiments/mechanisms/other_side_and_multi_shape.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/other_side_and_multi_shape.py).

---

### Block 4 — Manifold-Aware Global Circuits *(Current Top Priority!)*
* **Jump Motivation (from Blocks 3 & 5):** Individual neurons are polysemantic and independent per-layer dictionaries don't align 1-to-1. Does treating a manifold as **one typed node** with **typed geometric edge operators** (e.g., $b \times b$ rotation matrices gated by 1D linear context switches) *actually* collapse shattered prompt-specific 1D feature graphs into one reusable global rule?
* **Sub-Question Compartments:**
  1. `[DONE]` **Tangent-space Jacobian pushforward tracer:** Early prototype tracing subspace-to-subspace Jacobian gain across layers — [experiments/mechanisms/manifold_circuits.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/manifold_circuits.py).
  2. `[DONE]` **Geodesic vs. Euclidean EAP-IG:** Cuts deep 8-layer attribution error `62.9%` (`DINOv2 L3→L11`) and catches `13` intermediate spotlight neurons missed by straight chords on GPT-2 — [experiments/mechanisms/geodesic_eap_ig.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/geodesic_eap_ig.py).
  3. `[DONE]` **Global Hybrid Manifold Circuits vs. Shattered 1D Graphs:** 1D Top-K SAEs shatter Weekdays/Months/Numbers into `9–17` disjoint nodes (`cross-item Jaccard = 0.035–0.073`), whereas ONE global manifold node + ONE `SO(2)` rotation matrix (`+33.7°` vs exact `30°` clock step on Months!) generalizes to **held-out unseen months/days** (`R² = +0.535` vs `-0.677` identity), and causal 1D switch / 2D ring edits shift logits `+2.9` to `+5.6` (`0% → 50%` exact flips on Numbers!) — [experiments/mechanisms/global_manifold_circuits.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/global_manifold_circuits.py).
  4. `[DONE]` **Coupled & Hybrid `1D + 3D` Transcoders (`L → L+1`):** Coupling orthonormal `D_in → D_out` boosts single-block MLP capture `3.2×–6.6×` (`DINOv2: 2.0% → 9.0%/13.2%`, `CLIP: 6.1% → 19.3%/29.1%`, `GPT-2: 3.6% → 6.8%/13.5%`; near-orthogonal `In/Out` overlap `0.016–0.120`). True **Hybrid `1D + 3D` (`12` 1D + `2×3D` = `18` coords)** matches 1D SAE `R²` (`0.266` vs `0.268` GPT-2, `0.914` vs `0.915` CLIP, `+0.062` over all-3D on DINOv2) while keeping `12.9%–16.1%` high-curvature energy intact inside 3D opcode blocks (`med stretch = 1.48`) — [experiments/mechanisms/coupled_layer_transcoder.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/coupled_layer_transcoder.py), [experiments/mechanisms/hybrid_transcoder_benchmark.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/hybrid_transcoder_benchmark.py).

---

### Block 5 — Manifold-Aware SAE ("Hybrid Sparse Atlas" & Intrinsic Coordinates)
* **Jump Motivation (from Block 1):** Standard SAEs force 1D rays; fixed-3D BSF wastes dimensions on 1D lines and misses 4D tori. We want a unified sparse table of **typed subspaces + invertible intrinsic coordinate charts**.
* **Sub-Question Compartments:**
  1. `[DONE]` **Post-hoc SVD Adaptive-Rank BSF (`1D..6D`):** Auto-prunes blocks by variance while keeping `ortho_err < 1e-6` — [src/adaptive_bsf.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/src/adaptive_bsf.py).
  2. `[DONE]` **Offline Bidirectional Chart Compiler:** Compiles Rings (`CircleChart`), Arcs (`CurveChart`), and Sheets (`SheetChart`) into `encode / decode / tangent` (`R² = 0.90–1.00`) — [src/chart_compiler.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/src/chart_compiler.py).
  3. `[DONE]` **Gauge Freedom Resolution on 2D Sheets:** Language-aligned `CLIP L7` (`15` sheets) strongly breaks rotational symmetry (`med MLP weight aniso = 1.98×, Z=2.6`, `14/15` higher causal purity along resolved gauge axes vs `45°`-mixed, `p=4.9e-4`), whereas self-supervised `DINOv2 L7` stays more isotropic (`med Z=1.5`); unsupervised **Manifold-ICA** beats standard PCA on both (`15.7°/16.6°` vs `24.0°/25.0°`, random `22.5°`) — [experiments/mechanisms/sheet_gauge_resolution.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/sheet_gauge_resolution.py).
  4. `[DONE]` **End-to-End Mixed-Rank Training (RMS Gating + Group-Lasso):** Validated on a 128D Synthetic Superposed Zoo mixing 1D rays, 2D rings, 4D tori ($T^2$), and 6D helices ($T^3$): hits **perfect `1.00` F1 & exact rank recovery on EVERY 2D Ring (`2.0D`), 4D Torus (`4.0D`), and 6D Helix (`6.0D`)** (`R²=0.955` vs Fixed `b=3`'s `0.869 / 0.642` F1), while reproducing why tight `L0` packs 1D rays into `Packed Multi-Linear` blocks (`3.8D`) — [experiments/mechanisms/mixed_rank_zoo_test.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/mixed_rank_zoo_test.py).

---

### Block 6 — Active Dark-Matter Exploration & Iterative Residual Peeling
* **Jump Motivation (from Blocks 1 & 4):** Static datasets miss rare/dormant concepts ("dark matter"), and loud high-variance features cast a variance shadow hiding subtler manifolds in the ~40% Pass-1 residual.
* **Sub-Question Compartments:**
  1. `[DONE]` **Iterative Residual Peeling + 3 Anti-Ghost Guardrails:** Proved Guardrail #1 is essential (killed `5/5` ghost rings on DINOv2 L7) while rescuing `2` causally verified new manifolds on GPT-2 L7 — [experiments/mechanisms/residual_peeling.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/residual_peeling.py).
  2. `[DONE]` **One-Way Weight-Driven Dark-Matter Radar:** QK/AND-gate/$W_U$ projection surfaced unseen entities & sleeping contractions (`'ll, 've, 'd, 're`) — [experiments/mechanisms/active_dark_matter.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/active_dark_matter.py).
  3. `[DONE]` **True Closed-Loop Hole Completion & Unfired Cluster Bootstrapping:** Zero-hint geometric hole radar recovered censored Months **`June` (#1), `April` (#2), `May` (#3) out of all 50,257 GPT-2 tokens** and censored Weekdays **`Thursday` (#11), `Wednesday` (#15)** with **100% geometric-filter precision/recall** snapping the broken heptagon closed (`H1: 0.214 → 0.281`); weight radar also woke up sleeping C++/CLI L8 MLP neurons (`n2124` `'bool'`, `n262` `'hotline'`, `2.1×–2.2×` above 24k WikiText peak!) — [experiments/mechanisms/closed_loop_bootstrap.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/closed_loop_bootstrap.py).

---

### Block 7 — Downstream LRH Applications (Practical Payoff)
* **Jump Motivation (from Blocks 2 & 5):** Prove that manifold-aware geometry beats standard linear interpretability on real interventions, safety/erasure, anomaly detection, and model transfer.
* **Sub-Question Compartments:**
  1. `[DONE]` **50-Block Population Erasure, Geodesic Steering & OOD:** On-manifold medoid/anchor erasure beats linear zeroing across **`47/50` (`94%`)** GPT-2 L7 blocks (`28/30` Nonlinear `p=1.76e-6` KL / `p=9.3e-9` CE, `2.20×` median cleaner, up to `8.9×` on `#158`; AND `19/20` Packed Linear `2.99×` cleaner — proving nonzero-mean anchor erasure beats naive zeroing universally!); Geodesic steering cuts KL `2.2×`; Manifold-Union OOD hits `0.915` AUROC — [experiments/mechanisms/downstream_lrh_apps.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/downstream_lrh_apps.py), [experiments/mechanisms/population_erasure_and_autointerp.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/population_erasure_and_autointerp.py).
  2. `[DONE]` **Behavior-Calibrated Cross-Model Steering Porting (`DINOv2 → Frozen CLIP`):** Blind Unpaired Geodesic GW + just **2 paired anchor patches** ports DINOv2 steering edits directly into frozen CLIP, recovering **`81%` of full paired Oracle causal CLIP L11 shift fidelity (`cos = +0.760`, `39/40` wins vs rand, `p=1.8e-12`)** at L3 and **`68%` of Oracle (`cos = +0.415`, `31/40` wins, `p=5.8e-5`)** at L7, while unanchored flipped GW crashes to `-0.046 / -0.210` — [experiments/mechanisms/gw_cross_model_porting.py](file:///C:/Work/Projects/mech-interp-mini-projects/02-bsf-tda-gw-poc/experiments/mechanisms/gw_cross_model_porting.py).
