# Blind Geometric Atlas — Research Sprint Executive Summary

A concise synthesis of our full cross-modal mechanistic interpretability research sprint (`02-bsf-tda-gw-poc`), spanning **4 Transformer architectures** (`DINOv2-base`, `CLIP ViT-B/16`, `Supervised ViT-B/16`, `GPT-2 Small`, all `12L × 768D`), **4 research sprints**, and **21 experimental sections** documented in detail in [../notes.md](../notes.md).

---

## Core Thesis & Research Wedge

Mainstream mechanistic interpretability relies heavily on the Linear Representation Hypothesis (LRH) and 1D Sparse Autoencoders. Using orthonormal **Block-Sparse Featurizers (`GrassmannianBSF` & `DynamicAdaptiveBSF`, `1D..6D`)**, **null-calibrated Persistent Homology (`H_0 + H_1 + H_2`)**, **linear-ray imposter filtering**, and **exact Pre-LN weight-level & causal audits**, we map the exact coexistence of linear and nonlinear geometry across Vision and Language—and show **how downstream MLP and Attention weights actively read, combine, and compute on curved manifolds**.

---

## Headline Empirical Findings

### 1. The True Linear-vs-Nonlinear Split (Imposter-Hardened & Control-Calibrated)
- **Raw vs. Hardened Census (`G=256 × 3D`, `experiments/audits/imposter_audit.py`):**
  - **`94%–100%`** of `Branching / Starburst` blocks in GPT-2 (`L3: 60/64`, `L7: 63/64`, `L11: 34/34`) and **`100%`** in late Vision (`DINOv2 L11: 12/12`, `CLIP L11: 18/18`) are **3 sparse 1D linear rays sharing a 3D block** (also exploding to `22%–35.5%` on white noise & untrained controls).
  - **`16/20` (`80%`)** of `CLIP L11`'s raw curved arcs were 2-ray linear L-shapes pinched at the origin, whereas **`20/20` (`100%`)** of `GPT-2 L11`'s curved blocks and **`9/9`** of `DINOv2 L7`'s were genuine smooth continuous curves.
  - **Hardened Verdict:** **`72%–87%`** of Transformer subspaces are Linear / Piecewise-Linear (reconciling with LRH), while a rock-solid **`7.0%–17.6%`** (`G=256`, climbing to **`22.0%–29.3%`** at `2×` overcompleteness) are **genuinely continuous nonlinear manifolds** (`Closed Rings`, `Curved Arcs`, `2D Sheets`, `3D Curves`).
- **What `Unstructured / Null-Matched` Blocks Actually Are (CLT Dense Superposition):**
  - Zeroing `Unstructured` blocks in GPT-2 L7 hurts next-token CE loss **`10.97×` random** (`3.10×` per energy), and our 768-block weight census shows they are just as heavily wired into Layer-8 MLP (`19×–31×` rand) and Attention QK (`2.9×–5.4×` null) weights as structured blocks—confirming dense superposition rather than dead noise.

### 2. Causal Proof & Killing the "Passive Diaconis Byproduct" Objection
- **Full-Population Post-Step Iso-Norm Causal Patching (`experiments/audits/causal_isonorm_audit.py`):** Across **105 curved blocks** in all 4 models (`L7 → L11`), staying on-manifold beats exact post-step **Iso-Norm Off-Manifold** perturbation on **`96/105` (`91.4%`)** blocks (`DINOv2 21/24`, `CLIP 27/30 [46×]`, `ViT-Sup 10/11`, `GPT-2 38/40 [95%]` + `29/40 [72.5%]` GPT-2 next-token KL wins).
- **Pre-LN Weight-Level Opcodes (`experiments/mechanisms/opcode_audit.py` & `opcode_zoo_population.py`):**
  - **768-Block Population Census (`L7 → L8`):** Nonlinear manifold subspaces lock onto downstream Pre-LN-folded MLP weights at median **`18.8×–20.5×` random** (`p = 4.4e-12` to `1.5e-17`) and Attention QK matrices at median **`2.29×–4.38×` null** (`p = 1.2e-6` to `7.8e-16`), peaking at **`101×` random (`Z = 104.6`, `39.5%` weight energy)** on `CLIP L7 OCR Arc` and **`9.57×` QK (`Z = 34.4`)** on `CLIP L3 Contrast Ring`.
  - **All Predicted Single-Block Opcodes Observed Directly:** Causal 1D tuning curves (freezing $x_\perp$, sliding $u$) surfaced **Local Spotlights (Bandpass)** (`18/20` on DINOv2 Color Wheel), **Two-Tip U-Cuts** (`GPT-2 L7→L8 n585` firing on `"to"` and `"might"` while hitting `0.00` on `"not"`—impossible in 1 neuron on a 1D line), **C-Cut Ramps**, **Geometric AND-Gates** (`10–18/20` context-gated), **QK Similarity Matchers & Rotation Lookups**, and **Clean QK-vs-OV Specialization** (`CLIP L7 Blk 151` is `6.19×` enriched in QK yet `0/12` in OV!).
  - **Variance-Preserving Attention OV Averaging (`experiments/mechanisms/ov_opcodes.py`):** **7/7** manifolds keep a 50/50 mix of opposite tips cleanly separable from the pure mid-apex through both frozen OV heads (`0.29–0.75`) and downstream MLPs (`0.26–0.76` vs. `0.00–0.17` linearized; `30` individual L8 MLP neurons on `GPT-2 L7 Blk 158`!).
- **Coordinated Neuron Cliques (`experiments/mechanisms/neuron_cliques.py`):** Goodfire-style modularity cliques of just **`1.3%–5.2%`** of the 3,072-neuron MLP pass strict held-out within-layer sufficiency (zero-ablating all other `~95%–98.7%` neurons!), recovering up to **`R² = 0.921` (`cos = 0.817`)** on `CLIP L7→L8` (`11.2×` rand sufficiency, `14.1×` rand necessity drop!).

### 3. Depth Dynamics, Register-Outlier Forensics & Circuit Methods
- **All-12-Layer Sweep (`experiments/sweeps/layer_sweep_12L.py`):** Without optimization (`Untrained DINOv2`), random block mixing erodes initial patch manifolds monotonically from **`13.2% (L1) → 0.0% (L12)`**. With optimization, `Trained DINOv2` and `Trained GPT-2` stay `91%–100%` structured at every layer (`Global Survival R² = 0.95–0.99`), actively rotating manifolds into fresh structured subspaces.
- **Critical Forensic Catch — DINOv2 `L8 → L9` Register Outliers (`experiments/mechanisms/dinov2_l8_l9_shock.py`):** Block 9's MLP (`2.21×` shock) spawns Darcet-style background register outliers (`2.9%` of patches at **`48.7×` median norm**, holding **`98.1%` of total energy** across `L9–L11`, then cleanly erased at `L12` back to `1.4×` median!). Stripping the top-10% norm outliers collapses the artificial `R² = 0.99 → 0.45–0.48`, **yet genuine `2D Sheets` (`3 → 7 → 8`) and nonlinear climb (`8.3% → 12.5%`, `Null = 1.0%`) survive cleanly on normal patches!** *(Methodological rule: always mask/control for register outliers in non-register ViTs, just like GPT-2's attention-sink prefix tokens `0..7`!)*
- **Geodesic vs. Euclidean EAP-IG (`experiments/mechanisms/geodesic_eap_ig.py`):** On deep 8-layer curved circuits (`DINOv2 L3 → L11`), Geodesic EAP-IG slashes attribution error by **`62.9%`** (`3.46 → 1.28`) and nearly doubles faithfulness (`r: 0.352 → 0.638`). On short 4-layer late circuits (`L7 → L11`), Euclidean EAP-IG already tracks endpoint patching (`r = 0.91–0.99`), *yet* straight chords remain blind to **`13` intermediate spotlight neurons** on `GPT-2 L7 Blk 158`.
- **Iterative Residual Peeling (`experiments/mechanisms/residual_peeling.py`):** Guardrail #1 (joint refinement on raw $x$) killed `5/5` ghost Pass-2 rings on `DINOv2 L7`, while rescuing **`44/64`** genuine Pass-2 subspaces on `GPT-2 L7` (`R²: 0.599 → 0.630`) including **`2` new surviving nonlinear manifolds** (`5/5` beating exact Iso-Norm Off-Manifold on the unpeeled frozen GPT-2!).

### 4. Higher Dimensions, Dark-Matter Exploration & Downstream Applications
- **Higher-Dim (`1D–6D`) & $H_2$ Ready (`run_unified_atlas.py`, `src/unified_scanner.py`):** Passes **8/8** synthetic calibration (`T^2`, `S^2`, `Curved 2D`, `S^1`, `2-Ray L-Shape`, `4-Ray Starburst`, `5D LRH`, `4D Null`) and `1.000` blind recovery + rank-pruning (`6D → 4D, 3D, 2D, 1D`). Local `2×`-overcomplete `G=256 × 6D` runs hit `R² = 0.856` (`DINOv2 L11`, `True NL = 22.0%`, `11` imposters caught) and `R² = 0.614` (`GPT-2 L7`, `True NL = 8.6%`, `16` imposters caught), with no slam-dunk $T^2/S^2$ yet on 10-class Imagenette / WikiText-2.
- **Active Dark-Matter Radar (`experiments/mechanisms/active_dark_matter.py`):** Weight-only QK/AND-gate/$W_U$ projection surfaced orthogonal proper names (`Hebrew, Hart, Sheen, Clara, Mecca`), sleeping pronoun contractions (`'ll, 've, 'd, 're`, `3/15` unseen in WikiText-2!), and `25.9%` single-block hybrid manifold × linear AND-gate wiring in CLIP.
- **2-Stage LLM Prompt Funnel (`experiments/mechanisms/llm_prompt_funnel.py`):** Filled sparse WikiText weekdays (`21` hits, `min=0`) into a clean heptagon (`R_circ: 0.885 → 0.991`), months (`0.990`), and a textbook counting horseshoe `1..12` (`rho = 0.972`).
- **Downstream LRH Benchmarks (`experiments/mechanisms/downstream_lrh_apps.py`):**
  - **Geodesic vs. Straight-Line Steering:** `2.2×` lower KL distortion (`0.537` vs. `1.189`) & stays in-distribution (`OOD = 1.14` vs. `1.53`).
  - **Manifold-Union OOD AUROC:** **`0.9146`** on GPT-2 random tokens (vs. Global PCA `0.758` & L2 Norm `0.656`) and **`0.6287`** on same-vocab shuffled syntax (vs. PCA `0.520`).
  - **Nonlinear Anchor Erasure vs. Linear Zeroing (`I - D_g^T D_g`):** **`3.76×` less collateral CE loss** (`0.651` vs. `2.450` nats) and **`4.14×` lower KL shift** (`0.573` vs. `2.372`).

---

## Cleanest Next Steps When Ready for Colab Pro (`notebooks/colab_stage3.ipynb`)
1. **Scale Unified Atlas v3 (`G = 512–1024, max_rank = 6`)** on **COCO `val2017`** (with automatic register-outlier masking for DINOv2!) & **FineWeb-Edu** to hunt for genuine real-world $S^2$, $T^2$, and $SO(3)$ manifolds.
2. **Run SD-VAE Generative Manifold Visualization (`viz/generative_manifold_viz.py`)** on L4/A100 for photo-grade visual interpretation of deep L7–L11 manifolds.
3. **Extend to a modern open LLM (`Gemma 2 2B` or `Pythia-1.4B`)** using our proven 2-Stage Prompt Funnel + Weight-Level Opcode & Neuron Clique pipeline.
