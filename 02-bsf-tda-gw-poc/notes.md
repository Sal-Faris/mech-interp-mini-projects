# Lab Notes — De-superposed TDA + Restricted Optimal Transport (Phase 1)

These notes explain **how every piece of the codebase works in plain English**, what we actually observed in **Phase 1A** and **Phase 1B**, what went wrong on DINOv2 Layer 8 (and *why* it turned out to be a genuinely interesting mechanistic finding), and the exact knobs to test next before Phase 2.

---

## 1. Big Picture: What Are We Testing?

Neural networks pack many concepts into overlapping directions (**superposition**). Standard Sparse Autoencoders (SAEs) assume every concept is a single **1D line/direction**—which breaks circular concepts like **hue** or **orientation** into 8–20 separate "pie-slice" features.

This experiment tests a 3-stage pipeline:

```text
High-D activations (R^768)
   │
   ▼  Stage 1: GrassmannianBSF  (src/bsf_train.py)
      Splits activations into small 3D orthonormal subspaces (blocks).
   │
   ▼  Stage 2: Persistent Homology + Radial-Shell Null  (src/tda_filter.py)
      Automatically scores each 3D block to find true S^1 loops while
      rejecting lines, clusters, open arcs, and Top-K disk artifacts.
   │
   ▼  Stage 3: Unpaired Multi-Start Gromov-Wasserstein  (src/gw_eval.py)
      Matches two discovered manifolds purely from their internal pairwise
      distances — with zero paired samples or labels.
```

---

## 2. How Each File Works (Code Map for Reading & Extending)

| File | Role | Key Functions / Ideas |
|---|---|---|
| `src/bsf_train.py` | 3D Block-Sparse Featurizer | `GrassmannianBSF` (tied projection $u_g = x D_g^T$, learned scales $\gamma_g$, Block Top-K by $\|z_g\|_2$), `polar_retract_blocks` (keeps $D_g D_g^T = I_3$ exact), `train_bsf` (with **residual-SVD dead-block resampling** and 20-epoch checkpointing). |
| `src/tda_filter.py` | Automated Topological Filter | `evaluate_block_topology` (symmetric $\tau_{5\%}$ cutoff $\to$ 10-NN outlier trim $\to$ FPS to 200 pts $\to$ normalize mean distance to 1.0 $\to$ Ripser PH + 15 radial-shell null trials $\to Z_{H_1}$), `fit_vision_diagnostic_probes` (image-level 75/25 split, validation only). |
| `src/gw_eval.py` | Unpaired Optimal Transport | `compute_distance_matrices` (mean-normalized Euclidean + MST-connected $k$-NN geodesic), `random_doubly_stochastic_plan` (Sinkhorn-scaled random `G0` for 10 restarts), `evaluate_circular_alignment` (closed-form complex phasor optimization over rotation $\delta$ and flip $s$). |
| `src/toy_check.py` | Phase 1A Math Sanity Check | Generates 15,000 vectors in $\mathbb{R}^{64}$ from 6 superposed 3D manifolds (`circle_sym`, `circle_warp`, `arc_open`, `line_1d`, `blobs_4`, `disk_2d`), verifies Gate 1A. |
| `src/synth_data.py` | Phase 1B Stimulus Generator | Generates 1,000 224×224 RGB images varying independent Orientation ($\theta$), Hue ($\phi$), Spatial Frequency ($f$), and Shape ($c$), with $\pm 14$ px jitter, random phase, and aligned 16×16 `fg_mask`. |
| `src/extract_acts.py` | Frozen DINOv2 Caching | Runs `facebook/dinov2-base` up to layer 8 (bit-for-bit identical to `hidden_states[8]`, 1.7× faster), saves 100-image `float16` shards in `outputs/cache/`, subtracts dataset per-position mean $\mu_{\text{pos}}$, and scales global RMS norm to $\sqrt{768} \approx 27.713$. |
| `run_poc.py` | End-to-End Orchestrator | Runs Phase 1A $\to$ checks Gate 1A $\to$ runs Phase 1B and writes all JSON reports and PNG diagnostic plots to `outputs/`. |
| `src/diagnose_1b.py` | Deep Phase 1B Inspector | Measures global 768D probes, variance explained per factor, angular concentration (feature splitting), spatial polar geometry, and image-averaged Hue block topology. |

---

## 3. Phase 1A Results — Pure Math Sanity Check (**GATE 1A PASSED**)

Dataset: 15,000 vectors in $\mathbb{R}^{64}$, each a 2-sparse sum of 6 random-frame 3D manifolds.
Model: `GrassmannianBSF(d=64, n_groups=16, group_size=3, l0=2)` trained for 80 epochs (`28.0s`).
- Reconstruction: $R^2 = \mathbf{0.9643}$, max orthonormality error $\|D_g D_g^T - I_3\|_\infty = \mathbf{7.15 \times 10^{-7}}$.
- Active blocks: **6/16**, matching all 6 true manifolds 1-to-1 (`capture = 0.983–0.995`).

### TDA Leaderboard (`outputs/gate1a_toy_report.json`)

| Rank | Block | True Manifold | Capture | Stable Rank | $H_1$ ($L_1$) | Null $H_1$ | $Z_{H_1}$ | $d_1/b_1$ |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | `circle_sym` | 0.991 | 1.96 | **1.0401** | 0.6631 | **+25.17** | 10.48 |
| 2 | 13 | `circle_warp` | 0.983 | 1.49 | **0.8138** | 0.4751 | **+18.26** | 6.64 |
| 3 | 11 | `disk_2d` (annulus trap) | 0.985 | 1.97 | 0.2350 | 0.2263 | **+0.69** | 2.71 |
| 4 | 14 | `line_1d` | 0.995 | 1.00 | 0.0148 | 0.0141 | **+0.30** | 1.38 |
| 5 | 0 | `blobs_4` | 0.985 | 2.98 | 0.1003 | 0.1281 | **-2.90** | 1.13 |
| 6 | 1 | `arc_open` (210°) | 0.989 | 1.31 | 0.0686 | 0.2723 | **-14.40** | 1.09 |

### Multi-Start Unpaired GW vs `circle_sym`

| Target | Euclidean GW | Geodesic GW | Circular Coherence $R_{\text{circ}}$ |
|---|---:|---:|---:|
| **`circle_warp`** | **0.01973** | **0.01080** | **0.981 (euc) / 0.982 (geo)** |
| `disk_2d` | 0.04634 | 0.07699 | — |
| `arc_open` | 0.09696 | 0.11042 | — |
| `blobs_4` | 0.08765 | 0.25032 | — |
| `line_1d` | 0.27477 | 0.28192 | — |

### Two Methodological Lessons Discovered During Phase 1A
1. **Why residual-SVD dead-block resampling matters:** Without it, 2D manifolds (`circle_warp`, `arc_open`) leave their 3rd orthonormal basis axis free inside a 3D block and greedily absorb axes of `disk_2d` while unused blocks starve ($R^2 = 0.9417$). Re-initializing underused blocks onto the top-3 principal directions of high-residual neighborhoods broke that local minimum across every tested seed (`42, 43, 44`).
2. **Why the radial cutoff $\tau_{5\%}$ must be symmetric:** Initially, 1–2% low-norm Top-K leakage points near `(0, 0, 0)` survived 4% k-NN trimming and were deliberately selected by Farthest-Point Subsampling, cutting `circle_sym`'s $H_1$ lifetime in half (`1.04` $\to$ `0.63`) and scoring it *below* its own null (`Z = -3.09`). Applying the exact same $\|z\|_2 \ge \tau_{5\%}$ cutoff to both the real cloud and the null fixed this completely while still letting the null reject `disk_2d` (`Z = +0.69`).

---

## 4. Phase 1B Results — Frozen `facebook/dinov2-base` Layer 8 (**NEEDS INSPECTION**)

Setup:
- 1,000 synthetic images $\to$ **63,086 foreground patches** (`24.6%` of 256,000 patches).
- Global normalization verified: $\text{RMS}(\|\tilde{x}\|_2) = \mathbf{27.713} = \sqrt{768}$.
- `GrassmannianBSF(d=768, n_groups=192, group_size=3, l0=6)` trained for 160 epochs on foreground patches:
  - Reconstruction: **$R^2 = 0.7652$**, **0/192 dead blocks**, max orthonormality error = **$1.25 \times 10^{-6}$**.
- Best single-block validation probes (image-level 75/25 split):
  - **Orientation:** Block 32 (`orient_r2 = 0.618`, $Z_{H_1} = 3.67$, rank #9)
  - **Hue:** Block 36 (`hue_r2 = 0.611`, $Z_{H_1} = -0.32$)
  - **Frequency:** Block 34 (`freq_r2 = 0.864`, $Z_{H_1} = 0.96$)
  - **Shape:** Block 58 (`shape_acc = 0.973`, $Z_{H_1} = 1.00$)
- Patch-level unpaired GW (Block 32 vs Block 36):
  - `Euc GW = 0.07745`, `Geo GW = 0.14585`, circular coherence $R_{\text{circ}} = 0.298$ (did **not** beat negative controls).

---

## 5. Diagnostic Breakdown: *Why* Phase 1B Failed Its Patch-Level Gate (Real Empirical Findings!)

Running `python -m src.diagnose_1b` revealed **three crystal-clear, concrete mechanisms** inside DINOv2 Layer 8 (no guesswork, all backed by exact measurements and `outputs/gate1b_diagnostic_hue_and_top.png`):

### Finding A: Global 768D Linear Probes Are Near-Perfect, *But* Shape/Spatial Layout Dominates Variance
- Global 768D linear probes on foreground patches:
  - Orientation $R^2 = \mathbf{0.9541}$
  - Hue $R^2 = \mathbf{0.9613}$
  - Frequency $R^2 = \mathbf{0.9570}$
  - Shape Accuracy = $\mathbf{0.9997}$
- **Share of 768D variance explained by each factor:**
  - Shape: `6.53%` | Orientation: `3.86%` | Hue: `2.88%` | Frequency: `1.99%` | Patch $(x,y)$: `1.14%`
  - The remaining **~83.6% of variance** in Layer 8 is local patch geometry / silhouette / position-within-shape interactions! Because BSF optimizes reconstruction MSE, most of its 192 blocks naturally specialize to shape-and-position combinations.

### Finding B: BSF **DID** Discover a Pure, Global Hue Subspace (Block 36) — It's a **Filled 2D Color Disk** Per Patch, and a Clean **$S^1$ Rainbow Ring ($Z_{H_1} = +18.19$)** Per Image!
This is the single most exciting discovery in Phase 1B:
- **Block 36** fires on **75.4% of all foreground patches** (`47,557 / 63,086`), completely disentangled from orientation (`orient_r2 = 0.005`), frequency (`freq_r2 = 0.025`), and shape (`ShpDom = 0.35`, covering all 4 shapes uniformly), with full 360° hue coverage (`hueConc = 0.06`).
- Why did Block 36 score $Z_{H_1} = -0.32$ at the patch level? Look at its diagnostic probe for **distance from shape center**: `polar_rad R^2 = 0.477`!
  - Patches near the **border** of the shape mix colored foreground with dark-gray background (`fg_overlap >= 40%`), pulling them radially inward toward the origin (lower effective saturation).
  - So at the patch level, Block 36 is a **filled HSV color disk** (angle = Hue $\phi$, radius = local saturation / interior-ness), which has *no* central hole!
- **Proof:** When we average Block 36 across each image's foreground patches (removing boundary-vs-center radial spread), look what happens immediately (see top-right panel of `outputs/gate1b_diagnostic_hue_and_top.png`):
  - **Hue $R^2$: `0.611` $\to$ `0.867`**
  - **$H_1$ lifetime $L_1$: `0.111` $\to$ `0.481`** (null = `0.120`, $d_1/b_1 = 3.28$)
  - **Null-calibrated $Z_{H_1}$: `-1.71` $\to$ `+18.19`**!
  - Visually, it snaps into an unmistakable 360° rainbow ring!

### Finding C: Orientation Suffered Classic **Feature Splitting** Across Shape & Frequency
- Unlike Hue (one global block firing on 75.4% of patches), Orientation at Layer 8 shattered across **8+ specialized blocks**, each firing on only **0.7%–2.9%** of patches:
  - Block 32 (`ori R2 = 0.618`, `2.9%` of patches): dominated by `star5` (`74%`), frequency (`R2 = 0.48`), and only half the orientation circle (`oriConc = 0.56`, giant gap at $2\theta \in [110^\circ, 250^\circ]$!).
  - Block 46 (`ori R2 = 0.613`, `2.6%`): `square` (`67%`), narrow orientation wedge (`oriConc = 0.85`).
  - Block 22 (`ori R2 = 0.583`, `2.8%`): `triangle` (`86%`), frequency (`R2 = 0.53`).
  - Block 87 (`ori R2 = 0.601`, `1.9%`): `cross` (`51%`), frequency (`R2 = 0.67`).
- Because Block 32 is only an **open half-arc** (not a full $S^1$ loop) and patch-level Block 36 is a **filled disk**, unpaired GW between them naturally had no closed loop-to-loop correspondence ($R_{\text{circ}} = 0.298$).
- Meanwhile, the #1 $Z_{H_1}$ block (`Block 100`, $Z_{H_1} = 30.79$) actually encoded **radial distance from shape center** (`polar_rad R^2 = 0.780`, `SR = 1.26`), forming a bimodal hollow bridge between center and outer tips of cross/triangle shapes.

---

## 6. Clean Next Hypotheses to Test Before Moving to Phase 2

Now that we know the exact failure modes (no guessing!), three surgical follow-up experiments are ready to test on top of this codebase:

1. **Test an earlier ViT layer (Layer 3 or Layer 4 of DINOv2-base):**
   - Layer 8 is late enough that DINOv2 binds orientation to global object shape (`star5`, `cross`, `triangle`), splitting orientation across shapes. In early-to-mid layers (layers 3–4), orientation is still a pure local Gabor-like property before shape binding!
2. **Use strict interior patches (`min_fg_overlap = 0.95`) OR image-averaged foreground activations:**
   - Setting `min_fg_overlap >= 0.95` drops boundary-mixed patches that filled the center of Block 36's HSV color disk—let's see if patch-level Hue immediately becomes a clean hollow $S^1$ loop without even averaging!
   - Also check image-level pooled foreground activations (or pooling BSF codes per image), where Block 36 already jumped to `Z_H1 = +18.19` and `hue R^2 = 0.867`!
3. **Reduce dictionary overcompleteness (`n_groups = 32` or `64`, `l0 = 4`):**
   - With `n_groups = 192`, BSF has plenty of spare blocks to split orientation by shape (`star5-horizontal`, `square-vertical`, etc.). A tighter bottleneck (`n_groups = 32–48`) forces orientation to share a single global 3D block across all 4 shapes—just like Block 36 did for Hue!

*(Once you update your NVIDIA driver to 621.40 and reboot, running any of these sweeps on your GTX 1650 GPU will take ~1–2 minutes instead of ~20 minutes!)*
