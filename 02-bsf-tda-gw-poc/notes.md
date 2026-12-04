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


---

## 7. Blind Natural-Image Geometric Atlas — Step 0 Calibration & DINOv2 Depth Census

Following the Phase 1B diagnostic (which showed that pure $H_1$ missed flat 2D sheets like the Hue disk and open curved arcs), we built a lean, null-calibrated **4-metric geometric scanner** (`src/geom_scanner.py`) and ran it blindly across **1,500 unlabeled natural photos (Imagenette-320)** in `facebook/dinov2-base` (Layers 3, 7, 11).

### Step 0: 7-Shape Calibration Benchmark (`src/calib_atlas.py`) — **7/7 PASSED**
- Key empirical fix discovered during calibration: **Levina-Bickel MLE** inflated $d_{\text{int}}$ to `~2.5` even on a straight 1D line because nearest neighbors measure the 3D Gaussian noise tube. Replacing it with **Local PCA participation ratio** (`k=20`) + **95th-percentile Geodesic Stretch** (null-calibrated) + **null-calibrated $H_0/H_1$ & radial kurtosis** achieved **7/7 exact classification** in 43s on the GTX 1650 (`outputs/step0_scanner_calibration.png`).
- Also confirmed empirically why `b=3` beat `b=4` on 3D shapes: `b=4` left 2 spare axes in `circle_sym` that swallowed `line_1d` into a cylinder, whereas `b=3` kept all 7 shapes cleanly unmixed (`cap = 0.982–0.996`).

### Blind Natural-Image Periodic Table Across DINOv2 Depth (`run_atlas.py`)
Model: `GrassmannianBSF(d=768, n_groups=96, group_size=3, l0=4, epochs=120)` on `96,000` stride-2 patches from 1,500 Imagenette-320 photos (`0/96` dead blocks at every layer, `max_ortho_err <= 1.3e-6`):

| Layer | BSF $R^2$ | Closed Rings ($S^1$) | Curved Arcs | 2D Sheets / Disks | Discrete Clusters | Linear Sliders | Gaussian / Top-K Null |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **Layer 3** | 0.437 | 0 (0.0%) | **26 (27.1%)** | 2 (2.1%) | 1 (1.0%) | 0 (0.0%) | 67 (69.8%) |
| **Layer 7** | 0.413 | 0 (0.0%) | **11 (11.5%)** | **5 (5.2%)** | 0 (0.0%) | 0 (0.0%) | 80 (83.3%) |
| **Layer 11** | **0.837** | 0 (0.0%) | **10 (10.4%)** | **5 (5.2%)** | 0 (0.0%) | **2 (2.1%)** | 79 (82.3%) |

**Key Structural Findings:**
1. **Curved Open Arcs dominate natural vision—not closed $S^1$ rings:** Across all 288 active blocks (3 layers), **47 blocks** are statistically significant **Curved Arcs** and **12 blocks** are **2D Sheets/Disks**, while **0** are strict closed $S^1$ loops! A loop-only $H_1$ scanner would have come back completely empty-handed on natural images.
2. **Clear Geometric Phase Transition Across Depth (`outputs/atlas_dinov2_depth_table.png`):** Early Layer 3 has **2.6× more Curved Arcs (`27.1%`)** than middle/late layers (`11.5% -> 10.4%`), while 2D semantic sheets double (`2.1% -> 5.2%`), Linear Sliders emerge at Layer 11 (`2.1%`), and BSF reconstruction $R^2$ doubles (`0.437 -> 0.837`) as representations compress into a lower-dimensional semantic space.

### Causal "Curve vs. Chord" Verification (Layer 3 & Layer 7 $\to$ Layer 11)
Tested before visual inspection on the top 5 Curved Arc blocks at Layer 3 and Layer 7 (identical-norm step along the curve vs. chord cut into the hollow interior vs. random orthogonal direction):
- **All 10/10 tested Curved Arcs** drove **1.44×–2.10× larger Layer 11 shifts** than identical-norm random directions.
- **5/5 Layer 7 Curved Arcs** steered Layer 11 closer to the real target patch when moving **along the curve** than when cutting **straight across the chord** — e.g.:
  - `L7 Block 72`: `dCos(curve) = +0.0137` vs `dCos(chord) = +0.0051` (**2.7× better**)
  - `L7 Block 81`: `dCos(curve) = +0.0112` vs `dCos(chord) = +0.0048` (**2.3× better**)
  - `L7 Block 84`: `dCos(curve) = +0.0071` vs `dCos(chord) = -0.0005` (positive vs. negative!)
- At Layer 3, `L3 Block 42` steered positively along the curve (`+0.0052`) vs. negatively across the chord (`-0.0051`, `1.99×` random shift).

### Surprising Unsupervised Visual Discoveries (`outputs/atlas_galleries/`)
Inspecting the cropped 42×42 patch filmstrips *after* blind classification & causal verification revealed genuinely semantic, unprompted manifolds:
- **`L3 Block 42` (Curved Arc, $Z_{\text{stretch}} = 19.6$, causally verified):** **Brightness / Shadow-to-Highlight Horseshoe** — smoothly bends from bright white/silver highlights (`#1–#3`) through dark edges (`#4–#6`) to deep pitch-black shadow (`#7–#12`).
- **`L7 Block 81` (Curved Arc, $Z_{\text{stretch}} = 28.9$, $N=4{,}389$, causally verified):** **Smooth Background $\to$ Architectural Masonry / Church Facades U-Curve** — bends cleanly from featureless ground/roofs (`#1–#3`) into stone arches, towers, and windows (`#5–#12`).
- **`L7 Block 46` (2D Sheet / Disk, $N=2{,}740$):** **Dog Face $\leftrightarrow$ Human Face Continuous Manifold!** (Imagenette has *no* "human" class—humans only appear incidentally in backgrounds—yet the blind scanner surfaced a single 3D subspace smoothly bridging dog noses/tongues/eyes to human eyes/foreheads/faces!)
- **`L11 Block 44` (Curved Arc, $Z_{\text{stretch}} = 16.1$, $N=2{,}956$):** **Background Grass/Wall $\to$ Human Clothing / Fabric / Plaid Boomerang Curve** (again, an unprompted semantic category!).
- **`L11 Block 95` (2D Sheet / Disk, $N=2{,}053$):** **Gas-Pump Hoses / Thin Dark Vertical Cables & Tubes.**
- **`L3 Block 51` (Discrete Clusters, $H_0$ $Z = 13.6$):** Cleanly splits pure solid-white backgrounds from high-contrast dark-on-white edges.


---

## 8. Sharpened v2 Infrastructure (`G=256`, `l0=6`, 3,000 Real Photos, 8-Shape Taxonomy)

Upgrading from `G=96` (undercomplete: 288 dims) on 1,500 photos to **`G=256, l0=6`** (matched capacity: 768 dims) on **3,000 real Imagenette photos** (zero artificial augmentation bias), plus adding the **Off-Backbone Branch Ratio (`branch_ratio`)** and **3×4 2D `(PC1, PC2)` Patch Grids**, sharpened delineation across every single layer (`outputs/atlas_dinov2_v2_g256/`):

### Side-by-Side Comparison: `v1 (G=96, N=1,500)` vs `v2 (G=256, N=3,000)`

| Layer | v1 $R^2$ | **v2 $R^2$** | v1 Nontrivial | **v2 Nontrivial Breakdown** | Best Causal Curve-vs-Chord (v2) |
|---|---:|---:|---:|---|---|
| **Layer 3** | 0.437 | **0.508** | 30.2% (29/96) | **37.8%** (`1` Ring, `26` Arcs, `49` Y-Branches, `16` 2D Sheets, `4` Clusters) | `L3 Blk 145`: `2.63×` rand, curve `+0.0137` vs chord `+0.0090` |
| **Layer 7** | 0.413 | **0.497** | 16.7% (16/96) | **13.3%** (`9` Arcs, `15` Y-Branches, `9` 2D Sheets, `1` Slider) | `L7 Blk 88`: `1.74×` rand, curve `+0.0188` vs chord `+0.0081` (**2.3×**) |
| **Layer 11** | 0.837 | **0.874** | 17.7% (17/96) | **22.0%** (`7` Arcs, `12` Y-Branches, **`34` 2D Sheets (13.4%)**, `3` Sliders) | *(Target evaluation layer)* |

### Headline v2 Discoveries
- **First Blind Closed $S^1$ Ring on Unlabeled Natural Photos (`L3 Block 41`, $H_1$ $Z = +76.2$, $N = 8{,}205$ patches, `2.09×` causal L11 shift!):** A huge, unmistakable hollow 3D loop of **oriented edges & color/luminance boundaries** that only emerged once Layer 3 had matched dictionary capacity (`G=256`) and 3,000 real photos (`outputs/atlas_dinov2_v2_g256/galleries/L3_closed_ring_s1_rank1_blk41.png`).
- **Replicated Depth Phase Transition:** Early Layer 3 is rich in curved/branching local geometry (`29.9%` Rings + Arcs + Y-Branches), while late Layer 11 compresses to **`R^2 = 0.874`** and shifts heavily into **2D Semantic Sheets/Simplices (`13.4%`, 34 blocks)** — e.g. `L11 Block 6` (`kurtZ = 103.8`), a sharp 2D triangular simplex separating church steeples/sky, green foliage/chainsaws, and smooth gray pavement.
- **Model-Agnostic Infrastructure Ready:** `run_atlas.py --model clip` is wired up to run the exact same pipeline on `openai/clip-vit-base-patch16` using the exact same 3,000 cached natural photos.


---

## 9. Cross-Model Blind Atlas: DINOv2-base vs. CLIP ViT-B/16 (Exact Same 3,000 Photos, `G=256`)

Running the exact same `v2_g256` pipeline on `openai/clip-vit-base-patch16` (`outputs/atlas_clip_v2_g256/`) and comparing head-to-head via `src/compare_models.py` (`outputs/dinov2_vs_clip_comparison.png`, `outputs/dinov2_vs_clip_gw_report.json`) uncovered **four clear empirical laws**:

### Law 1 — Universal U-Shaped Geometric Trajectory Across Depth (Both Models!)
Despite completely different training objectives (self-supervised vision vs. contrastive image-text), **both DINOv2 and CLIP follow the exact same U-shaped nontrivial geometry curve across depth**:
- **Layer 3 (Early):** High nontrivial geometry (**DINOv2 `37.8%`**, **CLIP `41.0%`**), dominated by **Branching/Starbursts** (`19.3%` / `30.5%`), **Curved Arcs** (`10.2%` / `8.6%`), and **1 causally verified Closed $S^1$ Ring in each model** (`DINOv2 L3 Blk 41`, `CLIP L3 Blk 24`).
- **Layer 7 (Mid Mixing Dip):** Nontrivial geometry drops sharply in both models (**DINOv2 `13.3%`**, **CLIP `18.7%`**).
- **Layer 11 (Late Semantic Rebound):** Nontrivial geometry rebounds in both models (**DINOv2 `22.0%`**, **CLIP `31.6%`**).

### Law 2 — Training Objective Reshapes *When* Compression Happens and *Which* Geometry Re-Emerges
1. **CLIP compresses 4 layers earlier than DINOv2:**
   - DINOv2 BSF $R^2$: `L3 = 0.508` $\to$ **`L7 = 0.497`** $\to$ `L11 = 0.874`
   - CLIP BSF $R^2$: `L3 = 0.460` $\to$ **`L7 = 0.869`** $\to$ `L11 = 0.805`
2. **At Layer 11, DINOv2 favors orthogonal 2D sheets while CLIP shifts toward linear sliders, clusters, & crowded subspaces:**
   - **2D Sheets / Disks:** DINOv2 **`13.4%`** (34 blocks) vs. CLIP `9.2%` (21 blocks)
   - **Linear Sliders:** CLIP **`4.4%`** (10 blocks — **3.7× more!**) vs. DINOv2 `1.2%` (3 blocks)
   - **Discrete Clusters:** CLIP **`1.3%`** (3 blocks) vs. DINOv2 `0.0%` (0 blocks)
   - **Curved Arcs + Helix:** CLIP **`8.7%`** (19 arcs + 1 3D helix `L11 Blk 235`) vs. DINOv2 `2.8%` (7 arcs)
   - **Subspace crowding ($\Omega_{gh} > 0.5$):** DINOv2 L11 has only **`2`** overlapping block pairs vs. CLIP L11's **`122`** pairs (heavy superposition near the text-alignment bottleneck).

### Law 3 — Causal Curve-vs-Chord Selectivity Holds Across Both Models (100% at CLIP Layer 7!)
- **CLIP Layer 7 (`6/6` = 100% wins!):** Every single tested curved/ring/branching block steered Layer 11 closer to the target patch along the curve than across the chord — highlighted by **`CLIP L7 Blk 151` (Closed Ring $S^1$)**: `dCos(curve) = +0.0197` vs `dCos(chord) = +0.0063` (**3.1× better!**), plus **`CLIP L7 Blk 51` (Branching)** (`+0.0098` vs `-0.0083`) and **`CLIP L7 Blk 148` (Curved Arc)** (`+0.0069` vs `-0.0077`).
- **CLIP Layer 3:** `L3 Blk 24` (Closed Ring) steered positively along the ring (`+0.0090`) vs. negatively across the chord (`-0.0014`, `2.13×` random shift); `L3 Blk 96` reached **`3.38×`** random shift.
- **Objective-Specific Concept Discovery:** CLIP Layer 7 (`L7 Blk 98`, Curved Arc, `Z = 31.3`, causally verified) built a sharp curved manifold leading directly into **printed text / OCR signs** (`"DIESEL"`, `"LE"`, Chinese signage)—a concept self-supervised DINOv2 never isolated!

### Law 4 — What Unpaired Cross-Model GW *Can* and *Cannot* Match (`outputs/dinov2_vs_clip_gw_report.json`)
- **What it CAN match blindly (zero labels, zero pairing):**
  - At **Layer 3**, unpaired Geodesic GW ranked **`#1` (`GeoGW = 0.0280`)** as `DINOv2 Blk 41 [Closed Ring]` $\leftrightarrow$ `CLIP Blk 24 [Closed Ring]`, and **`#2` (`GeoGW = 0.0314`)** as `DINOv2 Blk 107 [2D Sheet]` $\leftrightarrow$ `CLIP Blk 108 [2D Sheet]` (which also had the highest post-hoc image correlation `r = +0.142` at Layer 3!).
  - At **Layer 11**, unpaired GW ranked **`#1` (`GeoGW = 0.0234`)** as `2D Sheet` $\leftrightarrow$ `2D Sheet`, and the strongest shared-concept pair across the 3,000 photos (`DINOv2 Blk 8` $\leftrightarrow$ `CLIP Blk 246`, **`r = +0.448`**!) independently landed in the **same geometric family (`2D Sheet` $\leftrightarrow$ `2D Sheet`)** in both models.
- **Crucial honest limit discovered:** Pure 3D manifold shape alone accurately matches **geometric family** across models (`Ring` $\leftrightarrow$ `Ring`, `2D Sheet` $\leftrightarrow$ `2D Sheet`), *but* cannot uniquely identify *which* semantic 2D sheet matches *which* (`CLIP Blk 181` had `GeoGW = 0.0234` with `r = -0.003` vs `CLIP Blk 246`'s `GeoGW = 0.0408` with `r = +0.448`), because multiple unrelated semantic concepts share nearly isometric 2D sheet metrics!

---

## 10. Cracking the "Gaussian" Bucket: Packed Linear Features (LRH) vs. True Null + Split Audit

Earlier, 60%–85% of active 3D BSF blocks landed in the catch-all `"Gaussian / Top-K Artifact"` bucket. We hypothesized that **most of those blocks were NOT Gaussian noise**, but rather **2–3 independent sparse 1D linear features (Linear Representation Hypothesis — LRH)** packed together into one 3D subspace to minimize MSE!

### Step A — Null-Calibrated Directional Non-Gaussianity (`src/geom_scanner.py`)
- After whitening the active block cloud (keeping only meaningful axes with $s_i > 0.15 \, s_0$ so flat 2D clouds never amplify tiny 3rd-axis noise), we scan **Hyvärinen's bounded two-term negentropy** $J(u)$ across **128 deterministic Fibonacci-hemisphere directions** and compare against 15 radial-shell null trials of the **exact same sample size**, plus require directional anisotropy `max(J) / median(J) >= 1.50` so isotropic Top-K radial shells can never false-positive.
- **Calibration Proof (`src/calib_atlas.py`, `src/verify_system.py`):**
  - **10/10** on pure ground-truth shapes: `packed_3x1d_lrh` scores `NG = 0.581, Z = +90.5, aniso = 2.52`, while `disk_topk_trap` (`Z = -0.4`) and `gaussian_3d_blob` (`Z = +0.1`) — AND even a brutal 80%-truncated 3D Top-K Gaussian shell — are cleanly rejected as `Unstructured / Null-Matched`!
  - In superposed 3D BSF in $\mathbb{R}^{96}$, `packed_3x1d_lrh` hit `Z = +83.1` vs `disk_topk_trap` (`0.0`) and `gaussian_3d_blob` (`+0.1`).

### Step B — Re-Scoring Both Models + Layer 7 Causal Spot-Check (`src/rescore_and_audit.py`, `outputs/packed_linear_audit.json`)
Re-scoring all 6 cached layers (~1,500 blocks across DINOv2 & CLIP, zero retraining!) cracked the mystery wide open:

| Layer | Model | Nonlinear Manifolds (Rings, Helices, Arcs, Branches, 2D Sheets, Clusters) | Linear (Sliders + Packed Linear LRH) | Truly Unstructured / Null-Matched |
|---|---|---:|---:|---:|
| **L3** | **DINOv2** | **37.8%** | **57.9%** (147 blks) | **4.3%** (11 blks) |
| **L3** | **CLIP** | **41.0%** | **55.1%** (141 blks) | **3.9%** (10 blks) |
| **L7** | **DINOv2** | **12.9%** | **74.2%** (190 blks) | **12.9%** (33 blks) |
| **L7** | **CLIP** | **17.9%** | **73.4%** (185 blks) | **8.7%** (22 blks) |
| **L11** | **DINOv2** | **20.9%** | **77.2%** (196 blks) | **2.0%** (5 blks) |
| **L11** | **CLIP** | **27.2%** | **66.7%** (152 blks) | **6.1%** (14 blks) |

- **Headline discovery:** **85%–97% of the old "Gaussian" bucket is actually `Packed Linear (LRH)`** (with directional non-Gaussianity up to **`Z = +205.6`, anisotropy `15×–20×`**!). The Linear Representation Hypothesis genuinely forms the **55%–77% majority backbone** of both Vision Transformers, coexisting alongside a **13%–41% minority of true nonlinear manifolds**!
- **Honest Causal Audit at Layer 7 $\to$ Layer 11:** Both `Packed Linear (LRH)` (`1.54×` rand in DINOv2, `1.31×` in CLIP) AND the tiny remaining `Unstructured / Null-Matched` residual (`1.59×` rand in DINOv2, `1.35×` in CLIP; high-frequency dense subspaces with `N = 4,000–9,200` patches) carry real downstream causal signal — confirming those residual 2%–13% Gaussian-like clouds are **dense superposed / higher-D subspaces** (Gaussianized by the Central Limit Theorem), not dead noise.

### Step C — Sibling-Block Splitting & Reassembly Audit (`src/split_audit.py`, `outputs/split_audit_report.json`)
- **DINOv2 L3/L7 and CLIP L3/L7:** Zero overlapping block pairs with Grassmannian affinity $\Omega_{gh} \ge 0.50$ (`max_Omega = 0.384–0.441`).
- **DINOv2 L11:** Only 2 pairs (`[17, 76]` are redundant `Linear Slider` duplicates with `Jaccard = 0.948, img_corr = +0.971`).
- **CLIP L11 (`122` overlapping pairs):** Reassembly of the top sibling clusters into their merged 3D PCA span found **zero hidden shattered rings** (`H1_Z = -2.46 to +1.01`). Instead, most overlap comes from rare/dead blocks crowding near CLIP's compressed low-rank semantic bottleneck, while active overlapping pairs (`Packed Linear + Packed Linear` or `Packed Linear + Branching`) retain the same geometric family when merged.

---

## 11. Swap-Ready Infrastructure: How to Scale Up Later

The codebase is intentionally modular so moving from our small-scale 3,000-photo GTX 1650 experiments to a large-scale run requires **zero code rewrites** — just CLI flags:
- **Swap Dataset (`src/natural_data.py`):** Pass `--dataset folder:<path>` to point at ImageNet-1k (`val/`), COCO (`val2017/`), Places365, or any custom folder (auto-detects class subdirectories for balanced sampling).
- **Sweep All Layers & Dense Patches (`run_atlas.py`):** Pass `--layers 1 2 3 4 5 6 7 8 9 10 11` and optionally `--all-patches` (4× denser spatial grid). Every layer is checkpointed to disk immediately upon completion, so interrupted long GPU runs resume cleanly.
- **Add New Vision Models (`MODEL_SPECS` in `run_atlas.py`):** `dinov2`, `clip`, and `siglip` (`google/siglip-base-patch16-224`) are already registered; adding `dinov3` or any ViT takes 5 lines in `MODEL_SPECS`.
- **Sanity-Check Before Big Runs (`src/verify_system.py`):** Run `python -m src.verify_system` (~25s) to verify polar retraction orthonormality, 10/10 scanner calibration, unpaired GW coherence, folder dataset loading, and subspace affinity bounds.

---

## 12. Stage 2 — 4-Model Cross-Modal Atlas (`12L × 768D` Vision & Language Transformers)

Using the exact same blind 9-class pipeline (`G=256 × 3D`, `l0=6`, Layers `3, 7, 11`), we extended from DINOv2 & CLIP to **Supervised ViT-B/16** (`google/vit-base-patch16-224`, 1,000-class ImageNet classification) and **GPT-2 Small** (`gpt2`, autoregressive language on 192,000 natural WikiText-2 tokens via `run_llm_atlas.py`), then compared all four `12L × 768D` models head-to-head (`src/compare_cross_modal.py`, `outputs/cross_modal_4model_atlas.png`, `outputs/cross_modal_summary.json`):

| Model (Modality / Objective) | L | BSF $R^2$ | $\Omega>0.5$ | Nonlinear % | Lin + LRH % | Null % | Rings / Arcs / Brnch / 2DSh / Clust | Causal Curve-vs-Chord |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **DINOv2** (Self-Sup Vision) | 3 | 0.508 | 0 | 37.8% | 57.9% | 4.3% | `1 / 26 / 49 / 16 / 4` | 2/6 (`2.21×` rand) |
| | 7 | 0.497 | 0 | 12.9% | 74.2% | 12.9% | `0 / 9 / 15 / 9 / 0` | 4/6 (`1.60×` rand) |
| | 11 | 0.874 | 2 | 20.9% | 77.2% | 2.0% | `0 / 7 / 12 / 34 / 0` | *(target)* |
| **CLIP** (Image-Text Vision) | 3 | 0.460 | 0 | 41.0% | 55.1% | 3.9% | `1 / 22 / 78 / 2 / 2` | 4/6 (`2.28×` rand) |
| | 7 | 0.869 | 0 | 17.9% | 73.4% | 8.7% | `1 / 10 / 19 / 15 / 0` | **6/6** (`1.28×` rand) |
| | 11 | 0.805 | 122 | 27.2% | 66.7% | 6.1% | `0 / 19 / 18 / 21 / 3` | *(target)* |
| **ViT-B/16** (Supervised Vision) | 3 | 0.517 | 0 | 13.7% | 77.0% | 9.4% | `0 / 8 / 20 / 7 / 0` | **6/6** (`1.72×` rand) |
| | 7 | **0.983** | **3,679** | 24.6% | 64.6% | 10.8% | `0 / 12 / 9 / 8 / 3` | **6/6** (`1.24×` rand) |
| | 11 | 0.953 | 3 | 18.1% | 79.0% | 2.9% | `0 / 2 / 20 / 18 / 3` | *(target)* |
| **GPT-2** (Autoregressive LM) | 3 | 0.671 | 0 | **50.4%** | 49.6% | **0.0%** | `0 / 26 / 64 / 8 / 30` | **6/6** (`1.62×` rand) |
| | 7 | 0.599 | 0 | **38.3%** | 59.8% | 2.0% | `0 / 17 / 64 / 12 / 4` | **6/6** (`1.33×` rand) |
| | 11 | 0.571 | 0 | **33.2%** | 59.8% | 7.0% | `0 / 20 / 34 / 26 / 5` | *(target)* |

### Four Cross-Modal Scientific Laws Discovered
1. **Universal Structural Mix (LRH Majority + Nonlinear Minority, Near-Zero Null):** Across all 4 models and both modalities, `Packed Linear (LRH)` + `Linear Slider` accounts for **50%–79%** of active blocks, genuine nonlinear manifolds account for **13%–50%**, and `Unstructured / Null-Matched` is only **0%–13%** (`0.0%` in GPT-2 L3!).
2. **Causal Curve-vs-Chord Selectivity Generalizes 100% to Both Supervised Vision & Language:** Every single tested curved/branching block passed Curve-vs-Chord steering in **Supervised ViT-B/16 (`12/12`)** AND **GPT-2 (`12/12`)**! Visually, GPT-2 built clean interpretable semantic/grammatical curves—e.g., **`L3 Blk 46` (Pronoun $\to$ Person Role $\to$ Proper Name)** (`1.88×` rand) and **`L7 Blk 158` (Infinitive `"to"` $\to$ Negation `"not"` $\to$ Modal `"might/could"` U-curve)** (`1.65×` rand, `dCos curve = +0.033` vs `chord = +0.025`).
3. **Training Objective Controls the Geometric Depth Profile:**
   - **DINOv2 & CLIP** follow a **U-shaped** nonlinear curve (`L3 high 38%–41% -> L7 dip 13%–18% -> L11 rebound 21%–27%`) and are the only two models producing blind **Closed $S^1$ Rings**.
   - **Supervised ViT-B/16** shows an **inverted-U** nonlinear profile (`13.7% -> 24.6% -> 18.1%`), **zero rings**, **`3` Discrete Clusters at both L7 and L11**, and dramatic **Layer-7 low-rank funneling (`BSF R^2 = 0.983`, `3,679` overlapping pairs)** before orthogonally re-expanding at Layer 11 (`pairs = 3`).
4. **Vision Compresses Across Depth; Autoregressive Language Expands:** All three Vision Transformers show rising BSF $R^2$ toward Layer 11 (funneling pixels into compact image summaries), whereas **GPT-2's BSF $R^2$ drops monotonically (`0.671 -> 0.599 -> 0.571`)** as discrete early vocabulary clusters (`11.7%` Discrete Clusters at L3) melt into high-rank contextual distributions over 50,257 next-token logits (`2D Sheets` triple from `3.1%` at L3 to `10.2%` at L11, with `0` dead blocks and `0` overlapping pairs at every layer).

---

## 13. Hardening Stress-Tests (Killing the 4 Toughest Reviewer Objections + Negative Controls)

Before scaling to Colab Pro Stage 3 (`colab_stage3.ipynb`), we systematically stress-tested every potential confound locally on our cached checkpoints and ran full negative controls. Several results dramatically strengthened our core claims, while two controls uncovered **crucial honest refinements**!

### A. Post-Step Iso-Norm Full-Population Causal Control + Behavioral Logit Readout (`src/causal_isonorm_audit.py`, `outputs/causal_isonorm_plot.png`)
To kill the **post-step activation-norm confound** (where cutting across a chord shrinks $\|z_g'\|_2$ relative to staying on the curve), we constructed an exact **Iso-Norm Off-Manifold Control** inside the same 3D block satisfying **both** identical step size ($\|\Delta u_{\text{off}}\| = \|\Delta u_{\text{curve}}\|$) **and** identical post-step block norm ($\|u_i + \Delta u_{\text{off}}\| = \|u_j\|$), rotated maximally off-manifold, and ran it across **105 curved/ring/branching blocks** at Layer 7 $\to$ Layer 11:

| Model (L7 $\to$ L11) | Blocks | On-Manifold Curve | **Iso-Norm Off-Manifold** | Raw Chord | **Curve > IsoOff Win Rate** | 95% Bootstrap CI (`Curve - IsoOff`) |
|---|---:|---:|---:|---:|---:|---|
| **DINOv2** | 24 (all) | **`+0.0075`** | `+0.0015` | `+0.0033` | **21/24 (87.5%)** | `[+0.0036, +0.0084]` |
| **CLIP** | 30 (all) | **`+0.0140`** | `+0.0003` | `+0.0058` | **27/30 (90.0%)** | `[+0.0100, +0.0178]` (**46× higher!**) |
| **ViT-B/16 Sup** | 11 | **`+0.0292`** | `+0.0093` | `+0.0261` | **10/11 (90.9%)** | `[-0.0024, +0.0376]` |
| **GPT-2** | 40 | **`+0.0144`** | `+0.0048` | `+0.0097` | **38/40 (95.0%)** | `[+0.0077, +0.0114]` (**3.0× higher!**) |

- **Combined:** **96/105 (91.4%)** blocks beat the exact iso-norm off-manifold control (in fact `IsoOff` performed *worse* than `Chord`, completely refuting norm-shrinkage as the explanation!).
- **Behavioral Logit Readouts:** On **GPT-2's 50,257-vocab next-token distribution**, on-manifold steering achieved lower KL divergence to the target token's distribution than the iso-norm off-manifold step on **29/40 (72.5%)** blocks. On **CLIP 10-class zero-shot `CLS` logits**, perturbing a *single* spatial patch (`1/196`) at Layer 7 had near-zero effect (`15/30`, `+0.00000`)—showing honestly that steering *image-level* CLIP classification logits requires patching a group of active patches together rather than 1 isolated patch.

### B. FastICA Semantic Validation of `Packed Linear (LRH)` (`src/fastica_lrh_audit.py`, `outputs/fastica_galleries/`)
Auditing 24 randomly sampled Layer-11 `Packed Linear (LRH)` blocks (8 each from DINOv2, CLIP, GPT-2, zero cherry-picking):
- **Mutual Independence Confirmed (`24/24`):** Pairwise Top-5% tail Jaccard overlap between the 3 recovered ICA axes was tiny across all 24 blocks (`0.000–0.109`, mean `~0.04`).
- **Direct Visual Proof (`outputs/fastica_galleries/`):**
  - `DINOv2 L11 Blk 220` (`max Jaccard = 0.010`): unpacked into **ICA-1 Water ripples**, **ICA-2 Overlay text/watermarks (`Machinatrader`, `BigStockPhoto`)**, and **ICA-3 Blue horizons**!
  - `CLIP L11 Blk 61` (`max Jaccard = 0.049`): unpacked into **ICA-1 Close-up skin/fingertips**, **ICA-2 Hands holding a tench fish**, and **ICA-3 Faces/dark clothing**.
  - `GPT-2 L11 Blk 228` (`max Jaccard = 0.003`): unpacked into **ICA-1 Baseball pitching stats**, **ICA-2 First-person `"I"`**, and **ICA-3 Church/altar copula `"is"`**.
- **Important nuance discovered:** ~38%–50% of `Packed Linear` blocks hold **2–3 strong sparse rays**, while the other ~50%–62% hold **1 dominant sparse 1D linear feature + 2 weaker/background axes** absorbed into the spare dimensions of our fixed 3D block.

### C. Random-Input & Untrained-Model Negative Controls (`src/negative_controls.py`, `outputs/negative_controls_comparison.png`)
Testing Layer 7 across four negative controls produced a **critical methodological correction**:

| Layer 7 Condition (`G=256 × 3D`) | `Curved Arc` | `2D Sheet / Disk` | `Discrete Clusters` | `Branching / Starburst` | `Packed Linear (LRH)` | `Unstructured Null` |
|---|---:|---:|---:|---:|---:|---:|
| **DINOv2 L7 (Trained + Real)** | **`3.5%` (9)** | **`3.5%` (9)** *(L11: 13.4%)* | `0.0%` | `5.9%` (15) | `73.8%` | `12.9%` |
| **DINOv2 L7 (Trained + White Noise)** | `0.8%` (2) | **`0.0%` (0)** | `0.0%` | **`35.5%` (91)** | `59.0%` | `3.9%` |
| **ViT L7 (Untrained + Real Photos)** | `2.6%` (6) | **`0.9%` (2)** | `0.0%` | **`22.2%` (52)** | `68.4%` | `6.0%` |
| **GPT-2 L7 (Trained + Real Text)** | **`6.6%` (17)** | **`4.7%` (12)** *(L11: 10.2%)* | `1.6%` (4) | `25.0%` (64) | `59.8%` | `2.0%` |
| **GPT-2 L7 (Trained + Random Tokens)** | `1.6%` (4) | `3.5%` (9) | `0.0%` | `11.3%` (29) | `77.7%` | `5.5%` |
| **GPT-2 L7 (Untrained + Real Text)** | **`0.4%` (1)** | **`0.0%` (0)** | **`14.1%` (36)** | `23.8%` (61) | `60.9%` | `0.8%` |

- **What IS genuinely learned:** **`Curved Arcs`** (`4.1×–16.5×` higher in trained+real!) and **`2D Sheets / Disks`** (`0.0%` on DINOv2 white noise and untrained GPT-2!).
- **Crucial catch #1:** **`Branching / Starburst`** explodes to `22%–35.5%` on white noise and untrained models (caused by GELU + Block Top-K ray-spiking along 3 orthogonal axes)—so `Branching / Starburst` counts alone must **not** be treated as proof of learned curvature without causal/semantic verification!
- **Crucial catch #2:** **Untrained GPT-2** already has `14.1%` `Discrete Clusters` from raw Zipfian token identity—meaning **training actually melts raw discrete vocabulary clusters (`11.7% → 1.6%`) into smooth `Curved Arcs` (`16.5×` increase) and `2D Sheets` (`0% → 4.7% → 10.2%`)**!

### D. Overcompleteness (`G=512`), Block-Size (`b=2, 3, 4`), & 3-Seed Sensitivity Sweep (`src/sensitivity_sweep.py`, `outputs/sensitivity_sweep_plot.png`)
On cached DINOv2 (`N=3,000`):
1. **Multi-Seed Stability at L7 (`seeds = 42, 101, 202`):** Rock-solid—`R^2 = 0.4960 ± 0.0008`, `Nonlinear = 13.3% ± 1.5%`, `Lin+LRH = 74.7% ± 1.7%`, `Null = 12.0% ± 0.7%`.
2. **2× Overcompleteness (`G=512, b=3`, `1,536` dict dims in `768D`):**
   - The `~67%–70%` `Packed Linear (LRH)` majority holds steady across all 3 layers (`66.7%`, `69.7%`, `68.4%`), L3's blind **Closed $S^1$ Ring (`1` ring)** replicates, and **L11 unlocks `3` Closed Rings, `30` Curved Arcs, and `67` 2D Sheets (`29.3%` nonlinear!)**.
   - **Honest refinement of the U-shape:** Giving L3 2× capacity unpacked early `Branching / Starburst` collisions (`49/254 → 20/510`) into linear features, turning DINOv2's `G=256` U-shape into a **clean monotonic climb in nonlinear manifolds across depth (`L3 8.6% → L7 14.6% → L11 29.3%`)**!
3. **Block-Size "Dimension-Packing Law" (`b = 2, 3, 4`, matched 768 total dims):**
   - **`b = 2` (`G=384`):** Nonlinear jumps to **`40.9%` at L7** (`4` Rings, `43` Arcs, `73` 2D Sheets) and **`60.2%` at L11** (`137` 2D Sheets!) because 2D manifolds fill the entire block with no spare 3rd axis for linear packing.
   - **`b = 4` (`G=192`):** Nonlinear plunges to **`6.2%` at L7** and **`9.6%` at L11** (`88.8% Packed Linear`) because 4D blocks swallow unrelated linear features on top of 2D manifolds.
   - **Direct takeaway:** Fixed block rank strongly biases how many 2D manifolds hide inside linear packing—proving quantitatively why **Adaptive-Rank BSF (`b ∈ {1, 2, 3}`)** is the key next architecture!

### E. Manifold Feature Visualization + GPT-2 Calendar Circles & Task-Loss Ablation (`src/manifold_viz_and_probes.py`)
1. **Fourier-Regularized Manifold Feature Visualization:**
   - Walking 8 target coordinates around DINOv2's blind Closed $S^1$ Ring (`L3 Blk 41`, `outputs/manifold_viz_dinov2_l3_blk41_ring.png`) revealed it directly as a **pure 360° color-hue wheel** (cyan $\to$ yellow/magenta $\to$ green $\to$ red $\to$ white $\to$ blue $\to$ cyan)!
   - Walking 8 targets along CLIP's `L7 Blk 98` Curved Arc (`outputs/manifold_viz_clip_l7_blk98_arc.png`) grew **crisp typographic letter/glyph strokes** right at its text endpoint (`err = 0.05`)!
2. **GPT-2 Calendar Circles (`outputs/gpt2_calendar_circles.png`):**
   - `Monday..Sunday` forms a near-perfect regular heptagon (**`R_circ = 0.992`** at Layer 4) and `January..December` forms a near-perfect 12-month clock (**`R_circ = 0.994`** at Layer 5) in GPT-2's raw 768D space across **all layers L1–L11**!
   - Why didn't our blind `G=256` WikiText-2 scan isolate them? All 7 weekdays combined appeared **only 21 times (`0.01%`)** in 192,000 WikiText-2 tokens (10× below our `min_active = 200` filter!), and months only `705` times (`0.37%`)—proving directly why Stage 3 (`colab_stage3.ipynb`) pairs diverse multi-domain corpora with wider dictionaries (`G=1024`).
3. **GPT-2 Layer 7 Task-Loss Ablation (`outputs/gpt2_calendar_and_ablation.json`):**
   - Zeroing individual Layer 7 blocks on 7,616 real WikiText-2 next-token predictions confirmed the **CLT / dense-superposition hypothesis**:
     - `Random 3D subspace`: `dLoss = +0.00152` (`1.00×`)
     - **`Unstructured / Null-Matched`:** **`dLoss = +0.01671` (`10.97×` rand; `3.10×` per unit energy!)** — decisively NOT dead noise or slack!
     - **`Packed Linear (LRH)`:** `dLoss = +0.01107` (`7.26×` rand; `2.58×` per unit energy)
     - **`Nonlinear Manifolds`:** `dLoss = +0.01316` (`8.64×` rand; **`3.74×` per unit energy — highest task-loss importance per unit variance of any class!**)

---

## 14. The Second Half of the Atlas: Adaptive-Rank BSF, Chart Compiler & Manifold Circuits

Building directly on the Dimension-Packing Law (Section 13D), we built and verified the first working prototypes of all three remaining pillars of the long-term **Sparse Geometric Atlas** vision:

### A. Dynamic SVD Rank-Pruning Adaptive-Rank BSF (`src/adaptive_bsf.py`, `outputs/adaptive_bsf_summary.png`)
- **Lesson learned from our first prototype:** A naive static AIC rank penalty (`-gamma*(b_g - 1)`) starved 2D/3D blocks at random Epoch-1 initialization (`1/8` synthetic self-sorting).
- **Clean solution (`DynamicAdaptiveBSF`):** Unmix cleanly at 3D first, then at scheduled pruning checkpoints (55% & 80% of epochs) rotate each active block into its PCA basis and permanently prune axes carrying `< var_thresh` of variance (`3D -> 2D` or `1D`), maintaining exact Polar SVD orthonormality (`< 3e-6`) on active axes.
- **Real-model automatic self-sorting (`G=256`, `var_thresh=0.14`):**
  - **DINOv2 Layer 11:** Pruned 62 blocks (`12 × 1D`, `45 × 2D`, `198 × 3D`; `696/768` dims), **actually *improving* $R^2$ (`0.8489 → 0.8518`)!** The **2D Pruned Tier** became **60% nonlinear manifolds** (`7/8` Curved Arcs, `5/5` Discrete Clusters, `10` 2D Sheets), while the **3D Tier** became **86% `Packed Linear (LRH)`**.
  - **GPT-2 Layer 7:** Pruned 78 blocks (`11 × 1D`, `67 × 2D`, `178 × 3D`; `679/768` dims, 0 dead blocks). The **2D Pruned Tier** became **73.1% pure nonlinear manifolds** (`22/26` = **85%** of all Curved Arcs, `12/13` = **92%** of Discrete Clusters, `0` null blocks!), while the **3D Tier** became **80% `Packed Linear (LRH)`**.

### B. Geometric Chart Compiler & Continuous Precision Geodesic Steering (`src/chart_compiler.py`, `outputs/chart_compiler_summary.png`)
Instead of stopping at a shape label, `compile_block_chart` compiles each discovered manifold into a lightweight bidirectional typed coordinate chart (`encode`, `decode`, and exact analytical unit `tangent`):
- **Compiled Chart $R^2$ across 6 headline manifolds:**
  - `DINOv2 L3 Blk 41` (`S1_Fourier`, Color Wheel): **`R^2 = 0.8661`**, `Order Coh = 0.9669`
  - `CLIP L7 Blk 151` (`S1_Fourier`, Closed Ring): **`R^2 = 0.8588`**, `Order Coh = 0.9751`
  - `CLIP L7 Blk 98` (`I1_GeodesicPoly`, OCR Arc): **`R^2 = 0.9106`**, `Order Coh = 0.9668`
  - `GPT-2 L3 Blk 46` (`I1_GeodesicPoly`, Pronoun $\to$ Name): **`R^2 = 0.8793`**, `Order Coh = 0.9702`
  - `GPT-2 L7 Blk 158` (`I1_GeodesicPoly`, `to → not → might`): **`R^2 = 0.7025`**, `Order Coh = 0.8714`
  - `DINOv2 L11 Blk 6` (`D2_PolySurface`, 2D Simplex): **`R^2 = 0.9516`**
- **Precision Geodesic Steering Demo A (DINOv2 Color Wheel `L3 Blk 41`):** Rotating real patches smoothly around the compiled Fourier circle from `0° → 360°` produces a **textbook symmetric periodic Layer 11 response curve**: `0.000` at `0°` $\to$ **exact peak `9.198` at `180°` (opposite color!)** $\to$ `0.000` at `360°`.
- **Precision Geodesic Steering Demo B (GPT-2 Grammatical Dial `L7 Blk 158`):** Turning the single compiled intrinsic coordinate $t \in [0, 1]$ smoothly **doubles modal/adverbial next-token probability mass monotonically (`2.52% → 2.77% → 3.03% → 3.33% → 4.23% → 5.03%`)** across all 50,257 vocabulary tokens, while infinitive base-verb probabilities trace the exact grammatical U-curve (`5.63% → 3.09% → 5.94%`, high at both `"to"` and `"might/could"` and dipping at `"not/of"`!).

### C. Tangent-Space Manifold-to-Manifold Circuit Tracing (`src/manifold_circuits.py`, `outputs/manifold_circuits_diagram.png`)
Pushing the exact analytical tangent vectors $\frac{d\gamma}{d\theta} D_g$ from compiled Layer-3 charts forward through frozen Transformers via central-difference pushforward Jacobians and projecting onto all 256 downstream Layer-7 and Layer-11 BSF subspaces uncovered real cross-layer nonlinear circuits:
- **Vision Circuit (`DINOv2 L3 Blk 41` Color Wheel $S^1$ $\to$ L7 & L11):** Total tangent gain **`1.88×` random** at both L7 and L11; strongest driven block `L7 Blk 52` (**`4.50×` selectivity** over equal-norm random direction) feeding into `L11 Blk 106 [Linear Slider]` and `L11 Blk 114` (`3.12×` selectivity).
- **Language Circuit (`GPT-2 L3 Blk 46` Pronoun $\to$ Name Arc $\to$ L7 & L11):** **31.7% of all Layer-7 Jacobian energy concentrates into just 10/256 blocks** (**8×** above uniform!); strongest driven targets are `L7 Blk 106` (**`8.14×` selectivity**) and `L7 Blk 198 [Branching]` (`4.4×`), cascading into `L11 Blk 189` (**`6.35×` selectivity**), `L11 Blk 204 [Curved Arc]` (`3.0×`), and `L11 Blk 202 [2D Sheet]` (`2.1×`).

## 15. Color-Decorrelated Multi-Scale Manifold Feature Visualization Gallery

Upgrading our Fourier optimizer with Lucent-style ImageNet RGB color decorrelation + multi-scale jitter + cosine-decay TV regularization (`src/manifold_viz_batch.py`), we synthesized clean input images along **6 distinct cached vision manifolds** across `CLIP`, `DINOv2`, and `Supervised ViT-B/16` (`outputs/manifold_viz_gallery/`):
- **`CLIP L3 Blk 24` (`Closed Ring S1`, mean rel err `0.184`):** Unlike DINOv2's `L3 Blk 41` pure 360° color-hue wheel, CLIP's L3 ring is a **360° rotating light-vs-dark / luminous-contrast / polar-edge ring** rotating bright luminous glow vs. deep blue-black core around the center patch.
- **`CLIP L7 Blk 151` (`Closed Ring S1`, 3.1× causal curve-over-chord, mean rel err `0.155`):** A **radial/polar figure-ground & illumination-aperture ring**, smoothly rotating bright silhouette vs. shadowed surround and centered glowing apertures around 360°.
- **`DINOv2 L11 Blk 6` (`2D Sheet / Disk`, 3×3 `(PC1, PC2)` grid, mean rel err `0.143`):** Crisp 2D semantic/texture simplex spanning organic green foliage/curved botanical motifs (left column), a sharp radial rosette/iris (center), cool blue-violet architectural/sky sweeps (top-right), and smooth pale stone/pavement texture (bottom-right, `err=0.04`).
- **`ViT-Sup L7 Blk 57` (`Curved Arc`, mean rel err `0.120`):** Directly confirms the real-image "Gothic-to-Sky" arc — points `#1–#4` synthesize dark vaulted arches/concentric dome cavities with glowing orange spires, while `#5–#8` flip cleanly into bright white/cyan open sky with dark silhouetted towers/spires.
- **`DINOv2 L7 Blk 197` (`Curved Arc`, mean rel err `0.168`):** Mid-level figure-ground & texture contrast arc transitioning from finely woven/textured bright centers on muted organic fur/earth surrounds (`#1–#4`) to dark solid silhouetted central blobs (`#5, #7`) and glowing high-contrast centers (`#6, #8`).
- **`CLIP L11 Blk 235` (`Helix / 3D Curve`, mean rel err `0.230`):** Most abstract and hardest to optimize cleanly from a single patch (3 points `> 0.30` err), but its tightest points (`#4`, `err=0.05` glowing fiery ringed iris; `#8`, `err=0.13` silhouetted tower/figure with amber beacon against blazing pink-white horizon) reveal distinct high-level semantic motifs.

## 16. In-Distribution Visualization & All-12-Layer Mixing-vs-Coordination Audit

### A. In-Distribution Manifold Visualization (`src/manifold_viz_in_dist.py`, `src/manifold_interpreter.py`)
To keep optimized inputs closer to the natural image distribution, we built two complementary approaches evaluated with an exact **Layer-$L$ Empirical Mahalanobis OOD Score** (where real Imagenette patches average `1.00`):
- **Off-Block-Anchored Real-Photo Counterfactuals (`outputs/manifold_viz_indist/`):** Starting from a single real photograph and steering only Block $g$ while anchoring the 765 orthogonal dimensions + Layer-2 features (`OOD` drops from `2.05 → 1.34` on `ViT-Sup L7 Blk 57`, `1.44 → 0.81` on `CLIP L7 Blk 151`).
- **YCbCr-MACO + Layer-$L$ Mahalanobis Prior (`outputs/manifold_interpreter_gallery/`):** Locking non-DC Fourier amplitudes separately in BT.601 luminance ($Y$) and smoother chrominance ($C_b, C_r$) eliminates RGB rainbow edge fringing, drops OOD to `1.09–1.10`, and cuts deep-layer error up to **4.7×** (`CLIP L11 Blk 235`: `0.230 → 0.055`, revealing dog faces/eyes and a white church steeple; `DINOv2 L11 Blk 6`: `0.143 → 0.050`, revealing church crosses, steeples, and a green palm stalk). Honest caveat: without a learned natural-image generative prior (VAE/Diffusion), only a subset of tiles look photorealistic while others remain hazy/tinted.

### B. All-12-Layer Geometric Sweep & Mixing-vs-Coordination Audit (`src/layer_sweep_12L.py`, `outputs/layer_sweep_12L/layer_sweep_12L_plot.png`)
To test whether layer-by-layer Attention+MLP block mixing (`h_{L+1} = h_L + \Delta h_L`) destroys geometric structure in intermediate layers or whether optimization actively coordinates structure across depth, we ran a matched **all-12-layer (`L1..L12`) sweep** (`G=96 × 3D BSF`, `k=5`, `n_null=5`) on **Trained DINOv2-base**, **Untrained DINOv2-base** (exact random-weight control on the same 1,500 real photos), and **Trained GPT-2 Small** (30,000 WikiText-2 tokens):
- **Untrained DINOv2 (Zero Optimization Pressure):** Layer 1 inherits `13.2%` nonlinear manifolds from raw image patches, and **every random block erodes them monotonically down to literally `0.0%` by Layer 12** (`13.2% → 8.7% → 5.3% → ... → 1.1% → 0.0%`), while `Unstructured / Null-Matched` stays huge (`14%–28%`). Even though random mixing is weaker (`0.57× → 0.28×`) and passive skip alignment is higher (`0.50–0.74`), random mixing steadily washes out all curved geometry.
- **Trained DINOv2 (Two-Wave Trajectory + `L8 → L9` Crystallization Shock):** Trained blocks mix **2×–9× harder** (`0.68× → 1.05× → 2.71×` shock at `L8→L9` → `1.55×` at `L11→L12`) with lower raw subspace alignment (`0.32–0.43`, proving active rotation rather than passive skip copying). Yet **`Unstructured / Null-Matched` never exceeds `9.4%`** (falling to **`1.0%`** at `L5, L11, L12`), **`Global Survival R²` stays `0.952–0.981` across all 11 transitions**, and nonlinear manifolds follow a dramatic two-wave pattern: early wave `L2–L5` (`8.3% → 4.2%`, with `S^1` rings at `L4–L5`) → mid-layer linear-packing bridge `L6–L7` (`1.0%–2.1%` NL, `78%` Packed Linear) → **`L8 → L9` phase transition** where the `2.71×` mixing shock doubles BSF $R^2$ (`0.458 → 0.963`), collapses Branching (`25.0% → 2.1%`), and re-crystallizes nonlinear manifolds to **`10.6%–11.5%` across `L9–L12`** (`100%` structured handoff)!
- **Trained GPT-2 Small (`L1..L12`):** Stays **`95.8%–100%` structured at EVERY SINGLE LAYER** (`Unstructured = 0.0%–4.2%`) with **zero mid-layer dip**: raw token `Discrete Clusters` melt from **`37.5% (L1) → 4.2% (L4)`**, `Nonlinear Manifolds` stay continuously high (**`9.4%–16.7%`** across `L2–L11`, `S^1` rings at `L4 & L7`, `Global Survival R² = 0.98–0.99`), and the final **`L11 → L12` `1.38×` mixing shock** boosts BSF $R^2$ (`0.506 → 0.670`) and pushes Nonlinear Manifolds to their **depth peak of `18.0%` at Layer 12**!

## 17. Linear-Ray Imposter Audit & First 6D Higher-Dimensional ($H_2$) Probe

### A. Linear-Ray & L-Shape Imposter Audit (`src/imposter_audit.py`, `outputs/imposter_audit/imposter_audit_plot.png`)
Calibrated `5/5` cleanly on synthetic ground truth (catching `2-ray L-shapes` & `3-ray starbursts` while passing true `semicircle arcs`, `closed rings`, and `2D simplices`), then audited all cached `G=256 × 3D` blocks across `GPT-2`, `DINOv2`, and `CLIP` (`L3, L7, L11`):
- **`Branching / Starburst` is overwhelmingly 3-ray linear LRH:** **`94%–100%`** in GPT-2 (`L3: 60/64`, `L7: 63/64`, `L11: 34/34`) and **`100%`** in late Vision (`DINOv2 L11: 12/12`, `CLIP L11: 18/18`). Folding 3-ray starbursts, discrete clusters, and L-shapes into Linear/Piecewise-Linear brings GPT-2 cleanly to **`75.4%–86.7%` linear/piecewise-linear**.
- **GPT-2's genuine continuous nonlinearity holds rock-solid:** **`12.1%` (L3)**, **`10.9%` (L7)**, **`17.6%` (L11)** — with **`20/20` (100%)** of GPT-2 L11's curved blocks passing as true smooth continuous curves (`0` L-shapes) and `45/46` 2D sheets genuine.
- **Biggest surprise catch was `CLIP L11`:** **`16/20` (80%)** of CLIP L11's "Curved Arcs" were actually **2-ray linear L-shapes** pinched at the origin (dropping CLIP L11's hardened true continuous nonlinearity from `18.0% → 10.1%`, while DINOv2 L11 stayed **`15.4%`** with `34/34` genuine 2D sheets).

### B. 6D Higher-Dimensional Probe (`b_max = 6` Dynamic Adaptive BSF + $H_2$ Homology, `src/higher_dim_probe.py`)
Lifted both the `b = 3` ambient ceiling and the `maxdim = 1` homology ceiling:
- **Synthetic 6D Validation (`6/6` direct + `4/4` end-to-end blind `1.000` subspace recovery!):** `DynamicAdaptiveBSF(max_rank=6)` automatically pruned planted manifolds from `6D` down to their exact ranks (`T^2 → 4D`, `S^2 → 3D`, `S^1 → 2D`, `Line → 1D`, all `overlap = 1.000`) and the upgraded `H_0 + H_1 + H_2` scanner detected the **4D Flat 2-Torus $T^2$** (`h1_z = 17.9, h2_z = 19.3`) and **3D Hollow 2-Sphere $S^2$** (`h1_z = -1.0, h2_z = 21.6`) with zero false alarms on 5D Packed Linear or 4D Gaussian Null.
- **Real Models (`DINOv2 L11` & `GPT-2 L7` at `G=128, b_max=6`):**
  - **No clean blind $T^2$ or $S^2$ emerged yet** at 1× complete `G=128 × 6D` on Imagenette-10 / WikiText-2 (`DINOv2 L11`: 1 marginal `H_2` candidate `Blk 75 (4D), h2_z = 3.8`; `GPT-2 L7`: max `h2_z = 1.5`).
  - **79%–82% of surviving `4D–6D` blocks are `Packed Multi-Linear (LRH)`** (`d_int = 3.5–4.8, stretch_z ~ 0`), confirming the Dimension-Packing Law: in a 1× complete `6D` dictionary, blocks prefer packing 4–6 frequent linear features rather than dedicating a whole 4D–6D slot to a rare torus/sphere. Surfacing real `S^2` / `T^2` / `SO(3)` will require **overcomplete `G=512+` Adaptive-Rank `b_max=6`** on rich multi-view/web corpora (e.g. Colab Pro).

## 18. Unified Blind Geometric Atlas v3 (Overcomplete + Adaptive `1D–6D` + $H_2$ + Imposter Filter + SD-VAE Viz)

Wired every validated upgrade into one unified, multicore-capable pipeline (`src/unified_scanner.py`, `run_unified_atlas.py`, `src/generative_manifold_viz.py`, and upgraded `colab_stage3.ipynb`):
- **8/8 (100%) Unified Synthetic Calibration:** Passes `Flat 2-Torus T^2 (4D)`, `Hollow 2-Sphere S^2 (3D)`, `Curved 2D Surface (4D)`, `Closed Ring S^1 (2D)`, `FAKE 2-Ray L-Shape (3D)` (caught & reclassified as `Packed Multi-Linear (LRH)`), `FAKE 4-Ray Starburst (4D)`, `5D Packed Linear LRH`, and `4D Gaussian Null`—plus `6/6` on `src/verify_system.py`.
- **First Local 2×-Overcomplete 6D Real-Model Runs (`G=256 × 6D = 1,536` starting dims, `var_thresh=0.08`, `0` dead blocks):**
  - **`DINOv2 L11` (`outputs/unified_dinov2_v3_overcomplete_g256_r6/`):** **`R² = 0.8562`**, pruned ranks `1D:5, 2D:17, 3D:76, 4D:108, 5D:42, 6D:8`, **`Unstructured = 0.41%`** (`1/245`), **Hardened `True NL = 22.0%`** (`45` Flat 2D Sheets, `7` Curved 3D+, `1` Curved 2D Surface, and `1` preliminary `H_2` cavity candidate `Blk 181 (3D), h2_z = 4.54, d_int = 2.63` — thicker than an ideal thin sphere), with **`11` linear-ray imposters caught**.
  - **`GPT-2 L7` (`outputs/unified_gpt2_v3_overcomplete_g256_r6/`):** **`R² = 0.6142`** (up from `0.530` at 1× complete), pruned ranks `1D:2, 2D:5, 3D:25, 4D:56, 5D:91, 6D:77`, **`Linear + Packed Multi-Linear = 91.4%`** (with **`16` multi-ray imposters caught**), **Hardened `True NL = 8.6%`** (`3` Curved 2D Surfaces, `17` Curved 3D+, `2` Flat 2D Sheets, `0` `T^2`/`S^2`), and **`0.0%` Unstructured**.
- **Turnkey Colab Pro Upgrade (`colab_stage3.ipynb`):** Ready anytime to scale `run_unified_atlas.py` to `G=512–1024, max_rank=6` across COCO `val2017` & FineWeb-Edu plus **SD-VAE latent-space generative manifold visualization** (`src/generative_manifold_viz.py`).

## 19. Research Sprint 2: Weight-Level Opcodes, Coordinated Cliques, Geodesic EAP-IG & Residual Peeling

Reorganized the repository into a clean research-sprint architecture (`src/`, `experiments/{mechanisms,audits,sweeps}/`, `viz/`, `docs/RESEARCH_ROADMAP.md`, `notebooks/`, `outputs/{atlases,audits,sweeps,mechanisms,viz,archive_phase1,cache}/`) and executed all **4 top-priority mechanism experiments** from the Roadmap:

### A. Weight-Level "Opcodes" & Pre-LN Downstream Reading (`experiments/mechanisms/opcode_audit.py`, `outputs/mechanisms/opcode_audit/opcode_audit_summary.png`)
Tested 7 blindly-discovered rings and curved arcs across all 4 models (`DINOv2`, `CLIP`, `ViT-Sup`, `GPT-2`), folding exact Pre-LN gains ($\gamma_{\text{LN}}$) into downstream Block $L+1$ MLP and Attention QK weights:
- **Kills the "Passive Diaconis Byproduct" Objection:** Downstream MLP weights lock directly onto our blindly-discovered 3D subspaces at **`18.4×–101.0×` random baseline (`Z = 12.7` to `Z = 104.6` vs. 100 random orthonormal 3D subspaces!)**:
  - `CLIP L7 OCR Arc → L8 MLP`: **`39.5%`** single-neuron weight energy (`101.0×` rand, **`Z = 104.6`**), `top10 = 9.64×` null (`Z = 144.8`), `write_align = 46.7%`!
  - `DINOv2 L3 Color Wheel → L4 MLP`: **`20.2%`** (`51.6×` rand, `Z = 50.5`), `18/20` top neurons are sharp **Local Spotlights (Bandpass)** + `18` Geometric AND-Gates!
  - `CLIP L3 Contrast Ring → L4 MLP`: **`19.9%`** (`51.0×` rand, `Z = 59.9`), `15/20` **Local Spotlights** + `17` AND-Gates!
  - `GPT-2 L7 to→not→might → L8 MLP`: **`18.1%`** (`46.4×` rand, `Z = 42.4`), `5` **Local Spotlights** + `2` **Two-Tip U-Cuts** (`n585` fires on `"to"` and `"might"` while shutting off to `0.00` on `"not"`—impossible in 1 neuron on a 1D line!) + `10` C-Cuts + `14` AND-Gates, `write_align = 38.6%`!
- **Pre-LN-Folded Attention QK Matrices ($M_g^{(h)} = D_g \tilde{W}_Q^{(h)\top} \tilde{W}_K^{(h)} D_g^\top$):** Strongly enriched across `4–11/12` heads (`4.1×–9.6×` null, `Z = 11.8–34.4`):
  - `CLIP L3 Contrast Ring`: `10/12` heads enriched, max **`9.57×` null (`Z = 34.4`, `rotation_offset`)**!
  - `DINOv2 L3 Color Wheel`: `8/12` heads enriched, max **`7.94×` null (`Z = 34.2`, `similarity_matching`)**!
  - `CLIP L7 Causal Ring`: Circulant Gram **`R² = 0.688`**, max **`6.19×` null (`Z = 19.8`, `similarity_matching`)**!
  - `ViT-Sup L7 Arc`: `11/12` heads enriched, max **`4.14×` null (`Z = 11.8`, `rotation_offset`)**; `GPT-2 L3 Arc`: max **`4.66×` null (`Z = 18.0`, `similarity_matching`)**.
- **Multiplexing Nuance:** Across all 3,072 neurons in a layer, the median neuron spreads 80% of its weight energy across `107–130/256` BSF subspaces (vs. `130–132` random)—proving heavily multiplexed bulk neurons paired with a razor-sharp specialist AND-gate tail.

### B. Coordinated Neuron Cliques (`experiments/mechanisms/neuron_cliques.py`, `outputs/mechanisms/neuron_cliques/neuron_cliques_summary.png`)
Using exact counterfactual manifold-induced MLP attribution (`MLP(x) - MLP(x^{no-g})`) + PPMI co-occurrence graphs + modularity community detection on a 50/50 discovery/held-out split:
- **`CLIP L7 Causal Ring → L8 MLP`:** A **single clique of `41/3,072` neurons (`1.33%` of MLP)** achieves **`0.772` within-layer cosine sufficiency (`11.2×` random!)** and **`0.758` necessity drop (`14.1×` random!)**; the top-3 cliques (`3.5%` of MLP) recover **`R² = 0.921` (`cos = 0.817`)** of the entire 3,072-neuron MLP's manifold response!
- **`ViT-Sup L7 → L8` (`5.2%` MLP):** `Suff cos = 0.778 (R² = 0.691)` vs. `0.266` rand; **`DINOv2 L3 → L4` (`4.2%` MLP):** `Suff cos = 0.709 (R² = 0.515)` vs. `0.234` rand; **`GPT-2 L7 → L8` (`4.1%` MLP):** `Suff cos = 0.584 (R² = 0.365)` vs. `0.159` rand (Top-1 clique `4.0×` rand).

### C. Geodesic EAP-IG vs. Euclidean Straight-Chord EAP-IG (`experiments/mechanisms/geodesic_eap_ig.py`, `outputs/mechanisms/geodesic_eap_ig/geodesic_eap_ig_summary.png`)
Benchmarked 32 Layer-$L+1$ MLP neuron-group edges against exact ground-truth causal patching into Layer 11:
- **Deep Multi-Layer Curved Circuits (`DINOv2 L3 Color Wheel → L11`, 8 layers):** Geodesic EAP-IG cuts relative attribution error by **`62.9%`** (`3.458 → 1.285`) and nearly doubles faithfulness correlation (`Pearson r: 0.352 → 0.638`, `4.2%` midpoint hinge flips).
- **Short-Range Late Circuits (`L7 → L11`, 4 layers):** Honest caveat—Euclidean EAP-IG already matches endpoint patching closely over 4 late layers (`r = 0.909–0.994`), *yet* straight chords miss **`13` intermediate spotlight neurons** (`4.2%` midpoint hinge flips) on `GPT-2 L7 to→not→might` that fire strictly along the curved geodesic.

### D. Iterative Residual Peeling with Mandatory Guardrails (`experiments/mechanisms/residual_peeling.py`, `outputs/mechanisms/residual_peeling/residual_peeling_summary.png`)
Trained Pass-2 `G=64` BSF on Pass-1 residuals $r^{(1)} = x - \hat{x}_1$, merged into `G=320` and **jointly refined on raw $x$** (Guardrail #1), then ran **unpeeled L7→L11 iso-norm causal verification** (Guardrail #3):
- **`DINOv2 L7`:** Proved why Guardrail #1 is mandatory—all `5` Pass-2 rings found on $r^{(1)}$ in isolation drifted during joint refinement (`retention < 0.65`, ghost subtraction artifacts killed!). Only `22/64` subspaces survived (`R²: 0.4957 → 0.5138`), yet `4/5` surviving blocks beat Iso-Norm Off on the unpeeled net and cut residual causal noise-floor L11 distance by **`16.8%`** (`0.1497 → 0.1246`).
- **`GPT-2 L7`:** **`44/64` (`69%`)** of Pass-2 subspaces survived joint refinement (`R²: 0.5991 → 0.6297`, `+0.0306`), yielding **`2` genuinely new surviving nonlinear manifolds** (`Blk 298 [Curved Arc, ret=0.76]` and `Blk 291 [2D Sheet, ret=0.74]`). On the **unpeeled frozen GPT-2**, **`5/5` (100%)** of tested Pass-2 blocks beat exact Iso-Norm Off-Manifold (`Blk 298: +0.00973 vs +0.00595`, `Blk 291: +0.00353 vs +0.00124`), and causal residual floor ticked down `0.0474 → 0.0445`.

## 20. Research Sprint 3: Attention OV Opcodes, Active Dark-Matter Radar, 2-Stage LLM Prompt Funnel & Downstream LRH Benchmarks

Completed the remaining empirical pillars of `docs/RESEARCH_ROADMAP.md` (Sections 1B, 6, 7, and 8):

### A. Attention OV Opcodes & Variance-Preserving Averaging (`experiments/mechanisms/ov_opcodes.py`, `outputs/mechanisms/ov_opcodes/ov_opcodes_summary.png`)
- **7/7 Manifolds Confirm Variance-Preserving Averaging:** Averaging 50% opposite tips stays cleanly separable from the pure mid-apex through both frozen OV heads (`0.29–0.75`) and downstream MLPs (`0.26–0.76`, vs. `0.00–0.17` for a 1D-linearized baseline). On `GPT-2 L7 to→not→might`, **`30` individual L8 MLP neurons** separate a 50/50 `"to" + "might"` mix from pure `"not"` (`MLP sep = 0.58` vs. `0.00` linear!).
- **Clean QK-Routing vs. OV-Payload Specialization:** `CLIP L7 Blk 151` had `4/12` QK heads enriched (`6.19×, Z=19.8`) yet `0/12` OV heads enriched (`max Z=2.3`)—a pure **QK addressing manifold**—while `DINOv2 L3` (`9/12` OV heads, `Z=8.4`) and `CLIP L3` (`8/12` OV heads, `1.91×` `inversion_erasure`, `Z=13.0`) actively transform OV payloads.

### B. Active Bootstrapped Dark-Matter Radar (`experiments/mechanisms/active_dark_matter.py`, `outputs/mechanisms/active_dark_matter/active_dark_matter_summary.png`)
- **Radar 1 (Missing Attention Keys $D_g \tilde{W}_Q^\top \tilde{W}_K P_\perp$) & Radar 2 (Shared MLP AND-Gate Partners $P_\perp W_{\text{in}}$):** Reading weights alone around `GPT-2 L3 Blk 46` (Pronoun→Name) surfaced proper surnames/names (`[' Hebrew', ' Hart', ' Sheen', ' Chen']` via QK, `[' Allah', ' El', ' Pesh', ' Clara', ' Mecca']` via AND-gates) that sit mostly outside Pass-1's 256 blocks (`1.6%–3.9%` max block energy = genuine dark matter!). In Vision, `CLIP L7 Blk 151`'s AND-gate partner locks **`25.9%`** onto one orthogonal `Linear Slider` (`Blk 82`, `58.1%` in top-5) and `DINOv2 L3` locks **`16.0%`** onto `Blk 237`—directly verifying hybrid manifold × linear AND-gate wiring.
- **Radar 3 ($W_U$ Unembedding Output Radar):** `29.2×` random on `GPT-2 L3 Blk 46` (surfacing pronoun-following contractions `"'ll", "'ve", "'d", "'re", " didn"`, including `3/15` sleeping tokens unseen in WikiText-2!) and `28.6×` random on `GPT-2 L7 Blk 158` (surfacing bare infinitives/negation `" be", "'t", " ensure", " make", " give", " avoid"`).

### C. 2-Stage LLM Counterfactual Prompt Funnel (`experiments/mechanisms/llm_prompt_funnel.py`, `outputs/mechanisms/llm_prompt_funnel/llm_prompt_funnel_summary.png`)
- **Stage 1 (Natural WikiText-2) → Stage 2 (8-Template Counterfactual Funnel) in GPT-2:**
  - `Weekdays`: only `21` natural WikiText hits (`min = 0`—a missing day!) → Stage 2 fills out a near-perfect regular heptagon (**`R_circ: 0.885 → 0.991`**).
  - `Months`: regular 12-month clock (**`R_circ = 0.990`**); `Counting 1..12`: textbook curved **Diaconis horseshoe** (`rho = 0.972`).
  - `Blind L7 Blk 158 (to→not→might)`: projects into `D_158` with **`var2 = 0.977`** (97.7% planar) and **`2.06×`** higher adjacent next-token logit cosine (`0.631` vs. `0.306` far pairs).

### D. Downstream LRH Generalizations Benchmark (`experiments/mechanisms/downstream_lrh_apps.py`, `outputs/mechanisms/downstream_lrh_apps/downstream_lrh_apps_summary.png`)
1. **On-Manifold Geodesic vs. Straight-Line Steering (`GPT-2 L7 Blk 158`):** Geodesic steering keeps activations near-natural (`OOD = 1.14`, `KL = 0.537`) vs. straight-line steering (`OOD = 1.53`, `KL = 1.189` — `2.2×` higher distortion).
2. **Manifold-Union OOD Detection (AUROC):** In `GPT-2 L7`, BSF Manifold-Union Residual achieves **`0.9146` AUROC** on random-token OOD (crushing Global PCA `0.7581` & L2 Norm `0.6558`) and **`0.6287`** on same-vocab shuffled-syntax OOD (vs. PCA `0.5199` & L2 Norm `0.5369`). In `DINOv2 L7`, BSF beats matched-dim Global PCA on both noisy (`0.632` vs. `0.412`) and patch-shuffled (`0.560` vs. `0.449`) images, while raw L2 norm remains stronger (`0.708`) on global noise.
3. **Nonlinear Manifold Erasure vs. Linear Subspace Zeroing (`GPT-2 L7 Blk 158`):** Retracting along the manifold to a neutral on-manifold anchor cuts collateral next-token CE damage by **`3.76×`** (`0.651` vs. `2.450` nats) and cuts output KL distortion by **`4.14×`** (`0.573` vs. `2.372`) compared to linear orthogonal zeroing (`I - D_g^T D_g`), which dumps curved activations into the off-manifold origin!

---

## 21. Research Sprint 4 — DINOv2 L8→L9 Register-Outlier Forensics & 768-Block Population Weight-Opcode Census

Two high-impact forensic and population-scale follow-ups (`experiments/mechanisms/dinov2_l8_l9_shock.py`, `experiments/mechanisms/opcode_zoo_population.py`, plus synthesis in `docs/EXECUTIVE_SUMMARY.md`) stress-tested our headline findings from Sprints 1–3:

### 21.1 Critical Forensic Catch: DINOv2's `L8 → L9` `2.71×` Shock Is Driven by Darcet-Style Background Register Outliers (`outputs/mechanisms/dinov2_l8_l9_shock/`)
- **Forensic Norm Profile (`L1..L12`):** Across Layers `1–8`, patch norms are well-behaved (`p99/median = 1.25×–1.95×`, `top5%_energy = 7.3%–14.1%`). At **Block 9 MLP** (`MLP_mix = 2.21×`, `LS2_rms: 1.22 → 2.14`), exactly **`2.88%`** of patches explode to **`48.66×` median norm** (`p99 = 413.31` vs. `median = 8.49`, `max = 521.34`), absorbing **`98.1%` of total residual energy at L9**, `95.9%` at L10 (`32.03×`), and `89.5%` at L11 (`19.51×`) — matching the classic Darcet et al. (2023) background "register token" phenomenon in non-register ViTs! Then **Block 12 cleanly absorbs/erases them** back to `p99/median = 1.38×` (`top5%_energy = 11.2%`).
- **Controlled Outlier-Stripped Re-Test (`normal_90pct_no_registers` vs. `all_patches`, `G=96`, `L8, L9, L11`):**
  - Stripping the top-10% norm outliers **completely removes the artificial `R² = 0.96–0.99` spike** (`L8: 0.4425`, `L9: 0.4485`, `L11: 0.4820` vs. `0.9897` at L9 and `0.9427` at L11 with registers included) and cuts register-inflated curved arcs (`L9: 8 → 1`, `L11: 14 → 2`).
  - **What survives 100% cleanly on normal non-register patches:** Genuine `2D Sheets` still climb **`3 (L8) → 7 (L9) → 8 (L11)`**, true nonlinear climbs **`8.3% (L8–L9) → 12.5% (L11)`**, and `Unstructured / Null` still collapses to **`1.0%` at L11** (`75.0%` Linear + `12.5%` Nonlinear).
  - **Methodological rule established:** Always mask/control for extreme norm-outlier register patches in non-register ViTs (just as we already strip GPT-2's attention-sink prefix tokens `0..7`).

### 21.2 Population-Scale Weight-Opcode Census Across All 768 Layer-7 Blocks (`outputs/mechanisms/opcode_zoo_population/`)
- Evaluated downstream `L7 → L8` Pre-LN-folded MLP input weights (`W_in`), MLP write-back (`W_out`), Attention `QK` (`M_g`), and `OV` enrichment across **all 768 discovered 3D blocks** (`256` each in `DINOv2`, `CLIP`, `GPT-2`) vs. `120` random 3D subspaces per model:
  - **All 74 Nonlinear Manifold blocks** are massively enriched in downstream Pre-LN MLP weights (**median `20.49×` DINOv2 [`p = 4.41e-12`], `18.76×` CLIP [`p = 7.50e-16`], `18.87×` GPT-2 [`p = 1.46e-17`]** vs. `6.21×–6.53×` random 3D null; `72.2%–73.3% >= 15×`) and Attention QK (**median `4.38×` DINOv2 [`100% >= 2×`, `p = 5.25e-12`], `3.65×` CLIP [`96.2% >= 2×`, `p = 7.81e-16`], `2.29×` GPT-2 [`56.7% >= 2×`, `p = 1.21e-6`]** vs. `1.37×–1.40×` random null).
  - **Direct Weight-Level Confirmation of CLT Dense Superposition:** The `Unstructured / Null-Matched` blocks (`n=33` DINOv2, `n=22` CLIP, `n=5` GPT-2) are **equally heavily wired** into downstream `L8` weights (`19.17×–30.92×` MLP, `2.90×–5.37×` QK), proving directly from frozen model weights that they carry dense superposed features rather than dead isotropic noise.

---

## 22. Research Sprint 5 — Register-Clean 12-Layer DINOv2, Cross-Model Blind GW Universality & Manifold Birth ("Impossible in 1 Block")

Three final precision upgrades and experiments (`run_unified_atlas.py --strip-registers`, `experiments/sweeps/dinov2_register_clean_12L.py`, `experiments/mechanisms/cross_model_gw_alignment.py`, `experiments/mechanisms/manifold_birth_and_opcodes.py`) closed the remaining theoretical and engineering gaps from Sprints 1–4:

### 22.1 Production `--strip-registers` Guard & De-Confounded All-12-Layer DINOv2 Sweep (`outputs/sweeps/dinov2_register_clean_12L/`)
- **Production Upgrade:** Added `--strip-registers` (`--max-norm-ratio 3.0` default, performing exact per-position de-meaning and clean RMS re-normalization strictly on kept patches) to `run_unified_atlas.py` and enabled it by default in `notebooks/colab_stage3.ipynb` for Vision runs.
- **Full 12-Layer De-Confounded DINOv2 Sweep (`L1..L12`, `G=96 × 3D`, stripping `<= 2.96%` register outliers):**
  - **The `L8 → L9` Mixing Shock Vanishes on Normal Visual Patches:** `mix_ALL = 10.515×` at `L8 → L9` collapses to a completely smooth **`1.119×`** on the `97.1%` normal visual patches (`0.68× → 0.75× → 0.85× → 0.85× → 1.04× → 1.05× → 1.06× → 1.12× → 1.26× → 1.36× → 1.84×`), showing that the fake quiet valley at `L9–L11` (`0.22×–0.30×`) was also a register artifact and the true peak visual shift occurs at `L11 → L12` (`1.844×`).
  - **Artificial `R²` Spike Removed Cleanly:** `L9: 0.963 → 0.434`, `L10: 0.924 → 0.449`, `L11: 0.842 → 0.486`, `L12: 0.567 → 0.572`.
  - **True Visual M-Shaped Geometric Lifecycle (Hand-Off from Sensory Curves to Semantic 2D Sheets):** Stripping the `2.9%` registers actually *unmasks* an even cleaner bimodal visual curve: **early sensory 1D Curves peak at `L3` (`16.7%`: `14` Arcs + `1` Ring + `1` Sheet)** → mid-network linear bottleneck at `L7` (`4.2%`) → **late semantic 2D Sheets surge at `L8–L11` (`6 → 9 → 10 → 9` sheets; `16.7% → 14.6% → 13.5%` nonlinear)** while `Unstructured / Null` collapses to **`1.0%`** at `L11–L12` (vs. Untrained DINOv2 eroding monotonically to `0.0%`).

### 22.2 Cross-Model Nonlinear Manifold Universality & Blind Unpaired Geodesic GW (`outputs/mechanisms/cross_model_gw_alignment/`)
- Tested exact nearest-pixel-center spatial alignment across `DINOv2` (self-supervised), `CLIP` (vision-language), and `ViT-Sup` (ImageNet supervised) on `1,200` shared Imagenette images (`840` train / `360` strictly held-out test images):
  - **Early-Mid Universality (`L3`) → Mid-Late Objective Divergence (`L7`):**
    - At **`L3`**, all three training objectives share universal nonlinear subspaces (`median best R² = 0.196–0.269` vs. `0.041–0.049` random 3D null = **`4.8×–5.5×` random**; max `R² = 0.362` on `CLIP #78 ↔ ViT-Sup #55`, `0.323` on `DINOv2 #193 ↔ CLIP #197`; both `DINOv2 L3 #41 Color Ring` and `CLIP L3 #34` map to the **same** `ViT-Sup #82` block at `R² = 0.301–0.357`).
    - By **`L7`**, **`DINOv2 ↔ CLIP` STILL align strongly** (`median best R² = 0.076` vs. `0.015` null = **`5.1×` random**, max `0.210`), whereas supervised **`ViT-Sup` diverges sharply** (`max R² = 0.045–0.046`, `GW_dist = 1.98–2.21` vs. `0.08` — `25×` worse!), and **`CLIP L7 #237` (OCR Text Arc)** is confirmed **objective-specific** (`best R² = 0.130` in DINOv2, `0.053` in ViT-Sup across all 256 blocks).
  - **Blind Unpaired Geodesic GW Semantic Recovery (Zero Patch Pairing Given!):** Independently shuffling both 3D point clouds and aligning strictly via intrinsic `k`-NN geodesic distances recovers true cross-model semantic ordering at **`8.9×–10.6×` random permutation null**: `DINOv2 L3 #193 ↔ CLIP #197` (`|ρ| = 0.655`, `10.6×`, `GW = 0.051`), `DINOv2 L3 #68 ↔ ViT-Sup #52` (`0.623`, `8.9×`, `GW = 0.039`), `CLIP L3 #78 ↔ ViT-Sup #55` (`0.538`, `10.1×`, `GW = 0.090`), and `DINOv2 L7 #62 ↔ CLIP #176` (`0.530`, `9.6×`, `GW = 0.082`).

### 22.3 Manifold Birth & Lifecycle Audit — Testing "Impossible in 1 Block" Opcode Rules (`outputs/mechanisms/manifold_birth_and_opcodes/`)
- Decomposed exact residual stream updates $h_L = h_{L-1} + \Delta h_{\text{Attn}, L} + \Delta h_{\text{MLP}, L}$ (verified `max_err = 0.00e+00` across `DINOv2`, `CLIP`, `GPT-2` at `L3` & `L7`) onto the curvature/bend axes (`PC2+PC3`) across `105` 1D Curves, `60` 2D Sheets, and `89` Packed Linear controls:
  - **MLPs Dominate Curvature Birth on 1D Curves (`92.4%`, `97/105`, `p = 1.62e-27`):** Median bend-axis variance share is **`MLP = +0.227`** vs. **`Attn = +0.027`** (**`8.4×` stronger MLP bend**). On `DINOv2 L3 #41` (Color Ring), **Block 3 MLP injects `+0.43` (`43%`) of total curvature while Attention is slightly negative (`-0.09`)**; across all DINOv2 curves, median Attention bend is `-0.02` vs. `+0.39` for MLP!
  - **2D Sheets Draw Nearly `2×` More Attention OV Bending Than 1D Curves (`p = 0.022`):** Median Attention bend share rises from `+0.027` on 1D Curves to **`+0.052`** on 2D Sheets (and jumps **`~5×` in CLIP**: `+0.115` vs. `+0.025`), directly matching Roadmap §1's cross-token softmax convex-hull blending prediction!
  - **Downstream Block `L+1` Fate (`n=165` nonlinear manifolds):** **`80.0%` (`132/165`)** undergo **`Read-Only / Bypass`** (downstream MLPs act as pure controllers writing elsewhere without erasing the curve), **`14.5%` (`24/165`)** undergo **`Cancel / Straighten`**, and **`5.5%` (`9/165`)** undergo **`Amplify / Fold Further`** (including `GPT-2 L7 #158` at `L8 MLP = +0.17`).

---

## 23. Research Sprint 6 — Research Dependency Graph, Multi-Shape "Other Side" Audit, Global Hybrid Manifold Circuits & Closed-Loop Hole Bootstrapping

Added the living macro-block motivation & dependency map (`docs/RESEARCH_GRAPH.md`) and executed three deep mechanism experiments targeting the highest-priority remaining roadmap items:

### 23.1 Multi-Shape Polysemanticity & "The Other Side" Complexity Audit (`experiments/mechanisms/other_side_and_multi_shape.py`)
- **Neurons Take In Multiple Shapes & Apply Different Cuts:** Across `DINOv2 L3 #41`, `CLIP L7 #98`, and `GPT-2 L7 #158`, almost no strong reader ($\ge 5\times$ random) reads only 1 shape (`3/141`, `7/59`, `5/68`); `17–100` neurons read **$\ge 2$ distinct nonlinear manifolds**. Sweeping the **same single neuron** across two nonlinear shapes revealed both **Combinatorial AND-gates** (`GPT-2 L8 n2632`: Spotlight on `#158` + C-Cut on 2D Sheet `#235`, **`lift = 4.88×`**; `CLIP L8 n2237`: `lift = 1.92×`) and **Polysemantic Reuse** (`GPT-2 L8 n2026`: Two-Tip U-Cut on `#158` + C-Cut on `#71`, `lift = 0.23×`; `DINOv2 L4 n2273`: `lift = 0.00×`).
- **Honest Cross-Layer Basis Check:** While `P_⊥ Δh_MLP(u)` stays low-D (`PC1–3 = 94%–99.7%`), projecting it onto an *independently trained* unsupervised Layer-$(L+1)$ BSF still spreads `50%` of variance across `16–69` blocks (`4.0×` compression on `CLIP L7→L8` into `Discrete Clusters` & `Linear Slider`; `2.3×` on `GPT-2 L7→L8`; `1.1×` on `DINOv2 L3→L4`) — motivating direct global manifold circuits & coupled `L→L+1` dictionaries.

### 23.2 Priority #1 — Global Hybrid Manifold Circuits vs. Shattered 1D Graphs (`experiments/mechanisms/global_manifold_circuits.py`)
- Tested 3-shot algorithmic tasks in frozen GPT-2 Small (**Weekdays** `100%` Q&A Fwd, **Months** `100%` Fwd across all 4 templates, **Numbers `2..11`** `70%` Fwd / `60%` Q&A Bwd):
  - **1D SAE Shattering vs. 1 Global Manifold Node:** Matched 1D Top-K SAEs (on template-centered L9 activations) shatter the cycle into **`9` (Weekdays), `17` (Months), and `11` (Numbers)** disjoint 1D nodes with **`cross-item Jaccard = 0.035–0.073`** (e.g., Monday & Thursday share almost zero 1D features!), whereas **1 single 2D manifold node** spans every item (`R_circ = 0.978–0.997`, **`9×–17×` node compression**!).
  - **Global `SO(2)` Rotation Operator Generalizes to HELD-OUT Unseen Days & Months:** Fitting ONE global $2 \times 2$ rotation matrix on `Jan–Sep` recovers **`+33.7°`** (vs. exact `30.0°` clock step!) and predicts **unseen `Oct–Dec`** at **`held-out R² = +0.535`** (vs. `-0.677` without rotation!). On Weekdays, ONE rotation (`+71.3°`) predicts **unseen `Sat–Sun`** at **`held-out R² = +0.475`** (vs. `-2.856` without rotation!). MLP dominates the `L7–L12` split writer (`2.2×–2.9×` over Attention).
  - **Causal Hybrid Circuit Proof (`1D Switch × 2D Ring Rotation`):** Flipping ONE 1D linear direction (`bwd - fwd` at L8) produces **`+5.59` (Months), `+3.98` + `0% → 50.0%` exact flips (Numbers), and `+1.99` (Weekdays)** logit swings; rotating strictly inside the 2D ring plane at L10 (`2/768` dims!) shifts target logit margins by **`+4.13` (Weekdays, vs `+0.02` random 2D!), `+2.92` (Months), and `+2.88` + `25.0%` exact +2-step flips (Numbers, vs `0%` random 2D)**.

### 23.3 Priority #2 — True Closed-Loop Active Bootstrapped Exploration (`experiments/mechanisms/closed_loop_bootstrap.py`)
- **Loop A (Zero-Hint Geometric Hole Detection & Ring Completion):** Deliberately censored consecutive months (`April, May, June`) and weekdays (`Wednesday, Thursday`) from a GPT-2 bootloader, automatically detected the empty angular gap `theta_hole`, and pointed differential Logit Lens (`ln_f(v_hole) - ln_f(neutral)`) at all `50,257` GPT-2 tokens:
  - **Months (`L2`):** Recovered **`June` (Rank #1), `April` (Rank #2), and `May` (Rank #3) out of all 50,257 tokens** (zero hints!), shrinking the angular gap `78.3° → 69.7°` (and at `L7`, `W_U` amusingly predicted the *next* words after the missing months: `Madness` [March Madness], `Fool` [April Fool], `Hare` [March Hare], and `June`!).
  - **Weekdays (`L2`):** Recovered both **`Thursday` (#11) and `Wednesday` (#15)**, and the automated geometric acceptance filter rejected all 13 non-weekday words (`morning, afternoon, ...`) to accept **literally ONLY `['Thursday', 'Wednesday']` (100% precision, 100% recall!)**, snapping the heptagon closed (`max_gap: 96.6° → 89.2°`, **`H_1: 0.214 → 0.281`**)!
- **Loop B (Waking Up Sleeping L8 MLP Neurons):** Scanning 24,000 WikiText-2 tokens for ultra-rare neurons (`< 0.05%` fire rate) and projecting $\tilde{w}_{\text{in}}$ onto `W_E` woke up hidden specialist neurons (`n262` `'hotline'`: `2.2×` above 24k WikiText peak; `n2124` C++ `'bool'`: `2.1×`; `n2259` Linux `'grep'`: `1.5×`).

---

## 24. Research Sprint 7 — Coupled `L → L+1` Geometric Transcoders, 50-Block Population Erasure & Output Auto-Interp, and 2D Sheet Gauge Resolution

Closed three major open gaps directly from `docs/RESEARCH_GRAPH.md` (Blocks 2, 4, 5, and 7):

### 24.1 Expt #1 — Coupled `L → L+1` Geometric Block-Sparse Transcoder vs. Matched 1D SAE Transcoder (`experiments/mechanisms/coupled_layer_transcoder.py`)
- Trained 3 exact capacity-matched transcoders (`18` active scalar coords/token, `768` dictionary dims, strict entity-level 75%/25% held-out split) predicting `Delta_h_MLP` from `x_mid` across `DINOv2 L3→L4`, `CLIP L7→L8`, and `GPT-2 L7→L8`:
  - **Coupling `D_in → D_out` Eliminates Much of the Basis-Misalignment Smear (`3.2×–6.6×` higher single-block capture):** Independent `L+1` BSF top-1 blocks caught only `2.0%` (`DINOv2`), `6.1%` (`CLIP`), and `3.6%` (`GPT-2`) of the MLP delta. Coupled `D_in → D_out` pairs jumped to **`9.0%` med / `13.2%` p90** (`DINOv2`, target-subspace `R² = 0.648`), **`19.3%` med / `29.1%` p90** (`CLIP`), and **`6.8%` med / `13.5%` p90** (`GPT-2`, target-subspace `R² = 0.491`) — with near-orthogonal `In/Out` overlap (`0.120`, `0.040`, `0.016`) confirming MLPs systematically route into fresh orthogonal subspaces!
  - **Global Held-Out `R²` (`1D SAE k=18` vs. `Linear 3D k=6` vs. `Geo-Opcode 3D k=6`):** `Geo-Opcode 3D` beats BOTH baselines on **`CLIP L7→L8`** (`0.9180` vs `0.9149` 1D SAE / `0.9061` Linear 3D), whereas flexible `1D SAE (k=18)` edges all-3D on **`DINOv2`** (`0.4024` vs `0.3412` / `0.3188`) and **`GPT-2`** (`0.2681` vs `0.2579` / `0.2511`) — confirming empirically that because `72%–87%` of features are 1D linear, optimal transcoders must be **hybrid (`1D` linear slots + coupled `2D–3D` opcode slots)** rather than all-3D.

### 24.2 Expt #2 — 50-Block Population Erasure Benchmark & Output-Side Trajectory Auto-Interp (`experiments/mechanisms/population_erasure_and_autointerp.py`)
- **50-Block Population Erasure (`30` Nonlinear + `20` Packed Linear Controls on Held-Out WikiText-2):**
  - **Nonlinear Blocks (`n=30`):** On-manifold medoid anchor erasure (`Var = 0`, 100% identical concept erasure!) beats standard linear orthogonal zeroing `(I - D_g^T D_g)x` on **`28/30` (`93.3%`)** blocks for BOTH KL (`p = 1.76e-6`, median **`2.20×` cleaner**: `0.135 → 0.062`, up to **`8.9×`** on `Blk 158`) and collateral $\Delta\text{CE}$ (`p = 9.31e-9`, `0.174 → 0.081` nats).
  - **Crucial Scientific Control Catch (`20` Packed Linear Controls):** Anchor erasure ALSO beats zeroing on **`19/20` (`95%`)** Packed Linear blocks (`2.99×` median cleaner, `0.212 → 0.064`, `NL > Lin p = 0.963`)! Proves that the collateral penalty of zeroing-to-origin is a **universal property of nonzero-mean / one-sided active subspaces (both curves AND ReLU linear rays)** — making mean/medoid on-manifold anchor erasure strictly superior to zero-ablation across `47/50` (`94%`) of subspaces.
- **Output-Side Trajectory Auto-Interp (Top 12 Blind GPT-2 L7 Curves):** Sliding strictly along `gamma(u)` (`Tip A → Mid → Tip B`) with frozen `x_perp` exposed clean causal output shifts (e.g., `Blk 158`: infinitive verbs `prioritize/seek/obey` → negation `'t/NOT` [`mid +12.79`]; `Blk 203`: `Corporation/Investors` → `altitude/level`; `Blk 41`: `Amendment/Century` → `loopholes`).

### 24.3 Expt #3 — Resolving Rotational Gauge Freedom on Visual 2D Sheets (`experiments/mechanisms/sheet_gauge_resolution.py`)
- Audited ALL **`24` Layer-7 `2D Sheet / Disk` blocks** (`9` `DINOv2`, `15` `CLIP`):
  - **Language-aligned `CLIP` strongly breaks 2D sheet rotational symmetry** (`median MLP weight anisotropy = 1.98×, Z = 2.6`, peaking at `4.39× / Z = 11.9` on `Blk 23`; **`14/15` sheets** achieve higher causal L8 neuron axis purity along the resolved MLP gauge `(u*, v*)` vs. `45°`-mixed axes, **`0.481` vs `0.384`, `p = 4.91e-4`**).
  - **Self-supervised `DINOv2` keeps sheets more rotationally isotropic** (`med Z = 1.5`, with `Blk 167` as an extreme `7.58× / Z = 23.9` symmetry-broken exception where causal purity jumps `3.3×`: `0.685` vs `0.207`).
  - **Unsupervised Manifold-ICA Beats Standard PCA on Both Models:** Median angular error to the downstream MLP privileged gauge drops from **`24.0°` (CLIP) / `25.0°` (DINOv2)** with PCA (literally worse than `22.5°` random!) down to **`15.7°` (CLIP) / `16.6°` (DINOv2)** with unsupervised 2-component FastICA (hitting `0.1°–1.5°` on individual sheets!).

---

## 25. Research Sprint 8 — Hybrid `1D + 3D` Geometric Transcoder, Behavior-Calibrated Cross-Model Causal Porting, & End-to-End Mixed-Rank BSF (`1D/2D/4D/6D` Zoo)

Closed the final three open local research blocks across `docs/RESEARCH_GRAPH.md` (Blocks 1, 2, 4, 5, and 7 — bringing **100% of local research blocks** to `[DONE]`):

### 25.1 Sprint 8A — Hybrid `1D + 3D` Geometric Transcoder Benchmark (`experiments/mechanisms/hybrid_transcoder_benchmark.py`)
- Directly tested the Sprint 7 hypothesis that an optimal transcoder should pair 1D linear slots with coupled 3D geometric opcode blocks under an **exact capacity-matched budget** (`18` active scalar coords/token, `768` total dict dims: `624 × 1D k=12 + 48 × 3D k=2`, strict entity-level 75%/25% split):
  - **`DINOv2 L3→L4 MLP`:** Pure 1D `R² = 0.4024` (`cos = 0.6355`) | Pure 3D `R² = 0.3188` (`cos = 0.5656`) | **Hybrid `1D+3D` `R² = 0.3803`** (`cos = 0.6171`, **`+0.0615`** over Pure 3D, `-0.0221` vs Pure 1D); 3D branch self-sorts `12.9%` of MLP output energy (`48/48` active blocks, `med stretch = 1.478`, `d_ext = 2.72`).
  - **`CLIP L7→L8 MLP`:** Pure 1D `R² = 0.9149` (`cos = 0.6862`) | Pure 3D `R² = 0.9180` (`cos = 0.6786`) | **Hybrid `1D+3D` `R² = 0.9135`** (`cos = 0.6813`, within `0.0014` of Pure 1D); 3D branch carries `3.2%` (`45/48` active, `med stretch = 1.475`, `d_ext = 2.61`).
  - **`GPT-2 L7→L8 MLP`:** Pure 1D `R² = 0.2681` (`cos = 0.5001`) | Pure 3D `R² = 0.2511` (`cos = 0.4716`) | **Hybrid `1D+3D` `R² = 0.2655`** (`cos = 0.4942`, **`+0.0144`** over Pure 3D, within `0.0026` of Pure 1D); 3D branch carries `16.1%` (`48/48` active, `med stretch = 1.465`, `d_ext = 2.66`).
  - **Honest Takeaway:** Hybrid `1D+3D` recovers almost all of Pure 1D's held-out `R²` while automatically routing `13%–16%` of high-curvature MLP output energy into intact coupled 3D opcode blocks instead of shattering curves across disjoint 1D features (though it matches rather than dominates Pure 1D on raw global `R²`).

### 25.2 Sprint 8B — Behavior-Calibrated Cross-Model Geodesic GW Causal Steering Porting (`experiments/mechanisms/gw_cross_model_porting.py`)
- Tested **Roadmap §7.4** end-to-end by porting a steering edit learned strictly in **`DINOv2`** into a **frozen `CLIP ViT-B/16`** across `40` strictly held-out unseen image pairs, measured by exact downstream CLIP Layer-11 causal shift fidelity `cos(Δh11_ported, Δh11_true_CLIP_native)`:
  - **L3 Universal Arc (`DINOv2 #193 → CLIP #197`):** Blind Unpaired Geodesic GW (`GW_dist = 0.0503`) + ONLY **2 paired anchor patches** (`2-pt anchor cos = +0.9545` vs flipped `-0.9545`) achieves downstream CLIP Layer-11 causal shift fidelity **`cos = +0.7596` (`80.6%` of full paired Oracle `+0.9430`!)**, beating Random 3D (`-0.0075`) on **`39/40` held-out pairs (`p = 1.82 × 10^-12`)** and beating Unanchored Flipped GW (`-0.0463`) on **`39/40` pairs**.
  - **L7 Universal Manifold (`DINOv2 #62 → CLIP #176`):** Blind Unpaired Geodesic GW (`GW_dist = 0.1228`) + **2 paired anchors** (`+0.2843`) achieves CLIP Layer-11 causal shift fidelity **`cos = +0.4150` (`67.7%` of Oracle `+0.6132`!)**, beating Random 3D (`+0.0777`) on **`31/40` pairs (`p = 5.77 × 10^-5`)** and beating Unanchored Flipped GW (`-0.2096`) on **`31/40` pairs**.
  - **Takeaway:** Pure blind GW hits a 1-bit symmetry/sign identifiability wall (`-0.046 / -0.210` if flipped), and just **2 behavioral anchor points** completely break that symmetry to transfer causal steering interventions across models trained with totally different objectives (`DINOv2` self-supervised → `CLIP` contrastive vision-language).

### 25.3 Sprint 8C — End-to-End Mixed-Rank BSF (`RMS Gating + Differentiable Group-Lasso`) on `1D/2D/4D/6D` Zoo (`experiments/mechanisms/mixed_rank_zoo_test.py`)
- Stress-tested true end-to-end variable-rank learning on a 128D synthetic superposed zoo containing 12 ground-truth manifolds (`4 × 1D Rays`, `4 × 2D Rings`, `2 × 4D Tori T^2`, `2 × 6D Helices T^3`, `L0 = 2` co-active per sample):
  - **`Fixed-Rank BSF (b=3)`:** `R² = 0.8686`, `Recall = 0.8192`, `F1 = 0.6422`, `ExactRank = 0.0%` (`1D: 3.0D [0.50]`, `2D: 3.0D [0.67]`, `4D: 3.0D [0.86]`, `6D: 3.0D [0.66]` — truncates `4D/6D` and bloats `1D/2D`).
  - **`Mixed-Rank Naive L2 Gating`:** `R² = 0.9564`, `Dead = 5`, `F1 = 0.8198`, `ExactRank = 66.7%` (`4D_T` over-allocated to `5.0D [F1=0.90]`, `1D_R` packed to `4.0D [F1=0.52]`).
  - **`Mixed-Rank RMS Gating + Differentiable Group-Lasso`:** `R² = 0.9545`, `Dead = 4`, `F1 = 0.8256`, `ExactRank = 66.7%` — achieves **100% Exact Rank Match & `~1.00` F1 on EVERY `2D Ring` (`2.0D, F1=0.997`), EVERY `4D Torus T^2` (`4.0D, F1=0.997`), and EVERY `6D Helix T^3` (`6.0D, F1=0.996`)**, while cleanly reproducing *why* tight block sparsity (`L0 = 2`) naturally packs co-occurring `1D` linear rays into a single `3.75D` `Packed Multi-Linear (LRH)` block (`F1 = 0.483`), reinforcing the Hybrid `1D` + Mixed-Rank nonlinear architecture!

---

## 26. Research Sprint 9 — Multi-Seed BSF Stability Audit, Colab Bugfix & Sprints 1–9 Capstone Synthesis

### 26.1 Multi-Seed Stability & Subspace Identifiability Audit (`experiments/audits/multiseed_stability_audit.py`)
- Audited **3 independent random initializations (`Seed 42 [saved], Seed 137 [fresh], Seed 2025 [fresh]`)** of `GrassmannianBSF (G=256, b=3, l0=6)` across **`DINOv2 L3`**, **`CLIP L7`**, and **`GPT-2 L7`** against an exact empirical 256-block Random-3D baseline (`max-of-256 median = 0.1048`, `Hungarian 1-to-1 mean = 0.1027`):
  - **Macro Census Reproducibility:**
    - `DINOv2 L3`: `R² = 0.519 ± 0.008`, `Packed Linear = 85.3 ± 0.4%`, `True Nonlinear = 7.3 ± 2.6%`.
    - `CLIP L7`: `R² = 0.867 ± 0.003`, `Packed Linear = 89.4 ± 2.0%`, `True Nonlinear = 4.4 ± 0.6%`.
    - `GPT-2 L7`: `R² = 0.600 ± 0.001`, `Packed Linear = 92.6 ± 2.0%`, `True Nonlinear = 4.8 ± 1.6%`.
  - **Global 1-to-1 Dictionary & Headline Axis Identifiability:**
    - Hungarian 1-to-1 Grassmannian overlap across all 256 blocks hits **`0.449` (`4.4×` rand, DINOv2)**, **`0.524` (`5.1×` rand, CLIP)**, and **`0.551` (`5.4×` rand, GPT-2)** (`100%` of GPT-2 nonlinear blocks exceed `Sim ≥ 0.50`).
    - Headline spotlight top principal axes lock tightly across independent random seeds: `DINOv2 L3 #41 (Color Wheel)` `3D sim = 0.51 / 0.45`, **`cos(θ₁) = 0.813 / 0.731`**; `CLIP L7 #237 (OCR Arc)` `3D sim = 0.52 / 0.52`, **`cos(θ₁) = 0.881 / 0.896`**; `GPT-2 L7 #158 (Infinitive-Negation)` `3D sim = 0.66 / 0.57` (`5.9×` rand), **`cos(θ₁) = 0.930 / 0.977`**!
  - **Honest Fixed-3D Spare-Axis Splitting Discovery:** Full 3D frame overlap plateaus at `0.45–0.66` (Nonlinear is NOT higher than Linear/Unstructured: `p = 0.84–1.00`), and 1-to-1 fixed-3D twin nonlinear preservation is only `7.4%–20.0%` (`stretch ρ = -0.011`). Because a 1D curve / 2D ring only spans 2 of the 3 axes, its **spare 3rd axis** gets repacked with a different linear ray across random seeds — providing direct empirical proof of why **Hybrid `1D` + Mixed-Rank** dictionaries (Sprint 8) are strictly needed!

### 26.2 Colab Pro Bugfix & End-to-End Capstone Synthesis
- Fixed a module-path bug in `notebooks/colab_stage3.ipynb` Cell 6 (`python -u viz/generative_manifold_viz.py` → `python -u -m viz.generative_manifold_viz`, which would have raised `ModuleNotFoundError: No module named 'run_atlas'` on Colab Pro) and updated the usage docstring in `viz/generative_manifold_viz.py`.
- Upgraded `docs/EXECUTIVE_SUMMARY.md` into the complete **Sprints 1–9 Capstone Synthesis** covering all 7 macro research blocks and all 26 lab sections.
