# First-Principles Periodic Table of Neural Geometries & Frontier Hypotheses

> **Purpose:** Companion catalog to [GRAND_VISION.md](GRAND_VISION.md). Keeping detailed mathematical predictions, shape optimality proofs, and specific circuit hypotheses here prevents the high-level 5-stage Decompilation vision from getting drowned out, while giving us a **principled first-principles playbook** for *what* to hunt for in frontier models (and *why* 1D LRH misses it).

---

## 1. The Two-Sided Squeeze: Why Only Certain Shapes Survive Gradient Descent

Before listing what *can* exist, notice why Transformers don't build arbitrary exotic manifolds:
1. **Squeeze From Below (Task & Symmetry Requirements):** Some concepts mathematically *cannot* live on a 1D line without breaking continuity, equivariance, or single-neuron readability (e.g., cycles need `S^1`, range queries benefit from a 2D horseshoe, 3D rotations require `SO(3)`).
2. **Squeeze From Above (Factorization + ReLU Curse of Dimensionality):** Tiling a `d`-dimensional curved manifold with ReLU half-space cuts costs $O(k^d)$ neurons. Whenever a high-dim structure *can* be factored into independent orthogonal parts (e.g., `day_of_week` + `time_of_day` -> `S^1 ⊕ S^1` instead of one tangled `4D` `T^2`), gradient descent aggressively factors it!

### Provable Optimality Targets (Gradient Descent + Weight Decay)
- **Static Neuron-Count Optimality:** On a 1D line, a single ReLU neuron can only compute a one-sided ramp (`3` neurons needed for a range spotlight `[a, b]`; `2` for an extremes U-cut). Bending the line into a 2D semicircle/horseshoe cuts neuron cost **2x–3x** (`1` neuron suffices for *any* range or extremes cut!). On a cyclic task (`mod N`), `S^1` cuts cost by **$O(N)$**.
- **Dynamic Implicit Bias (L2 Weight Decay / Margin):** Under SGD/AdamW with weight decay, networks converge to minimum-norm / maximum-margin solutions (already proved for `S^1` Fourier rings in modular arithmetic — Gromov 2023, Morwani et al. 2024). Extending minimum-norm proofs to **horseshoes (`RANGE_CUT`)** and **factorization (`S^1 ⊕ S^1` over `T^2`)** gives a formal mathematical explanation of *why* these exact shapes appear.
- **Anomaly-Driven Discovery:** Once this Periodic Table is established, **any discovered manifold that falls outside the table is an automatic high-priority scientific anomaly** pointing toward an irreducible high-dim circuit.

---

## 2. The Complete First-Principles Periodic Table (8 Fundamental Families)

Working backwards from **Group/Lie Theory, Information Geometry, Tropical/Convex Geometry, Riemannian Geometry, and Dynamical Systems**, here are all fundamental geometric primitives a neural network can be forced to build — and the concrete frontier behaviors each predicts:

| # | Geometric Family | Mathematical Origin | Why 1D LRH / Factorization Breaks | Concrete Frontier-Model Behaviors to Hunt | Current Evidence / Status |
|---|---|---|---|---|---|
| **1** | **Linear Rays & Orthogonal Trees** (`ℝ₊^k`, simplicial cones) | Linear algebra, sparse coding, orthogonal tree embedding | *(Actually linear!)* Hierarchies (`animal -> mammal -> dog`) embed as nested orthogonal sums (`v_parent + Δ_child`), not curved loops. | Independent attributes, taxonomic ontologies, binary flags/switches (`is_backward`, `is_refusal`). | **Proven (`70%–93%` of Transformer subspaces; Park et al. 2024).** |
| **2** | **Bounded Curves, Horseshoes & Helices** (`[0,1] ↪ ℝ²/ℝ³`) | Moment curves `(t, t², t³)` + **Tropical Geometry** (hyperplane cuts) | Straight lines cannot do 1-neuron range spotlights, 1-neuron extremes U-cuts, or variance-preserving Attention OV averaging. | Ordered scales: counting/magnitude, historical years, code nesting depth, confidence/certainty, spatial 1D distance, sentiment intensity. | **Proven across Vision & GPT-2 (`92.4%` MLP-born; Spotlight/U-Cut/OV verified).** |
| **3** | **Abelian Cyclic Groups & Flat Tori** (`S¹`, `Z_n`, `T^k`) | **Abelian Lie / Fourier Rep Theory** (`SO(2)` irreps) | Wrap-around periodicity has no endpoints; `T²` only stays irreducible when two phases interact nonlinearly (otherwise factors as `S¹ ⊕ S¹`). | Calendars, clocks, modular arithmetic, musical pitch × octave (`T²`), poetic meter/rhythm, cyclic game states. | **Proven (`S¹` rings + global `SO(2)` rotation & zero-hint hole completion; `0` entangled `T²` in small models).** |
| **4** | **Non-Abelian Lie Groups & Homogeneous Spaces** (`S²`, `SO(3)`, `SE(3)`, `RP²`, `S_n`, `A_5`) | **Non-Abelian Lie Theory & Schur's Lemma** (smallest faithful irreps have `dim >= 3`) | **Mathematically non-factorizable** without singularities (gimbal lock / Hairy Ball Theorem; non-commutative `AB != BA`). | **3D mental rotation & world simulation**, globe geography (`S²`), 3D camera/gaze/lighting, non-commutative permutation tracking (cup-swapping, Rubik's cube). | **Open Frontier Hypothesis** — test in 3D vision / robotics / VLA / frontier multimodal LLMs! |
| **5** | **Belief-State Simplices & Statistical Manifolds** (`Δ^{K-1}`, Fisher-Rao / Fractal Attractors) | **Information Geometry (Amari)** & Bayesian HMM filtering | Probability distributions over `K` mutually exclusive hidden states satisfy `sum p_i = 1, p_i >= 0` -> coupled `(K-1)`-simplex with nonlinear Bayesian updates. | **Latent world tracking**, **Theory of Mind** (*"what Alice thinks Bob knows"*), hypothesis elimination (detective/diagnostic reasoning), **deception / dual-state tracking** (true state × user's false belief). | **Validated in toy HMM Transformers (Shai et al. 2024); HUGE untested wedge in frontier LLMs!** |
| **6** | **Game-Theoretic Equilibria, Pareto Surfaces & Strategic Cycles** | **Game Theory**, Replicator Dynamics, Multi-Objective Optimization | Competing objectives form curved **Pareto trade-off surfaces**; non-transitive strategic dominance (`A > B > C > A`) forms **cyclic flows** on a simplex with no 1D ordering. | Helpfulness vs. harmlessness vs. conciseness frontiers, strategic negotiation, bluffing/adversarial play, sycophancy trade-offs. | **Open Frontier Hypothesis** — strong safety & alignment relevance! |
| **7** | **Hyperbolic Hierarchies & Graph Metric Embeddings** (`ℍ^d`, curved sheets) | **Riemannian / Hyperbolic Geometry** (Poincaré ball) | Exponentially branching trees & relational graphs need `O(N)` Euclidean dims vs. low-dim negatively curved surfaces. | Deep code ASTs (depth × sibling layout), dense relational knowledge graphs, multi-hop causal maps. | **Open Frontier Hypothesis** — inspect curved 2D/3D+ sheets in late LLM/SigLIP layers! |
| **8** | **Dynamical Attractors, Bifurcations & Phase-Space Flows** (`x_{L+1} = F_L(x_L)`) | **Dynamical Systems & Bifurcation Theory** | Reasoning evolves across depth & Chain-of-Thought via attractor basins, saddle-point decision flips, and limit cycles — invisible to single-layer static snapshots. | Mode-switching (code/chat/refusal), "aha!" mid-CoT phase transitions, working-memory slot allocation, iterative verification loops. | **Open Frontier Hypothesis** — Stage 5 dynamical depth-flow module! |

---

## 3. Working Backwards: How This Catalog Drives Concrete Experiments

Instead of fishing blindly in a 70B model or only testing toy calendar loops, the Periodic Table turns mechanistic interpretability into **hypothesis-driven physics**:

1. **Test 1 — Belief-State & Theory-of-Mind Simplex Probe (Family 5):**
   - *Prediction:* Prompts tracking uncertainty over 3–4 mutually exclusive hidden states (or false-belief Sally-Anne Theory-of-Mind variants) will form a **curved 2D/3D simplex `Δ²`/`Δ³`** in mid-layers of `Gemma-2` / `Llama-3`, where Bayesian evidence updates act as geometric flows across the simplex — something 1D SAE probes shatter into incoherent per-word features.
2. **Test 2 — Non-Commutative Permutation & 3D Rotation Probe (Family 4):**
   - *Prediction:* A task obeying non-abelian group structure (e.g., tracking 3-object swaps `S_3` or 3D orientation `SO(3)` in a VLM / 3D world model) *must* produce an **irreducible 3D+ subspace** that cannot be factored into 1D/2D blocks without losing causal fidelity.
3. **Test 3 — Safety Trade-Off Pareto Surface & Deception Dual-Manifold (Families 5 & 6):**
   - *Prediction:* Instead of a single 1D "refusal direction" or "honesty direction", nuanced safety decisions (dual-use requests, deceptive alignment, sycophancy under user pressure) live on a **2D/3D Pareto / belief surface** — where **Control Barrier Functions** in intrinsic coordinates can enforce safe boundaries far more cleanly than blunt 1D linear steering.
4. **Test 4 — First-Principles Anomaly Audit (Stage 1 + Stage 4 CEGIS):**
   - Run the clean v2 **Hybrid `1D + Mixed-Rank` Atlas** on a frontier model, filter out Families 1–3 (`Rays`, `Horseshoes`, `Rings`), and **rank every surviving higher-dim anomaly by unexplained weight residual (`W_res`)** — directly surfacing genuinely unexpected geometric circuits!

---

## 4. Idea Parking Lot (Future Threads to Revisit)
- **SigLIP L7 `20.3%` Surge Investigation:** Check our already-saved Colab COCO checkpoints to see whether SigLIP's `79` `Curved 3D+` blocks are true coupled visual manifolds (Family 4/7) or unpruned `var_thresh=0.06` packing.
- **Partial-Action & Skip-Layer Neuron Communities:** Formalize sub-neuron cut graphs across non-adjacent layers (`L -> L+k` via `BYPASS_NOP`), extending Goodfire-style neuron communities beyond whole-neuron within-layer clustering.
- **Executable Reverse-RASP Benchmark:** Decompile one full small Transformer task (or one real GPT-2 circuit) into typed Geometric IR, delete `W_res`, and plot the first **MDL Rate-Distortion Completeness Curve** (`Coverage_W` + Replacement Loss vs. IR bit-length).
