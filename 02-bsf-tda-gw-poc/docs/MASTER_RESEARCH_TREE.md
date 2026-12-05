# Geometric Neural Decompilation — Master Research Tree

> **One single living home for the entire research program.**
> Read top-down for the **pure Big Picture** (Zoom Level 0–1). Click any collapsible `<details>` branch to zoom into detailed engineering specs, mathematical bridges, frontier hypotheses, and completed empirical links — all ranked by priority (`P0` → `P3`).
>
> *(For the empirical lab results report only, see [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).)*

---

## Zoom Level 0 — The North Star (Big Picture)

**Thesis:** A Transformer's frozen weights `W` are compiled machine code running on a **severely restricted Instruction Set Architecture (ISA)** (linear maps, ReLU/GELU half-space cuts, LayerNorm, Attention QK bilinear forms, Attention OV convex averages, residual additions). Because this ISA is so constrained, optimization converges on a **small, finite Periodic Table of geometric data types** in the residual stream and **reusable geometric opcodes** acting on them.

**Goal — Geometric Neural Decompilation:** Lift raw frozen weights `W` into a **typed, executable, human-readable Intermediate Representation (Geometric IR)** — measured on an **absolute `0% → 100%` Weight-Accounting scale** against the frozen weights themselves (`W = W_decompiled + W_res`).

```mermaid
flowchart TD
    M["Frozen Weights W + Diverse Corpus"] --> B1

    B1["Branch 1 [P0]: Unsupervised Type Recovery (Blind Atlas + Searchable DB)"]
    B2["Branch 2 [P1]: Opcode ISA, Periodic Table and Optimality Theory"]
    B3["Branch 3 [P1]: Lifting, Manifold SAEs and Program Synthesis (Geometric IR)"]
    B4["Branch 4 [P1]: Neptune Weight-Constraint Bootstrap (CEGIS, Redundancy, Weight Accounting)"]
    B5["Branch 5 [P2]: Dynamics, Type-Safe Grafting, Frontier Manifolds and Control"]

    B1 --> B2
    B1 --> B3
    B2 --> B3
    B3 --> B4
    B3 --> B5
    B4 -->|"Counterexample x* closes dark-matter loop"| B1
    B4 --> B5
```

---

## Zoom Level 1 — Priority Queue & Master Index

**Priority Key:** `P0` Build/Fix Immediately (Foundation) · `P1` High-Leverage Next Core Milestones · `P2` Paper / Frontier Wedges · `P3` Long-Term Moonshots  
**Status Key:** `[DONE]` Proven locally · `[PARTIAL]` Prototyped / needs scale or clean rewrite · `[NEXT]` Ready to build · `[IDEA]` First-principles hypothesis · `[AI-SUGGESTED]` Unadopted AI idea (tucked in `<details>` only until you adopt or delete it)

| Priority | Item | Branch | Status | Why Now |
|---|---|---|---|---|
| **`P0`** | Clean from-scratch Stage-1 Engine (`Hybrid 1D + Mixed-Rank` + Continuous Curvature Scanner) | `1.1–1.3` | `[NEXT]` | Fixes fixed-3D seed splitting & scanner threshold sensitivity; foundation for everything else. |
| **`P0`** | Automated Natural-Prior Viz + VLM/LLM Auto-Hypothesizer → **Searchable Atlas DB (CSV/JSON)** | `1.4` | `[PARTIAL]` | Turns raw point clouds into a cross-layer queryable dictionary for all downstream branches. |
| **`P1`** | **4-Part Absolute Weight-Accounting Benchmark (`W_res`, `‖W_res‖_op`, Replacement, MDL)** | `4.1` | `[NEXT]` | Gives an absolute `0% → 100%` completeness meter for decompilation & triangulation. |
| **`P1`** | Scale **2-Anchor Geodesic GW Causal Steering Porting** (`Vision` all-blocks + `LLM → LLM`) | `5.2` | `[PARTIAL]` | Strongest standalone main-track paper wedge (`81%` Oracle already shown on `DINOv2 → CLIP`). |
| **`P1`** | Real-Activation **Manifold-Aware SAE** (deterministic intrinsic coord bottleneck) | `3.1` | `[PARTIAL]` | Direct answer to Engels et al.; fixes 1D SAE cycle shattering & fixed-3D splitting. |
| **`P1`** | Inspect `SigLIP L7` `20.3%` COCO `Curved 3D+` surge & SD-VAE galleries | `1.5` | `[NEXT]` | Checkpoints already exist from Colab Pro; tests whether `Curved 3D+` is real or `6D` packing. |
| **`P2`** | **Geometric IR + Program Synthesis** (Lift one real circuit + `Stitch`/MDL + E-Graphs) | `3.2–3.3` | `[IDEA]` | First executable *Reverse-RASP* decompilation prototype on a real pretrained circuit. |
| **`P2`** | **Weight-Bootstrapped Redundancy & Synergy Detection (PID + Joint Ablation)** | `4.3` | `[IDEA]` | Solves the Hydra/backup-circuit effect before running causal ablations. |
| **`P2`** | **Frontier Periodic Table Probes** (Belief-State Simplices, Theory of Mind, `S²/SO(3)`, Pareto Safety) | `2.3 / 5.3` | `[IDEA]` | Hypothesis-driven hunt for irreducible `3D+` manifolds where 1D LRH mathematically fails. |
| **`P2`** | **Partial-Neuron & Skip-Layer (`L → L+k`) Coordination + Optimality Proofs** | `2.1–2.2` | `[PARTIAL]` | Formalizes exact allowed opcodes & proves minimum-norm gradient-descent optimality. |
| **`P3`** | **Multi-Step CEGIS Neptune Triangulation** (Draining `W_res` for hidden/safety tendencies) | `4.2` | `[PARTIAL]` | Iterative backward/forward weight-constraint synthesizer for unelicited dark matter. |
| **`P3`** | **Type-Safe Weight-Level Grafting** (`ε`-Bisimulation module swap across models) | `5.2` | `[IDEA]` | "Stack Overflow copy-paste" of compiled IR blocks between different Transformers. |
| **`P3`** | **Dynamical Systems Depth Flow & Manifold Control Theory (CBFs)** | `5.1 / 5.4` | `[IDEA]` | Continuous layer-flow attractors/bifurcations & drift-proof safety barriers on semantic manifolds. |

---

## Zoom Level 2 & 3 — Full Expandable Research Tree

### Branch 1 — Unsupervised Type Recovery ("Memory Layout of the Residual Stream") `[P0 | PARTIAL]`
*Discover every linear and nonlinear structure across every layer without pre-selecting concepts, verify causality, compile invertible coordinates, and index into a Searchable Atlas DB.*

<details>
<summary><b>Expand Branch 1: Core Engine Architecture, Sub-Tasks & Completed Evidence</b></summary>

#### 1.0 Clean From-Scratch Core Engine Dataflow (`Experiment 1`)
```mermaid
flowchart TD
    M["Frozen Transformer (ViT or LLM)"] --> RAW["Raw Activations (N_ent, N_pos, d)"]
    RAW --> HYG["Hygiene: Drop Sinks/CLS -> Strip Register Outliers (<=3x med) -> Sub mu_pos -> Global RMS"]
    HYG --> DICT["Hybrid 1D + Mixed-Rank BSF (Polar SVD Retraction + RMS Gating + Group-Lasso)"]
    DICT --> SCAN["Null-Calibrated Scanner: Diversity -> FPS + Hollow-Shell Null + k-Ray Imposter Filter + Continuous Curvature"]
    SCAN --> CHART["Chart Compiler (Circle/Curve/Sheet + Manifold-ICA) + Post-Step Iso-Norm Causal Check"]
    CHART --> VIZ["Natural-Prior Viz (SD-VAE/MACO + Mahalanobis) + LLM Auto-Hypothesizer"]
    VIZ --> DB["Searchable Atlas DB (CSV/JSON): Verified Types + Coords + Labels"]
```

#### Sub-Branches
- **`1.1` `[P0 | DONE -> REWRITE]` Data Hygiene & Forensic De-Confounding:**
  - Skip attention sinks (`pos 0..7` LLMs) & CLS/registers; strip register outliers (`<= 3x` med — caught DINOv2 `L9–L11` `2.7%–2.9%` patches holding `98%` variance on both Imagenette & COCO, unmasking the clean M-shaped visual lifecycle); subtract `mu_pos`; global RMS normalize.
  - *Existing refs:* `experiments/mechanisms/dinov2_l8_l9_shock.py`, `experiments/sweeps/dinov2_register_clean_12L.py`.
- **`1.2` `[P0 | PARTIAL]` Hybrid `1D + Mixed-Rank` Orthonormal De-Superposition:**
  - *Why upgrade from fixed `b=3`:* Sprint 9 3-seed audit proved fixed-3D recovers macro censuses (`R² std <= 0.008`) and principal axes (`cos(θ₁) = 0.73–0.98`), but spare 3rd axes repack across seeds (`7%–20%` standalone twin preservation).
  - *Solution validated synthetically:* `Mixed-Rank RMS Gating + Differentiable Group-Lasso` hit **100% exact rank & `~1.00` F1 on EVERY `2D Ring`, `4D Torus`, and `6D Helix`** (`experiments/mechanisms/mixed_rank_zoo_test.py`). **Next:** run on real activations + pair with dedicated `1D` linear slots!
- **`1.3` `[P0 | PARTIAL]` Continuous, Imposter-Hardened Geometry Scanner:**
  - Null-calibrated `H_0 + H_1 + H_2` + generalized `k`-ray linear-cone filter (caught `94%–100%` starbursts & `80%` of CLIP L11 raw arcs as linear imposters; `8/8` synthetic calibration).
  - *Fix needed in clean v2:* Replace brittle hard threshold cutoffs (which disagreed `10.7%` vs `32.9%` between fast `H_1` and full `H_2` on DINOv2 L3) with a **continuous curvature/nonlinearity score** calibrated against iso-norm causal sensitivity.
- **`1.4` `[P0 | NEXT]` Automated Natural-Prior Interpretation → Searchable Atlas DB (CSV/JSON):**
  - *Already built:* Nearest-real patch/token filmstrips, YCbCr-MACO + Mahalanobis (`viz/manifold_interpreter.py`), SD-VAE latent-space natural prior (`viz/generative_manifold_viz.py`, running cleanly on COCO), 2-Stage LLM Prompt Funnel (`llm_prompt_funnel.py`), and Output-Side Causal Trajectory Sweeps (`population_erasure_and_autointerp.py`).
  - *Missing:* Wire SD-VAE / text-trajectory strips into an automated VLM/LLM hypothesizing pass → dump a single searchable `atlas_db.csv / .json` across every layer! *(Cross-links to: `5.2` DB-seeded Cross-Model Matching.)*
- **`1.5` `[P1 | DONE/NEXT]` Large-Scale Census & `SigLIP L7` Forensic Follow-Up:**
  - *Colab Pro COCO `val2017` + `FineWeb-Edu` (`9,216` 6D blocks across 5 models):* `70%–93%` `Packed Multi-Linear (LRH)`, `0` `T²/S²/S¹`, `Unstructured -> 0%–1%` by L11, `5%–20%` curved manifolds (`SigLIP L7` peaks at `20.3%`, `GPT-2 L7` at `15.5%`; flag `Pythia-160M L7` diverged at `R² = -0.28`).
  - *Next:* Inspect `SigLIP L7` checkpoints + SD-VAE COCO galleries to verify whether `Curved 3D+` blocks are true coupled 3D manifolds or `var_thresh=0.06` 6D packing.

</details>

---

### Branch 2 — Opcode ISA, First-Principles Periodic Table & Optimality Theory `[P1 | PARTIAL]`
*Pin down WHY only certain shapes survive gradient descent, catalog the complete finite Periodic Table of irreducible geometries, and exhaustively enumerate every legal read/write opcode.*

<details>
<summary><b>Expand Branch 2: Two-Sided Squeeze, Complete Periodic Table of 8 Families & Low-Level Mechanics</b></summary>

#### 2.1 `[P1 | DONE -> FORMALIZE]` General Operation Sufficiency -> Transformer ISA Specialization
*Follows a 3-tier abstraction ladder: **(1) Architecture-agnostic primitives** required by any finite-width noisy vector computer -> **(2) Exact Transformer ISA specialization** (`MLP + Attn + Norm + Residual`) -> **(3) Recursive motif abstraction** (grouping co-occurring primitives into higher-level idioms via Branch `3.3`).*

- **6 Sufficient Operation Families (Backed by RASP, Compiler Liveness Analysis & String Diagrams):**
  1. **Memory Lifecycle (Residual Bus / Liveness `[birth_L, death_L]`):** `ALLOC / WRITE` (`0 -> v`), `BYPASS / HOLD` (`v -> v`, skip-layer wire; `~80%` at `L+1`), `UPDATE` (`v -> v + Δv`), and **`FREE / GARBAGE-COLLECT`** (`v -> 0` via `-v` cancellation neurons/heads — mathematically necessary once sequential scratchpad variables exceed width `d`!).
  2. **Cross-Token Routing (Attention):** `COPY / FETCH` (1-hot pointer), `BROADCAST` (1->many global mode), `AGGREGATE / REDUCE` (pooling / `OV_VARIANCE_PRESERVING_MIX`, `7/7` verified), `BIND / ADDRESS` (QK content-addressable lookup `qᵀ M k`).
  3. **In-Place Geometric Transforms:** `SYMMETRY / GROUP ACTION` (`SO(2)` / `SO(3)` / permutation), `BEND / KERNEL LIFT` (MLP 1D curve birth: `92.4%` MLP vs Attn, `p=1.6e-27`), `PROJECT / QUOTIENT` (many-to-one abstraction).
  4. **Control Flow & Gating:** `CUT / RANGE TEST` (Tropical MLP cuts: `HORSESHOE_RANGE_CUT`, `EXTREMES_CUT` e.g. `GPT-2 n585`, `THRESHOLD`), `SWITCH / HYBRID_AND_GATE`, `WINNER-TAKE-ALL` (Softmax / lateral inhibition), `[AI-SUGGESTED]` `GLOBAL GAIN GATE` (`LayerNorm / RMSNorm` divisive normalization).
  5. **Analog Reliability & Sync:** `DENOISE / SNAP-TO-ATTRACTOR`, `REDUNDANT / BACKUP PATH` (Hydra resilience), `ALIGN / SYNCHRONIZE`.
  6. **Boundary I/O:** `LIFT / ENCODE` (`W_E` + early layers), `READOUT / DECODE` (`W_U` / final head).
- **Coordinated Communities (`PARTIAL`):** Within-layer sufficient neuron cliques (`1.3%–5.2%` of MLP recovering up to `R² = 0.921`, `neuron_cliques.py`) & dual-shape polysemantic cuts (`other_side_and_multi_shape.py`).
  - *Next (`[P2 | IDEA]`):* **Residual Liveness & Active Garbage Collection (`FREE`) audit** across all layers (finding transient subspaces that spike and get actively cancelled, like DINOv2 L9->L12 registers); **partial-action coordination** + **skip-layer communities** (`L -> L+k`).

#### 2.2 `[P2 | IDEA]` Two-Sided Squeeze & Gradient-Descent Optimality Proofs
- **Why these shapes and not arbitrary manifolds?**
  1. *Squeeze from below:* Cycles need `S¹`, range/extremes cuts benefit from horseshoes, non-factorizable 3D symmetries need `S²/SO(3)`.
  2. *Squeeze from above:* Tiling a `d`-dim curved manifold with ReLU cuts costs $O(k^d)$ neurons, so optimization factors anything it can (e.g., `S¹ ⊕ S¹` instead of entangled `T²`)!
- **Provable Optimality Targets:**
  - *Static neuron-count proof:* 2D horseshoe cuts range-spotlight neuron cost `3 -> 1` and extremes cut `2 -> 1`; `S¹` cuts cyclic cost by $O(N)$.
  - *Dynamic L2/AdamW implicit bias:* Extend minimum-norm / margin proofs (known for `S¹` modular arithmetic — Gromov 2023, Morwani et al. 2024) to **horseshoes (`RANGE_CUT`)** and **factorization (`S¹ ⊕ S¹` over `T²`)**.
- **Anomaly Detector Payoff:** Once this Periodic Table is fixed, **any real-model subspace outside the table lights up automatically as a high-priority scientific anomaly**.
- **`[AI-SUGGESTED]` Developmental Geometry (Training Checkpoints):** Track manifolds across public training checkpoints (e.g., Pythia's 154 steps) to watch the exact phase transition where a line bends into a curve/ring — testing optimality empirically and reading circuits before late-training polysemantic cramming.
- **Superposition Real-Estate Economics (`[P2 | IDEA]`):** Quantify what governs which features earn clean orthogonal VIP subspaces vs. getting packed into noisy superposition (testing scaling laws in `frequency × Hessian/loss sensitivity`).

#### 2.3 `[P2 | IDEA]` First-Principles Periodic Table of 8 Irreducible Geometric Families
*(Working backwards from math -> concrete frontier behaviors that 1D LRH misses!)*

| # | Geometric Family | Math Origin | Why 1D LRH / Factorization Breaks | Frontier Behaviors to Hunt | Status |
|---|---|---|---|---|---|
| **1** | **Linear Rays & Orthogonal Trees** (`ℝ₊^k`) | Linear algebra / orthogonal tree embeddings | *(Linear!)* Hierarchies (`animal -> mammal -> dog`) embed as nested orthogonal sums + layer-by-layer refinement. | Attributes, binary switches, taxonomic trees. | `[DONE]` (`70%–93%`; Park et al. 2024) |
| **2** | **Bounded Curves, Horseshoes & Helices** (`[0,1] ↪ ℝ²/ℝ³`) | Moment curves & **Tropical Geometry** | Straight lines can't do 1-neuron range/U-cuts or variance-preserving OV averaging. | Counting, years, code depth, certainty, intensity. | `[DONE]` (Vision & GPT-2) |
| **3** | **Abelian Cycles & Flat Tori** (`S¹`, `Z_n`, `T^k`) | **Abelian Lie / Fourier Rep Theory** (`SO(2)`) | Wrap-around periodicity; `T²` stays irreducible only if two phases interact nonlinearly. | Calendars, modular math, pitch × octave (`T²`), rhythm. | `[DONE]` (`S¹`; `0` entangled `T²` locally) |
| **4** | **Non-Abelian Lie & Homogeneous Spaces** (`S²`, `SO(3)`, `S_n`, `A_5`) | **Non-Abelian Lie Theory / Schur's Lemma** (`dim >= 3`) | Cannot factor without singularities (gimbal lock / Hairy Ball) or breaking `AB != BA`. | **3D mental rotation & world sim**, globe (`S²`), 3D gaze/lighting, cup-swap permutations. | `[IDEA]` *(Test in 3D/VLA/frontier)* |
| **5** | **Belief-State Simplices & Statistical Manifolds** (`Δ^{K-1}`) | **Information Geometry (Amari)** & Bayesian HMMs | Coupled posterior over `K` hidden states (`sum p_i = 1, p_i >= 0`) with nonlinear Bayesian updates. | **World tracking, Theory of Mind**, detective elimination, **deception** (true × user belief). | `[IDEA]` *(Toy HMM: Shai et al. 2024; untested in frontier LLMs!)* |
| **6** | **Game-Theoretic Equilibria & Pareto Surfaces** | **Game Theory** / Replicator Dynamics | Multi-objective trade-offs form curved Pareto frontiers; non-transitive games (`A>B>C>A`) form cyclic flows. | Helpfulness vs. harmlessness vs. conciseness, bluffing, negotiation, sycophancy frontiers. | `[IDEA]` *(High safety value!)* |
| **7** | **Hyperbolic / Negatively Curved Embeddings** (`ℍ^d`) | **Riemannian / Hyperbolic Geometry** | Exponentially branching trees & dense graphs compress exponentially better in negative curvature. | Deep code ASTs (depth × siblings), dense relational knowledge graphs. | `[IDEA]` |
| **8** | **Dynamical Attractors & Bifurcations** (`x_{L+1} = F_L(x_L)`) | **Dynamical Systems & Bifurcation Theory** | Reasoning evolves across depth & CoT via attractor basins, saddle flips, and limit cycles. | Mode-switching, mid-CoT "aha!" flips, working-memory slots, verification loops. | `[IDEA]` *(Cross-links to `5.1`)* |

</details>

---

### Branch 3 — Lifting, Manifold-Aware SAEs & Program Synthesis ("Geometric IR") `[P1 | PARTIAL]`
*Generalize SAEs, circuits, and transcoders to operate in intrinsic coordinates, lift weights into typed Geometric IR blocks, and compress repeated motifs via Program Synthesis.*

<details>
<summary><b>Expand Branch 3: Manifold SAEs, Global Circuits, Program Synthesis & E-Graphs</b></summary>

- **`3.1` `[P1 | PARTIAL]` End-to-End Manifold-Aware SAE (Intrinsic Coordinate Bottleneck):**
  - *Idea:* Inside the sparse bottleneck, map active subspaces deterministically into intrinsic coordinates (`CircleChart`, `CurveChart`, `SheetChart` + **Manifold-ICA** gauge resolution — already proven to beat PCA `15.7°/16.6°` vs `24°/25°` on visual 2D sheets, `sheet_gauge_resolution.py`), run sparse readouts/edits there, and map back to ambient space.
  - *Next:* Train on real `GPT-2 / Gemma-2 / DINOv2` activations and benchmark on SAEBench-style metrics + cycle non-shattering.
- **`3.2` `[P1 | DONE -> SCALE]` Global Manifold Circuits, Geodesic Attribution & Hybrid Transcoders:**
  - *Already proven:* 1D SAEs shatter cycles into `9–17` nodes while ONE global `SO(2)` rotation (`+33.7°` vs `30°`) generalizes to held-out unseen months/days (`global_manifold_circuits.py`); Geodesic EAP-IG cuts deep 8-layer error `62.9%` (`geodesic_eap_ig.py`); Coupled `D_in -> D_out` boosts single-block MLP capture `3.2x–6.6x` and Hybrid `1D+3D` matches 1D `R²` while keeping `13%–16%` curvature intact (`coupled_layer_transcoder.py`, `hybrid_transcoder_benchmark.py`).
  - *Next:* Benchmark **circuit compactness (# nodes/edges vs. faithfulness)** on a real non-toy task (arithmetic / multi-hop / visual reasoning).
- **`3.3` `[P2 | IDEA]` Lifting to Geometric IR + Program Synthesis ("Reverse-RASP"):**
  - **Typed String Diagrams / Compositional IR:** Subspaces = typed wires, lifted opcodes = typed blocks, `BYPASS_NOP` = identity wire.
  - **Library Learning (`DreamCoder` / `Stitch` + MDL Compression):** Automatically extract recurring multi-step high-level motifs across layers/tasks (just like compilers recognize `for`/`switch` from assembly).
  - **Equality Saturation / E-Graphs (`egg` / `egglog`):** Canonicalize algebraically equivalent messy polysemantic implementations into *one* clean IR block.
  - **Milestone:** Decompile one real GPT-2 circuit into executable Geometric IR and measure side-by-side functional fidelity!

</details>

---

### Branch 4 — The "Neptune" Weight-Constraint Bootstrap (Weight Accounting, CEGIS & Redundancy) `[P1 | PARTIAL]`
*Use the frozen weights `W` as absolute ground truth to score how much of the model we actually understand, triangulate unseen dark matter, and predict redundant backup circuits before ablating.*

<details>
<summary><b>Expand Branch 4: 4-Part Absolute Weight-Accounting Benchmark, CEGIS Loop & PID Redundancy</b></summary>

- **`4.1` `[P1 | NEXT]` The 4-Part Absolute Weight-Accounting Completeness Benchmark:**
  *Moves beyond relative claims ("3x more features") to an absolute `0% -> 100%` meter against the static frozen weights `W`:*
  1. **Exact Weight Residual (`W = W_decompiled + W_res`):** Every lifted IR block compiles back to an explicit weight slice $\hat{W}_k$, giving $\text{Coverage}_W = 1 - \|W_{\text{res}}\|_F^2 / \|W\|_F^2$.
  2. **Dataset-Independent Dark-Matter Upper Bound (`||W_res||_op`):** Spectral/operator norm upper-bounds how much unexplained weights can *ever* perturb *any* input ($\|W_{\text{res}} x\| \le \|W_{\text{res}}\|_{\text{op}} \|x\|$) — even adversarial or unelicited inputs! Also supplies the formal error budget $\epsilon$ for Branch `5.2` grafting.
  3. **Compiled-Only Replacement Test (Zeroing `W_res`):** Literally **delete `W_res`** and run the model with *only* `W_decompiled` to separate dead null-space noise from live dark matter.
  4. **MDL Rate-Distortion Frontier (Anti-Cheating Guardrail):** Plot **Weight & Replacement Completeness** vs. **IR Description Length (bits / blocks)** so you can't cheat by declaring `W_decompiled = W`.
  - *`[AI-SUGGESTED]` Tractable Stepping Stone — Differential Weight Accounting on `ΔW`:* Apply `ΔW = ΔW_decompiled + ΔW_res` to a fine-tuning / RLHF / LoRA delta (`W_ft - W_base`) first — same basis, much smaller delta, immediate safety model-diffing payoff! *(Cross-links to `5.2`.)*
- **`4.2` `[P3 | PARTIAL]` Multi-Step CEGIS ("Neptune") Dark-Matter Triangulation:**
  - *Already proven (1-step):* Zero-hint differential Logit-Lens hole radar recovered censored `June (#1), April (#2), May (#3)` out of 50,257 tokens and woke up sleeping L8 neurons (`'hotline'`, `'bool'`, `'grep'`, `closed_loop_bootstrap.py`); anti-ghost residual peeling killed `5/5` ghosts on DINOv2 while rescuing `2` real Pass-2 GPT-2 manifolds (`residual_peeling.py`).
  - *Full CEGIS Loop (`[IDEA]`):* Synthesizer proposes Geometric IR `P` -> Verifier inspects `W_res` + known I/O constraints to deduce what *must* exist upstream/downstream -> synthesizes counterexample `x*` where `M(x*) != P(x*)` -> feeds `x*` back into Branch 1 until `||W_res||` is drained! *(Safety payoff: triangulating rare or deliberately hidden tendencies from weight constraints.)*
  - *Ground-Truth Sub-Test (`[P2 | IDEA]`):* **Data-Free Sleeper-Trigger Forensics on `ΔW`** — plant a known secret trigger via a small LoRA (`ΔW`), and test whether weight-only backward/forward triangulation recovers the unseen trigger directly from `ΔW` without ever running the trigger prompt!
- **`4.3` `[P2 | IDEA]` Weight-Bootstrapped Redundancy & Synergy Detection (Solving the Hydra Effect):**
  - *Problem:* Standard single-component causal ablation gives false negatives when backup circuits compensate (redundancy) or require a partner (synergy).
  - *Solution:* Use partial weight reconstruction + **Partial Information Decomposition (PID: Unique / Redundant / Synergistic)** to enumerate the candidate compensating set *upfront*, then run **joint / combinatorial ablations** on that exact set!

</details>

---

### Branch 5 — Cross-Model Grafting, Frontier Probes, Dynamics & Control `[P2 | PARTIAL]`
*Harvest the payoffs of typed Geometric IR: port steering & graft compiled blocks across models, test frontier hypotheses, track depth dynamics, and apply control theory for safety.*

<details>
<summary><b>Expand Branch 5: Dynamics, Type-Safe Grafting, Frontier Tests & Manifold Control</b></summary>

- **`5.1` `[P3 | IDEA]` Dynamical Systems Across Depth (`L = 1..N`):**
  - Track the *same* manifold continuously across layers (`x_{L+1} = F_L(x_L)`) to map attractor basins, local Jacobian/Lyapunov stretching & folding, and abstract -> specific semantic bifurcations *(early prototype: `manifold_circuits.py`)*.
- **`5.2` `[P1 -> P3 | PARTIAL]` Cross-Model Universality, Causal Porting & Type-Safe Grafting:**
  - *Already proven (`DONE`):* `DINOv2 <-> CLIP <-> ViT-Sup` share universal L3 manifolds (`5x` rand); blind unpaired Geodesic GW recovers ordering `9x–10.6x` (`cross_model_gw_alignment.py`); **2-Anchor Geodesic GW Causal Steering Porting** (`DINOv2 -> Frozen CLIP`) recovers **`80.6%` of Oracle causal CLIP L11 fidelity (`39/40`, `p=1.8e-12`)** at L3 and `67.7%` at L7 (`gw_cross_model_porting.py`).
  - *Next (`[P1]` — Best Standalone Paper Wedge!):* Scale 2–5 anchor porting across **all matched blocks in `DINOv2 <-> CLIP <-> SigLIP`** (COCO checkpoints ready!) and across **different LLM families/tokenizers** (`GPT-2 -> Pythia -> Gemma-2 -> Llama-3`) on real steering tasks (refusal, truthfulness, style, arithmetic).
  - *Long-Term (`[P3]` — Type-Safe Weight-Level Grafting):* Once both models lift to Geometric IR with matching type signatures (e.g. `(S¹, bool) -> S¹`) and bounded error $\epsilon$ (from `4.1`), splice modules via **Boundary-Adapted Grafting** (2-anchor GW translator on I/O wires) or **Recompiled Weight Grafting** (compiling the lifted IR directly into target weights — "Stack Overflow copy-paste" at the IR level!).
- **`5.3` `[P2 | IDEA]` Targeted Frontier-Model Hypotheses (From Branch `2.3` Periodic Table):**
  - *Belief-State & Theory-of-Mind Simplex Probe:* Test `Gemma-2 / Llama-3` on 3–4 hypothesis uncertainty & false-belief tasks for `Δ² / Δ³` simplices.
  - *Non-Commutative / 3D Spatial Probe:* Test `S_3` cup-swapping & 3D VLM/world models for irreducible `S² / SO(3)` manifolds.
  - *Safety Trade-Off Pareto Surface:* Test whether nuanced refusal / honesty / sycophancy lives on a 2D/3D trade-off surface rather than a 1D line.
- **`5.4` `[P3 | PARTIAL]` Downstream LRH Apps & Control Theory on Semantic Manifolds:**
  - *Already proven (`DONE`):* Geodesic steering cuts KL `2.2x`; Manifold-Union OOD hits `0.915` AUROC (`downstream_lrh_apps.py`); Medoid anchor erasure beats naive zeroing on `47/50` (`94%`) blocks — *including `19/20` linear controls* (`population_erasure_and_autointerp.py`, proving nonzero-mean anchoring wins universally!).
  - *Next (`[P3 | IDEA]`):* Apply formal **Control Barrier Functions (CBFs)** and feedback stabilization inside deterministic intrinsic coordinates to prevent drift on high-level safety manifolds.
  - *Predicting Activation Steering Failure (`[P2 | IDEA]`):* Measure the exact critical step size `α*` where linear steering (`h + α v`) leaves the data manifold and flips unintended downstream ReLU/GELU neurons (`0 -> active`), and test whether local tangent-space steering extends safe steering range `2x–5x`.
  - *`[AI-SUGGESTED]` Live Trajectory Drift Monitor:* Test whether hallucinations, sycophancy, or jailbreaks show up as measurable off-manifold drift (or belief-simplex jumps) across depth at test time.

</details>
