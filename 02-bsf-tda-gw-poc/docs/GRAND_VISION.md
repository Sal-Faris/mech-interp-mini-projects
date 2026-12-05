# Geometric Neural Decompilation — Consolidated Grand Vision & Master Architecture

> **Core Thesis:** A trained Transformer's frozen weights are compiled machine code running on a **severely restricted Instruction Set Architecture (ISA)** (linear projections, ReLU/GELU half-space cuts, LayerNorm/RMSNorm, Attention QK bilinear forms, Attention OV convex averages, residual additions). Because that ISA is so constrained, gradient optimization cannot produce arbitrary spaghetti: to read and write efficiently, it repeatedly converges on **typed geometric data structures** in the residual stream and **reusable geometric opcodes** acting on them.
>
> **Long-Term North Star — Geometric Neural Decompilation:** Lift raw weight matrices into a **typed, executable, human-readable Intermediate Representation (Geometric IR)** — recovering the memory layout (types), instruction set (opcodes), higher-level motifs (program synthesis), unseen weight constraints (Neptune/CEGIS triangulation), and **absolute weight-accounting completeness** directly from the model itself.

---

## 1. The Five-Stage Decompiler Architecture (End-to-End Map)

Just like a binary decompiler (Ghidra / IDA Pro) turns raw machine bytes into structured source code, this program proceeds through **five tightly coupled stages**:

```mermaid
flowchart TD
    M["Frozen Transformer Weights W + Diverse Corpus"]

    subgraph ST1["Stage 1: Unsupervised Type Recovery (Blind Geometric Atlas)"]
        T1["Hygiene: Drop Sinks/CLS, Strip Register Outliers, Pos Mean + RMS"] --> T2["Hybrid 1D + Mixed-Rank Orthonormal De-Superposition"]
        T2 --> T3["Null-Calibrated Shape + k-Ray Imposter Scanner (Continuous Curvature)"]
        T3 --> T4["Iso-Norm Causal Check + Deterministic Intrinsic Charts"]
        T4 --> T5["Natural-Prior Viz (SD-VAE/MACO) + LLM Auto-Hypothesizer -> Searchable Atlas DB"]
    end

    subgraph ST2["Stage 2: Opcode ISA and Low-Level Mechanics"]
        O1["Backward: Manifold Birth (Attn vs. MLP) and Optimality Theory"]
        O2["Forward: Exact Allowed Opcodes (Tropical Cuts + Lie Actions + Attn QK/OV)"]
        O3["Coordination: Partial-Neuron Cuts, Within-Layer Cliques, Skip-Layer Bypass"]
    end

    subgraph ST3["Stage 3: Lifting and Program Synthesis (Geometric IR)"]
        P1["Manifold-Aware SAEs and Hybrid Transcoders (Intrinsic Coord Bottleneck)"]
        P2["Lift Weights into Typed IR Blocks (e.g. Horseshoe Range-Cut, SO(2) Rotate)"]
        P3["Library Learning (MDL / Stitch) + E-Graphs -> Repeated High-Level Motifs"]
    end

    subgraph ST4["Stage 4: CEGIS Neptune Bootstrap (Dark Matter and Redundancy)"]
        C1["Weight Accounting: W_res = W - W_decompiled (Absolute 0% -> 100% Score)"]
        C2["Weight-Constraint Triangulation -> Predict Unseen Dark Matter and Hidden Tendencies"]
        C3["Redundancy and Synergy Enumeration (PID) -> Joint Causal Ablations"]
        C2 -->|"Synthesize Counterexample x* and Close Loop"| ST1
    end

    subgraph ST5["Stage 5: Dynamics, Type-Safe Grafting and Manifold Control"]
        X1["Dynamical Systems Across Depth: Attractors, Jacobians, Bifurcations"]
        X2["Cross-Model Matching (DB + Geodesic GW) -> Type-Safe Weight/Module Grafting"]
        X3["Safety and Control Theory on Semantic Manifolds (Barrier / Anti-Drift Control)"]
    end

    M --> ST1
    ST1 --> ST2
    ST1 --> ST3
    ST2 --> ST3
    ST3 --> ST4
    ST3 --> ST5
    ST4 --> ST5
```

*(See [CLEAN_REWRITE_ARCHITECTURE.md](CLEAN_REWRITE_ARCHITECTURE.md) for the low-level Stage-1 tensor dataflow & extension probes, and [PERIODIC_TABLE_AND_HYPOTHESES.md](PERIODIC_TABLE_AND_HYPOTHESES.md) for the first-principles Periodic Table of 8 geometric families, optimality proofs, and testable frontier hypotheses.)*

---

## 2. Core Pillars (Fleshed Out With Math & CS Toolboxes)

### Stage 1 — Unsupervised Type Recovery ("Memory Layout of the Residual Stream")
* **Goal:** Discover *every* geometric data structure across *every* layer without pre-selecting human hypotheses, and compile a persistent **Searchable Atlas Database (CSV/JSON)** (`layer, block_id, type, intrinsic_dim, causal_score, chart_params, top_examples, natural_prior_viz, tentative_llm_label`).
* **Why it comes first:** You cannot decompile assembly instructions until you know the data types in memory (`bool/flag`, `scalar`, `bounded_arc`, `cyclic_S1`, `2D_sheet`, `product_space`).
* **Five Core Sub-Steps:**
  1. **Data Hygiene:** Drop prefix/attention-sink tokens (`pos 0..7` in LLMs; CLS/register tokens in ViTs), strip high-norm register outliers (`<= 3x` layer median), subtract per-position mean `mu_pos`, and RMS-normalize cleanly.
  2. **Hybrid `1D + Mixed-Rank` Orthonormal De-Superposition:** Pair dedicated `1D` linear slots with variable-rank (`2D..6D`) orthonormal blocks (Polar SVD retraction + RMS Gating + Differentiable Group-Lasso) so 1D rays do not hijack spare axes and cause cross-seed splitting.
  3. **Continuous, Imposter-Hardened Scanner:** Null-calibrated topology (`H_0, H_1, H_2`) + generalized `k`-ray linear-cone filter (stripping 2-ray L-shapes and multi-ray starbursts) + **continuous curvature score** (replacing brittle hard threshold trees).
  4. **Causal Verification & Deterministic Charts:** Post-step iso-norm causal patching (killing passive Diaconis byproducts) + invertible intrinsic charts (`CircleChart`, `CurveChart`, `SheetChart` with **Manifold-ICA** rotational gauge resolution).
  5. **Automated Natural-Prior Interpretation:** Constrain feature optimization onto natural manifolds (e.g., pretrained SD-VAE latent prior + Layer-`L` Mahalanobis prior) -> feed trajectories to a VLM/LLM auto-hypothesizer -> populate the searchable **Atlas DB**.

---

### Stage 2 — The Geometric Instruction Set Architecture (ISA) & Low-Level Mechanics
* **Goal:** Enumerate the **complete finite vocabulary** of operations a restricted Transformer can execute when *writing* (backward/birth) and *reading* (forward) typed subspaces.
* **Concrete Mathematical Toolboxes:**
  1. **Tropical Geometry & Hyperplane Arrangements (Exact MLP Cut Algebra):**
     A ReLU/GELU neuron computes a half-space cut $\sigma(w^T x + b)$. Intersecting a hyperplane arrangement with a curved manifold $M$ mathematically enumerates *every* cut pattern 1 neuron or $k$ neurons can express:
     - `HORSESHOE_RANGE_CUT` (Local Spotlight / Bandpass),
     - `HORSESHOE_EXTREMES_CUT` (Two-Tip U-Cut — firing on both ends while suppressing the middle, impossible in 1 neuron on a 1D line),
     - `MONOTONE_RAMP` (C-Cut),
     - `HYBRID_AND_GATE` (manifold coordinate gated by an orthogonal 1D linear flag).
  2. **Lie Groups & Representation Theory (Exact Linear / Attention Actions):**
     On symmetric manifolds (`S^1`, `T^2`, `S^2`), group theory (`SO(2)`, `SO(3)`, `Z_n`, `D_n`) restricts equivariant linear/bilinear operations to irreducible representations:
     - `PHASE_ROTATE(S^1, Δθ)` (`SO(2)` rotation, optionally switched by a 1D boolean),
     - `QK_SIMILARITY_MATCH` / `QK_PHASE_LOOKUP` (bilinear $q^T M_g k$),
     - `OV_VARIANCE_PRESERVING_MIX` (convex averaging across tokens that keeps opposite-tip blends separable from the pure midpoint).
  3. **Partial-Neuron & Skip-Layer Coordination:**
     - **Partial-action collaboration:** One cut/aspect of a polysemantic neuron coordinating with one cut of another neuron (not just whole-neuron-to-whole-neuron).
     - **Skip-layer communication (`BYPASS_NOP`):** Subspaces deliberately left untouched by intermediate layers (empirically `~80%` bypass at `L+1`) so Layer `L` communicates directly with Layer `L+k`.
  4. **Optimality & Emergence Theory:**
     Derive *why* gradient optimization converges on these exact structures (packing mutually exclusive / cyclic states into low-dim curved subspaces to maximize single-neuron cut expressivity and minimize interference).

---

### Stage 3 — Lifting to Geometric IR & Program Synthesis (The Decompiler Core)
* **Goal:** Combine Stage 1 (Types) + Stage 2 (Opcodes) to **decompile** weight matrices into a compact, executable, human-readable **Geometric IR** — essentially **"Reverse-RASP for Real Pretrained Transformers"**.
* **Concrete CS & Program Synthesis Toolboxes:**
  1. **Manifold-Aware SAEs & Hybrid Transcoders:**
     Place deterministic intrinsic coordinate maps inside the sparse bottleneck (`ambient -> intrinsic coords -> sparse operations -> ambient`) so nonlinear features never shatter into dozens of disconnected 1D SAE atoms.
  2. **Typed String Diagrams / Compositional IR:**
     Model the residual stream as a typed wire bundle (objects = geometric subspaces, morphisms = lifted opcodes, skip-layer bypass = identity wire) so every sub-circuit is a formal typed dataflow graph.
  3. **Library Learning (`DreamCoder` / `Stitch`) & MDL Compression:**
     Compress low-level lifted opcode graphs across layers and tasks by Minimum Description Length to automatically discover **recurring high-level macros/motifs** (just like compilers recognize `for`, `switch`, and `modulo_add` from assembly).
  4. **Equality Saturation / E-Graphs (`egg` / `egglog`):**
     Canonicalize algebraically equivalent weight implementations (e.g., two different polysemantic neuron combinations implementing the same `RANGE_CUT` or `SO(2)` shift) into *one* clean IR block.

---

### Stage 4 — The "Neptune" Weight-Constraint Bootstrap (CEGIS, Dark Matter & Redundancy)
* **Goal:** Use the frozen weights `W` themselves — not just finite dataset samples — to deduce **what is missing** from our Atlas and **what is redundant** in our causal tests.
* **Two Core Algorithms:**
  1. **CEGIS (Counterexample-Guided Inductive Synthesis) for Dark-Matter Triangulation:**
     In formal program synthesis, a **Synthesizer** proposes a decompiled program `P` matching observed data, while a **Verifier** searches for a counterexample `x*` where the real model `M(x*)` disagrees with `P(x*)`.
     - Once our Atlas explains part of `W`, the **unexplained weight residual (`W_res`)** + known upstream/downstream interfaces mathematically constrain what *must* exist ("for neuron B to take X and output Y, some upstream pathway *must* generate Z").
     - Running an iterative **backward (trace weights) -> triangulate missing structure -> synthesize counterexample `x*` -> forward verify** loop systematically drains latent information from `W` — uncovering rare concepts, missing manifold segments, and potentially **unelicited or hidden safety-relevant tendencies**.
  2. **Weight-Bootstrapped Redundancy & Synergy Detection (Solving the Hydra Effect):**
     Single-component causal ablations fail whenever backup circuits compensate (redundancy) or require a co-active partner (synergy).
     - Use partial weight reconstruction + **Partial Information Decomposition (PID: Unique / Redundant / Synergistic)** to predict the full candidate set of compensating/synergistic culprits *before* ablating, then execute **joint / combinatorial ablations**.

---

### Stage 5 — Dynamics, Type-Safe Grafting & Manifold Control
1. **Dynamical Systems Across Depth (`L = 1..N`):**
   Track the *same* manifold continuously through layers as a discrete dynamical system `x_{L+1} = F_L(x_L)` — analyzing attractors, local Jacobian/Lyapunov stretching & folding, and abstract -> specific bifurcations.
2. **Type-Safe Cross-Model Grafting ("Stack Overflow Copy-Paste" at the IR Level):**
   At the raw binary/weight level, grafting is impossible due to arbitrary rotations and polysemanticity. Once both models are lifted to **Geometric IR**, grafting becomes **type-safe module substitution with an explicit error budget ($\epsilon$-bisimulation)**:
   - **Step 1:** Seed cross-model matching via the **Atlas DB (CSV/JSON)** + refine with **Behavior-Calibrated Geodesic GW** (Platonic Representation Hypothesis / Plato's Cave).
   - **Step 2:** Verify matching geometric input/output signatures (e.g., `(S^1, bool) -> S^1`) and acceptable approximation error $\epsilon$.
   - **Step 3:** Either **Boundary-Adapted Graft** (splice Source Block $A$ into Target Model $M_2$ via a lightweight 2-anchor Geodesic GW boundary translator) or **Recompiled Weight Graft** (compile the lifted IR directly into native weights inside $M_2$).
3. **Safety & Control Theory on Semantic Manifolds:**
   If high-level safety abstractions (deception, sycophancy, refusal calibration, uncertainty) live on continuous manifolds, intrinsic coordinates unlock **Control Barrier Functions (CBFs)** and feedback stabilization to prevent semantic drift without breaking orthogonal capabilities.

---

## 3. Absolute Completeness: Measuring Understanding Against the Frozen Weights `W`

Relative progress ("3x more features") or narrow prompt-set faithfulness never tells you **how much of the entire model remains dark matter**. Because the frozen weights $W$ are the **only complete static ground truth**, absolute understanding is scored via a **4-part Weight-Accounting Benchmark**:

1. **Exact Weight Residual (`W = W_decompiled + W_res`):**
   Every lifted Geometric IR block $k$ compiles back to an explicit weight contribution $\hat{W}_k$. Subtracting all explained blocks from $W$ yields an absolute `0% -> 100%` weight coverage score:
   $$\text{Coverage}_W = 1 - \frac{\|W_{\text{res}}\|_F^2}{\|W\|_F^2}$$
2. **Dataset-Independent Dark-Matter Upper Bound (`||W_res||_op`):**
   The spectral/operator norm $\|W_{\text{res}}\|_{\text{op}}$ upper-bounds how much unexplained weights can *ever* perturb activations on *any* input ($\|W_{\text{res}} x\| \le \|W_{\text{res}}\|_{\text{op}} \|x\|$) — even on adversarial or unelicited dark-matter inputs outside the dataset. This also sets the formal error tolerance $\epsilon$ for type-safe grafting.
3. **Compiled-Only Replacement Test (Zeroing `W_res`):**
   Literally **delete `W_res`** (run the frozen model using *only* `W_decompiled`) and measure general loss + stress tests — distinguishing functionally dead null-space noise from live dark matter.
4. **MDL Rate-Distortion Frontier (Anti-Cheating Guardrail):**
   To prevent trivial `100%` coverage via one opaque block (`W_decompiled = W`), track **Weight & Replacement Completeness (Axis 1)** against **IR Description Length in bits / typed blocks (Axis 2)**. Every Stage-4 Neptune triangulation cycle is graded objectively by how much it shrinks `||W_res||` per bit of added IR complexity.

---

## 4. Current Empirical Baseline (Sprints 1–9 + Colab COCO) vs. Clean From-Scratch Build Order

| Stage | Already Validated (Sprints 1–9 + COCO `val2017`) | Next Clean From-Scratch Milestone |
|---|---|---|
| **Stage 1: Type Recovery** | Rigid BSF, null-calibrated scanner, imposter & DINOv2 register catches, COCO 6,144-block census (`70%–93%` LRH, `0` `T^2/S^2`, `5%–20%` curved manifolds), iso-norm causal (`96/105`), SD-VAE viz, synthetic Mixed-Rank `1D/2D/4D/6D`, 3-seed stability audit. | **Real-activation Hybrid `1D + Mixed-Rank`** (fixing fixed-3D spare-axis splitting), **continuous curvature score**, automated VLM/LLM **Searchable Atlas DB (CSV/JSON)**. |
| **Stage 2: Opcode ISA** | MLP vs. Attn birth (`92.4%` vs `2x/5x`), Spotlight/U-Cut/C-Cut/AND-Gate, variance-preserving OV (`7/7`), within-layer cliques (`1.3%–5.2%`), dual-shape cuts. | **Formal Tropical/Lie opcode catalog**, partial-neuron & skip-layer (`L -> L+k`) community discovery, optimality derivations. |
| **Stage 3: Lifting & Program Synthesis** | Global `SO(2)` circuits vs. shattered 1D SAEs (`1` op vs `9–17` nodes), Geodesic EAP-IG (`-62.9%` err), Coupled & Hybrid `1D+3D` transcoders, bidirectional charts. | **Real-activation Manifold-Aware SAE**, formal **Geometric IR**, **MDL/Stitch library learning + E-graph canonicalization**. |
| **Stage 4: CEGIS Neptune & Weight Accounting** | 1-step hole completion (`June #1, April #2, May #3`), 1-step sleeping neuron wake-up (`2.1x–2.2x`), anti-ghost residual peeling. | **First end-to-end Weight-Accounting benchmark (`W_res`, `||W_res||_op`, Compiled-Only Replacement)**, multi-step CEGIS loop, **PID redundancy/synergy joint ablations**. |
| **Stage 5: Dynamics, Grafting & Control** | 12L sweeps, cross-model alignment + blind GW (`9x–10.6x`), **2-anchor causal steering porting (`DINOv2 -> CLIP`, `81%` Oracle)**, geodesic steering/OOD. | **Continuous depth-flow dynamical systems**, **LLM-to-LLM porting & type-safe weight grafting**, **Control Barrier Functions on semantic manifolds**. |
