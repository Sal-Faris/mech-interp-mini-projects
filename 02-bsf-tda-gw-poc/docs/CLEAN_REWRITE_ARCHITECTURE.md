# Blind Geometric Atlas — Clean From-Scratch Architecture & Extension Map

A clean, refactored blueprint for coding the entire system from scratch, separating the **Core Engine (Experiment 1)** from all **Extension Experiments (Extensions A–E)** that plug into the Verified Geometric Atlas.

---

## 1. Core Engine — Experiment 1 (Unsupervised Manifold Discovery & Verification)

```mermaid
flowchart TD
    subgraph S1["1. Data Extraction and Hygiene"]
        M["Frozen Transformer (ViT or LLM)"] --> RAW["Raw Residual Activations (N_ent, N_pos, d)"]
        RAW --> DROP["Drop Prefix / CLS / Attention Sinks"]
        DROP --> REG["Strip Register Outliers (norm <= 3x median)"]
        REG --> NORM["Subtract Per-Position Mean (mu_pos) + Global RMS"]
        NORM --> X["Clean Activations X (N, d)"]
    end

    subgraph S2["2. Unsupervised Subspace Discovery"]
        X --> ENC["Project u_g = X D_g^T and Block Top-K (L0)"]
        ENC --> DEC["Decode x_hat = sum z_g D_g"]
        DEC --> LOSS["Loss: MSE + Differentiable Group-Lasso (Rank Pruning)"]
        LOSS --> RET["Polar SVD Retraction (D_g D_g^T = I) + Dead Resampling"]
        RET --> ENC
        ENC --> Z["Active Block Codes Z_g (N_g, r_g) + active_mask"]
    end

    subgraph S3["3. Null-Calibrated Geometry and Imposter Scanner"]
        Z --> FILT["Diversity Filter (min_active, min_entities)"]
        FILT --> PREP["Tail Trim + Farthest Point Subsampling (FPS)"]
        FILT --> NULL["Covariance + Radial-Shell Matched Null Clouds"]
        FILT --> CONE["k-Ray Linear-Cone Fit (k=2 L-shape, k=r Starburst)"]

        PREP --> METR["Real Metrics: d_ext, d_int, Geodesic Stretch, H0/H1/H2, Negentropy"]
        NULL --> NMETR["Null Metrics (Same Pipeline x N_null)"]

        METR --> SCORE["Null Z-Scores + Imposter Override + Continuous Curvature Score"]
        NMETR --> SCORE
        CONE --> SCORE

        SCORE --> TAX["Atlas Output: True Nonlinear vs. Packed Linear vs. Unstructured"]
    end

    subgraph S4["4. Intrinsic Charts and Causal Verification"]
        TAX --> CHART["Chart Compiler (Circle / Curve / Sheet + Manifold-ICA)"]
        TAX --> CAUSAL["Post-Step Iso-Norm Causal Check (On-Manifold vs. Off-Manifold)"]
        CHART --> OUT["Verified Atlas: Subspaces + Invertible Coords + Causal Scores"]
        CAUSAL --> OUT
    end
```

### Core Data Handoffs
1. **Stage 1 -> 2:** `X (N, d)`, `entity_ids (N,)`, `mu_pos`, `global_rms`.
2. **Stage 2 -> 3:** Orthonormal frames `D_g (r_g, d)` + active point clouds `Z_g (N_g, r_g)`.
3. **Stage 3 -> 4:** Ranked table of candidate nonlinear blocks (continuous curvature score + topology/imposter flags).
4. **Stage 4 Output:** A reusable **Verified Geometric Atlas** (`D_g`, charts `encode/decode/tangent`, causal scores).

---

## 2. All Extension Experiments (Plugging Into the Verified Atlas)

```mermaid
flowchart LR
    ATLAS["Verified Geometric Atlas (Experiment 1 Output)"]

    subgraph EA["A. Weight-Level Mechanisms and Birth"]
        A1["Pre-LN MLP and QK Opcode Audit"]
        A2["Variance-Preserving Attention OV Test"]
        A3["Manifold Birth (Attn vs. MLP Decomp)"]
        A4["Coordinated Neuron Cliques (Nec + Suff)"]
        A5["Multi-Shape Polysemanticity Audit"]
    end

    subgraph EB["B. Manifold-Aware Circuits and Transcoders"]
        B1["Geodesic vs. Euclidean EAP-IG"]
        B2["Global SO(2) Manifold Circuits vs. 1D SAEs"]
        B3["Coupled and Hybrid 1D+3D Layer Transcoders"]
        B4["Tangent-Space Jacobian Pushforward"]
    end

    subgraph EC["C. Interpretation and Active Dark-Matter"]
        C1["Vision: Patch Grids + YCbCr-MACO / SD-VAE Prior"]
        C2["LLM: Output Trajectory Sweeps + Prompt Funnel"]
        C3["Closed-Loop Geometric Hole Completion"]
        C4["Weight-Driven Sleeping Neuron Wake-Up"]
        C5["Iterative Residual Peeling + Anti-Ghost Guardrails"]
    end

    subgraph ED["D. Cross-Model Universality and Transfer"]
        D1["Cross-Model Subspace Alignment (DINOv2 / CLIP / ViT / SigLIP)"]
        D2["Blind Unpaired Geodesic GW Ordering"]
        D3["2-Anchor Behavior-Calibrated Causal Steering Porting"]
    end

    subgraph EE["E. Hardening, Gauge and Downstream LRH Apps"]
        E1["Multi-Seed Stability and Spare-Axis Split Audit"]
        E2["2D Sheet Rotational Gauge Breaking + Manifold-ICA"]
        E3["On-Manifold Medoid Erasure vs. Linear Zeroing"]
        E4["Geodesic Steering and Manifold-Union OOD"]
    end

    ATLAS --> EA
    ATLAS --> EB
    ATLAS --> EC
    ATLAS --> ED
    ATLAS --> EE
```
