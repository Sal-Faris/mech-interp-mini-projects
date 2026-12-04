# Blind Geometric Atlas — Research Sprint Roadmap

Theoretical hypotheses, experimental designs, and roadmap priorities built on top of our `GrassmannianBSF` / `DynamicAdaptiveBSF` discovery pipeline and cross-modal vision + language census (`notes.md`). Items are ordered from highest immediate priority to longer-term extensions.

---

## 1. Weight-Level "Opcodes" & How Downstream Layers Read Shapes (Top Priority)

### Why these specific shapes appear (Linear Readability / Native Kernel Trick)
Every reader inside a transformer is strictly linear: Attention dot products ($q^\top k$, $W_{OV} x$), MLP input projections ($W_{\text{in}} x + b$), and unembeddings ($W_U x$). Earlier layers bend latent variables into the simplest low-curvature shapes whose inner-product kernel $K(u, v) = \phi(u)^\top \phi(v)$ makes downstream queries linearly separable in one step:
- **1D Rays:** Monotonic thresholds ($u > c$).
- **Curved Arcs / Horseshoes:** Non-monotonic or middle-band queries on a non-periodic variable; also arises from staggered-bias MLP neurons and LayerNorm's spherical projection.
- **Closed Rings ($S^1$) & Helices:** Shift-invariant / relative-offset kernels $k(u - v)$ (Bochner's Theorem / truncated Fourier features).
- **2D Triangular Simplices:** Attention softmax convex hulls over competing prototypes.
- **Y-Branches / Starbursts:** Shared stem forked by piecewise-linear gates (GELU/ReLU) or sparse mutually-exclusive linear rays.

### The Diaconis Horseshoe Distinction
Because `GrassmannianBSF` uses a rigid orthonormal linear projection ($u_g = x D_g^\top$, $D_g D_g^\top = I_b$), it cannot bend a straight line into a curve—the horseshoes physically exist in activation space. The real scientific test is **passive byproduct vs. active exploitation**: do downstream MLP and Attention weights actively exploit the curvature via spotlights, U-cuts, and QK similarity/rotation matrices?

### The Finite Single-Block "Opcode Table"
- **MLP Single-Neuron Cuts on a Horseshoe:**
  1. **Local Spotlight (Bandpass):** aims at $u_0$ with negative bias $b = -r\cos\delta$; impossible in 1 neuron on a straight 1D line.
  2. **Two-Tip Extremes Detector (U-Cut):** aims into the open mouth ($-e_2$) with negative bias; fires at *either* tip, silent in middle and at origin.
  3. **Monotonic Ramp (C-Cut):** aims sideways ($\pm e_1$).
  4. **Context-Sliding Knife / Geometric AND-Gate:** $w_{\text{in}} = w_{\text{shape}} + \beta w_{\text{ctx}}$ with high negative bias.
- **MLP Parallel Teams:** pure controller/gate, 1-layer spline/unfolding, quantization, curvature cancellation/straightening, further folding.
- **Attention QK ($M_g = D_g \tilde{W}_Q^\top \tilde{W}_K D_g^\top$):** exact similarity matching (middle-to-middle), offset/rotation lookup (skew-symmetric part), contrast pairing (sign-flipping $e_1$).
- **Attention OV:** variance/contrast-preserving averaging (interior of horseshoe separates 50/50 mix from pure mid-tone apex), unfolding, phase shifting, quotienting.

### Immediate Kill-Test Probes (`experiments/mechanisms/opcode_audit.py`)
1. Pre-LN-folded MLP weight-energy & multiplexing audit ($\tilde{w}_{\text{in},j} = w_{\text{in},j} \odot \gamma_{\text{LN}}$).
2. Causal 1D tuning curves (freezing $x_\perp$, sliding $u$ along compiled chart $\gamma(u)$) classifying spotlight / U-cut / C-cut + context-sliding shifts.
3. Post-step norm-matched Curve-vs-Chord + behavioral readouts *(already verified at 96/105 in `experiments/audits/causal_isonorm_audit.py`!)*.
4. Empirical Gram matrix ($Z Z^\top$) & Pre-LN-folded Attention QK $M_g$ symmetric vs. skew-symmetric scan.

---

## 2. Coordinated Neuron Cliques (`experiments/mechanisms/neuron_cliques.py`)
Adapt Goodfire's **Discovering Neuron Communities** to BSF subspaces:
- Filter $D_g$-active inputs → per-input gradient attribution → frequency-adjusted co-occurrence graph → Leiden / modularity community detection.
- Strict causal verification on held-out $D_g$-active inputs: **necessity** (zero-ablate clique) and **within-layer sufficiency** (keep *only* the clique alive in that MLP layer).
- Output $W_{\text{out}}$ subspace rank test separating redundant voting ensembles from geometrically coordinated cliques.

---

## 3. Manifold-Aware Circuit Discovery (`experiments/mechanisms/geodesic_eap_ig.py`)
- Replace Euclidean straight-chord EAP-IG (which cuts through off-manifold dead zones where MLP hinges flip sign) with **Geodesic EAP-IG** integrating strictly along the compiled on-manifold path $\gamma(t)$.
- Typed geometric edge operators (subspace Jacobians / transfer matrices catching norm-preserving rotations; separate QK vs. OV geometry).

---

## 4. Iterative Residual Peeling (`experiments/mechanisms/residual_peeling.py`)
- Peel Pass-1 reconstruction $\hat{x}_1$ to form $r^{(1)} = x - \hat{x}_1$, train Pass-2 BSF on $r^{(1)}$, then enforce the **3 mandatory guardrails**:
  1. Merge Pass 1 + Pass 2 dictionaries and **jointly refine** on raw activations $x$ (no ghost subtraction artifacts).
  2. Respect single-layer additive residual stream first.
  3. Verify Pass-2 manifolds causally directly on the **unpeeled** frozen network.

---

## 5–8. Longer-Term Frontiers
- **Generalised Non-Linear SAE ("Hybrid Sparse Atlas"):** Adaptive-Rank BSF (`1D–6D`, built in `src/adaptive_bsf.py` & `run_unified_atlas.py`) + Offline Geometric Chart Compiler (`src/chart_compiler.py`).
- **Active Bootstrapped Exploration:** Unfired weight clusters, missing attention keys ($D_g \tilde{W}_Q^\top \tilde{W}_K P_\perp$), shared MLP AND-gate partners, geometric hole completion, output-space radar.
- **Trajectory Auto-Interp & Downstream LRH Generalisations:** On-manifold geodesic steering, OOD detection, non-linear erasure, cross-model GW alignment.
- **Strategic Wedge vs. Late-2026 Literature:** Bridging **unsupervised BSF shapes → weight-level opcodes, causally sufficient neuron cliques, geodesic manifold-aware circuits, and residual peeling**, backed by a null-calibrated depth census across architectures and modalities.
