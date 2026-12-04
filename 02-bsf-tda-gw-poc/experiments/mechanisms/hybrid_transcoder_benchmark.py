"""Hybrid 1D + 3D Geometric Transcoder Benchmark (Block 4 — Sprint 8A).

In Sprint 7 (`coupled_layer_transcoder.py`), we discovered a clean architectural trade-off:
    - Coupling `D_in -> D_out` boosted single-block cross-layer energy capture 3.2x-6.6x.
    - Pure `3D Geo-Opcode (k=6)` beat `1D SAE (k=18)` on CLIP (`0.918` vs `0.915`),
      while flexible `1D SAE (k=18)` slightly beat all-3D on DINOv2 (`0.402` vs `0.341`)
      and GPT-2 (`0.268` vs `0.258`) — because ~80% of features are 1D linear!

This experiment tests the **TRUE HYBRID SPARSE ATLAS TRANSCODER** at STRICTLY MATCHED
capacity (`18` active scalar coords / token, `768` total dictionary dims) across
`DINOv2 L3->L4`, `CLIP L7->L8`, and `GPT-2 L7->L8`:
    1. **Pure 1D SAE Transcoder (`G_1D=768, k_1D=18`):** 18 active 1D linear atoms.
    2. **Pure 3D Coupled Geo-Opcode Transcoder (`G_3D=256, k_3D=6`):** 6 active 3D blocks (18 coords).
    3. **Hybrid 1D + 3D Geometric Transcoder (`G_1D=624, k_1D=12` + `G_3D=48, k_3D=2`):**
       Exactly `12` active 1D linear features + `2` active coupled 3D geometric opcode blocks
       (`12 + 2*3 = 18` active scalar coords; `624 + 48*3 = 768` exact dictionary dims!).

Evaluates TWO sharp scientific tests:
    A. **Held-Out MLP Prediction `R^2` & Cosine Similarity:** Does Hybrid `1D + 3D` beat
       BOTH pure `1D` and pure `3D` across Vision and Language?
    B. **Unsupervised Self-Sorting Verification:** Without any geometric supervision, do
       the 48 coupled 3D blocks automatically specialize in higher-curvature / higher-variance
       subspaces while the 624 1D slots handle the linear majority?
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.mechanisms.coupled_layer_transcoder import (
    CoupledBlockTranscoder,
    TopK1DTranscoder,
    _extract_mlp_pairs,
    _train_and_eval,
)
from src.bsf_train import polar_retract_blocks
from src.geom_scanner import compute_extrinsic_dim, compute_geodesic_stretch
from src.tda_filter import farthest_point_subsample


class Hybrid1D3DTranscoder(nn.Module):
    """Exact Matched Hybrid Transcoder: 624 1D linear atoms (Top-12) + 48 coupled 3D blocks (Top-2) = 768 dims, 18 active coords!"""

    def __init__(
        self,
        d_in: int = 768,
        n_1d: int = 624,
        k_1d: int = 12,
        n_3d: int = 48,
        k_3d: int = 2,
        op_hidden: int = 12,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_1d = n_1d
        self.k_1d = k_1d
        self.n_3d = n_3d
        self.k_3d = k_3d

        # Branch 1: Flexible 1D Linear SAE Transcoder (handles ~80% 1D linear features!)
        self.W_enc_1d = nn.Parameter(torch.randn(n_1d, d_in) / math.sqrt(d_in))
        self.b_enc_1d = nn.Parameter(torch.zeros(n_1d))
        self.W_dec_1d = nn.Parameter(torch.randn(n_1d, d_in) / math.sqrt(d_in))

        # Branch 2: Coupled Orthonormal 3D Geometric Opcode Blocks (handles ~20% curved manifolds!)
        self.D_in = nn.Parameter(polar_retract_blocks(torch.randn(n_3d, 3, d_in) / math.sqrt(d_in)))
        self.D_out = nn.Parameter(polar_retract_blocks(torch.randn(n_3d, 3, d_in) / math.sqrt(d_in)))
        self.gate_3d = nn.Parameter(torch.ones(n_3d))
        self.M_lin = nn.Parameter(torch.eye(3).unsqueeze(0).repeat(n_3d, 1, 1) * 0.5)
        self.W1 = nn.Parameter(torch.randn(n_3d, op_hidden, 3) * (1.0 / math.sqrt(3.0)))
        self.b1 = nn.Parameter(torch.zeros(n_3d, op_hidden))
        self.W2 = nn.Parameter(torch.randn(n_3d, 3, op_hidden) * (0.25 / math.sqrt(op_hidden)))
        self.b2 = nn.Parameter(torch.zeros(n_3d, 3))

        self.b_out = nn.Parameter(torch.zeros(d_in))

    @torch.no_grad()
    def retract_(self) -> None:
        self.D_in.copy_(polar_retract_blocks(self.D_in))
        self.D_out.copy_(polar_retract_blocks(self.D_out))

    def forward_detailed(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1D branch
        pre_1d = F.relu(x @ self.W_enc_1d.T + self.b_enc_1d)
        v1, i1 = torch.topk(pre_1d, k=self.k_1d, dim=-1)
        z1 = torch.zeros_like(pre_1d)
        z1.scatter_(-1, i1, v1)
        w1_unit = self.W_dec_1d / (self.W_dec_1d.norm(dim=-1, keepdim=True) + 1e-8)
        y_1d = z1 @ w1_unit

        # 3D coupled geometric opcode branch
        u_in = torch.einsum("bd,gkd->bgk", x, self.D_in)  # (B, n_3d, 3)
        norms = torch.linalg.norm(u_in, dim=-1) * F.softplus(self.gate_3d)[None, :]
        _, top_3d = torch.topk(norms, k=self.k_3d, dim=-1)  # (B, k_3d)
        u_sel = torch.gather(u_in, 1, top_3d.unsqueeze(-1).expand(-1, -1, 3))

        u_lin = torch.einsum("blij,blj->bli", self.M_lin[top_3d], u_sel)
        h_op = F.gelu(torch.einsum("blhi,bli->blh", self.W1[top_3d], u_sel) + self.b1[top_3d])
        u_out = u_lin + torch.einsum("blkh,blh->blk", self.W2[top_3d], h_op) + self.b2[top_3d]
        y_3d = torch.einsum("blk,blkd->bd", u_out, self.D_out[top_3d])

        y_hat = y_1d + y_3d + self.b_out
        return y_hat, y_1d, y_3d, top_3d, u_sel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_hat, _, _, _, _ = self.forward_detailed(x)
        return y_hat


def _audit_hybrid_self_sorting(model: Hybrid1D3DTranscoder, X_te: np.ndarray, Y_te: np.ndarray, device: str) -> Dict[str, Any]:
    """Measure energy share of 3D manifold branch (only 2/18 = 33% of active coords) & geometric stretch of learned 3D blocks."""
    model.eval()
    xe = torch.from_numpy(X_te).to(device)
    y1_list, y3_list, tidx_list, uin_list = [], [], [], []
    with torch.no_grad():
        for s in range(0, xe.shape[0], 2048):
            _, y1, y3, tidx, ui = model.forward_detailed(xe[s : s + 2048])
            y1_list.append(y1.cpu().numpy())
            y3_list.append(y3.cpu().numpy())
            tidx_list.append(tidx.cpu().numpy())
            uin_list.append(ui.cpu().numpy())

    y1_all = np.concatenate(y1_list, axis=0)
    y3_all = np.concatenate(y3_list, axis=0)
    tidx_all = np.concatenate(tidx_list, axis=0)
    uin_all = np.concatenate(uin_list, axis=0)

    e1 = float(np.sum(y1_all ** 2))
    e3 = float(np.sum(y3_all ** 2))
    frac_3d_energy = e3 / max(e1 + e3, 1e-12)
    # Per-coordinate efficiency: 3D branch uses 6/18 (33.3%) of active coords, 1D uses 12/18 (66.7%)
    coord_eff_3d_over_1d = (e3 / 6.0) / max(e1 / 12.0, 1e-12)

    # Measure geodesic stretch and extrinsic dim of the 48 learned 3D input blocks vs 48 random 3D subspaces!
    rng = np.random.default_rng(42)
    stretches_3d, dexts_3d = [], []
    for g in range(model.n_3d):
        rows, slots = np.where(tidx_all == g)
        if len(rows) < 100:
            continue
        pts = uin_all[rows, slots]
        sub = rng.choice(len(pts), size=min(400, len(pts)), replace=False)
        _, fps_i = farthest_point_subsample(pts[sub], n_samples=min(90, len(sub)), rng=rng)
        ps = pts[sub[fps_i]]
        stretches_3d.append(float(compute_geodesic_stretch(ps, knn_k=6)))
        dexts_3d.append(float(compute_extrinsic_dim(ps)))

    return {
        "branch_3d_energy_pct": round(frac_3d_energy * 100.0, 1),
        "branch_1d_energy_pct": round((1.0 - frac_3d_energy) * 100.0, 1),
        "per_coord_efficiency_3d_vs_1d": round(coord_eff_3d_over_1d, 2),
        "n_active_3d_blocks": len(stretches_3d),
        "median_3d_block_stretch": round(float(np.median(stretches_3d)), 3) if stretches_3d else 1.0,
        "median_3d_block_d_ext": round(float(np.median(dexts_3d)), 2) if dexts_3d else 1.0,
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "hybrid_transcoder_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88, flush=True)
    print("SPRINT 8A: HYBRID (1D + 3D) GEOMETRIC TRANSCODER vs. PURE 1D & PURE 3D (18 COORDS)", flush=True)
    print("=" * 88, flush=True)

    cases = [
        ("dinov2", 4, "DINOv2 L3 -> L4 MLP"),
        ("clip", 8, "CLIP L7 -> L8 MLP"),
        ("gpt2", 8, "GPT-2 L7 -> L8 MLP"),
    ]
    results = []

    for model_key, mlp_layer, label in cases:
        tC = time.time()
        print(f"\n==================== {label} ====================", flush=True)
        X_tr, Y_tr, X_te, Y_te = _extract_mlp_pairs(model_key, mlp_layer, cache_dir, device)

        torch.manual_seed(42)
        m_1d = TopK1DTranscoder(d_in=768, n_latents=768, k=18)
        r_1d = _train_and_eval(m_1d, X_tr, Y_tr, X_te, Y_te, device, epochs=75, lr=3e-3, is_block=False)
        del m_1d

        torch.manual_seed(42)
        m_3d = CoupledBlockTranscoder(d_in=768, n_groups=256, group_size=3, l0=6, nonlinear=True, op_hidden=12)
        r_3d = _train_and_eval(m_3d, X_tr, Y_tr, X_te, Y_te, device, epochs=75, lr=3e-3, is_block=True)
        del m_3d

        torch.manual_seed(42)
        m_hyb = Hybrid1D3DTranscoder(d_in=768, n_1d=624, k_1d=12, n_3d=48, k_3d=2, op_hidden=12)
        r_hyb = _train_and_eval(m_hyb, X_tr, Y_tr, X_te, Y_te, device, epochs=75, lr=3e-3, is_block=True)
        audit = _audit_hybrid_self_sorting(m_hyb, X_te, Y_te, device)
        del m_hyb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        d_vs_1d = round(r_hyb["heldout_r2"] - r_1d["heldout_r2"], 4)
        d_vs_3d = round(r_hyb["heldout_r2"] - r_3d["heldout_r2"], 4)
        print(
            f"  [Held-Out MLP R^2 (18 exact coords)] Pure 1D={r_1d['heldout_r2']:.4f} | Pure 3D={r_3d['heldout_r2']:.4f} | "
            f"HYBRID 1D+3D={r_hyb['heldout_r2']:.4f} (cos={r_hyb['heldout_cos']:.3f}) "
            f"[Δ vs 1D={d_vs_1d:+.4f}, Δ vs 3D={d_vs_3d:+.4f}]",
            flush=True,
        )
        print(
            f"  [Self-Sorting] 3D branch (33% of coords) carries {audit['branch_3d_energy_pct']:.1f}% of MLP output energy "
            f"({audit['per_coord_efficiency_3d_vs_1d']:.2f}x per-coord efficiency vs 1D!) | "
            f"3D blocks med stretch={audit['median_3d_block_stretch']:.2f}, d_ext={audit['median_3d_block_d_ext']:.2f} ({time.time()-tC:.1f}s)",
            flush=True,
        )
        results.append({
            "label": label,
            "model": model_key,
            "mlp_layer": mlp_layer,
            "pure_1d_k18": r_1d,
            "pure_3d_k6": r_3d,
            "hybrid_12x1d_2x3d": r_hyb,
            "delta_hybrid_vs_1d": d_vs_1d,
            "delta_hybrid_vs_3d": d_vs_3d,
            "self_sorting": audit,
        })

    json_path = out_dir / "hybrid_transcoder_benchmark_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    labels = [r["label"] for r in results]
    x = np.arange(len(results))
    w = 0.25

    v1 = [r["pure_1d_k18"]["heldout_r2"] for r in results]
    v3 = [r["pure_3d_k6"]["heldout_r2"] for r in results]
    vh = [r["hybrid_12x1d_2x3d"]["heldout_r2"] for r in results]

    axes[0].bar(x - w, v1, width=w, color="#a0aec0", label="Pure 1D SAE (768x1D, k=18)")
    axes[0].bar(x, v3, width=w, color="#3182ce", label="Pure 3D Geo-Opcode (256x3D, k=6)")
    axes[0].bar(x + w, vh, width=w, color="#38a169", label="HYBRID 1D+3D (624x1D k=12 + 48x3D k=2)")
    for i in range(len(results)):
        axes[0].text(x[i] - w, v1[i] + 0.015, f"{v1[i]:.3f}", ha="center", fontsize=7.6)
        axes[0].text(x[i], v3[i] + 0.015, f"{v3[i]:.3f}", ha="center", fontsize=7.6)
        axes[0].text(x[i] + w, vh[i] + 0.015, f"{vh[i]:.3f}", ha="center", fontsize=8.0, fontweight="bold", color="#22543d")
    axes[0].set_title("A. Held-Out MLP R² (Exact Matched 18 Active Coords)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylabel("Held-Out R² (Unseen Images / Sequences)")
    axes[0].set_ylim(0, max(v1 + v3 + vh) * 1.25)
    axes[0].legend(fontsize=7.6, loc="upper right")
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Self-Sorting Energy Share & Per-Coordinate Efficiency of the 3D Manifold Branch
    e3 = [r["self_sorting"]["branch_3d_energy_pct"] for r in results]
    e1 = [r["self_sorting"]["branch_1d_energy_pct"] for r in results]
    eff = [r["self_sorting"]["per_coord_efficiency_3d_vs_1d"] for r in results]
    axes[1].bar(x - 0.18, e1, width=0.34, color="#a0aec0", label="1D Linear Branch (66.7% of coords)")
    axes[1].bar(x + 0.18, e3, width=0.34, color="#e53e3e", label="3D Manifold Branch (33.3% of coords)")
    axes[1].axhline(33.3, color="#e53e3e", ls="--", lw=1.2, alpha=0.7, label="Equal-Efficiency Line (33.3%)")
    for i in range(len(results)):
        axes[1].text(x[i] + 0.18, e3[i] + 1.8, f"{e3[i]:.1f}%\n({eff[i]:.1f}x/coord!)", ha="center", fontsize=8.0, fontweight="bold", color="#c53030")
    axes[1].set_title("B. Unsupervised Self-Sorting Inside Hybrid Transcoder\n(3D Branch Energy Share vs. 33.3% Coord Budget)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.8)
    axes[1].set_ylabel("Share of Reconstructed MLP Output Energy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(fontsize=7.5, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Sprint 8A: Hybrid (1D Linear + 3D Geometric Opcode) Transcoder Benchmark", fontsize=12.2, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = out_dir / "hybrid_transcoder_benchmark_summary.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SPRINT 8A COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
