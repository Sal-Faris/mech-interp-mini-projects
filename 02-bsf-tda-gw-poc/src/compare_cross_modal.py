"""4-Model Cross-Modal Geometric Atlas Comparison (12L x 768D Transformers).

Compares four identical-architecture (12-layer, 768-dim) Transformers trained with
completely different objectives & modalities, all scanned by the exact same blind
9-class GrassmannianBSF + geometric/LRH scanner:

    1. DINOv2-base        (Self-Supervised Vision)
    2. CLIP ViT-B/16      (Contrastive Image-Text Vision)
    3. ViT-B/16 Supervised (1,000-Class Supervised ImageNet Vision)
    4. GPT-2 Small        (Autoregressive Natural Language)

Generates:
    - `outputs/cross_modal_4model_atlas.png`:
      4 side-by-side 9-class periodic tables + 3 cross-modal depth-law overlays
      (Nonlinear Manifolds %, Linear + Packed LRH %, and BSF Reconstruction R^2).
    - `outputs/cross_modal_summary.json`:
      Full structured summary across all 4 models and 3 depths (L3, L7, L11).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.geom_scanner import CLASS_COLORS, CLASS_ORDER


MODELS_4: List[Tuple[str, str, str]] = [
    ("dinov2", "DINOv2-base\n(Self-Sup Vision)", "#2b6cb0"),
    ("clip", "CLIP ViT-B/16\n(Image-Text Vision)", "#e53e3e"),
    ("vit_sup", "ViT-B/16\n(Supervised Vision)", "#38a169"),
    ("gpt2", "GPT-2 Small\n(Autoregressive LM)", "#805ad5"),
]

NONLINEAR_CLASSES = [
    "Closed Ring (S1)",
    "Helix / 3D Curve",
    "Curved Arc",
    "Branching / Starburst",
    "2D Sheet / Disk",
    "Discrete Clusters",
]
LINEAR_CLASSES = ["Linear Slider", "Packed Linear (LRH)"]
NULL_CLASSES = ["Unstructured / Null-Matched"]


def _pct(layer_dict: Dict[str, Any], classes: List[str]) -> float:
    n_elig = max(int(layer_dict["n_eligible"]), 1)
    return 100.0 * sum(int(layer_dict["class_counts"].get(c, 0)) for c in classes) / n_elig


def run_cross_modal_comparison(tag: str = "v2_g256") -> Dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    layers = [3, 7, 11]

    loaded: Dict[str, Dict[str, Any]] = {}
    for key, _, _ in MODELS_4:
        p = outputs_dir / f"atlas_{key}_{tag}" / f"atlas_{key}_census.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing census JSON for '{key}': {p}")
        with open(p, encoding="utf-8") as f:
            loaded[key] = json.load(f)

    # Print crisp terminal summary table
    print("\n" + "=" * 96)
    print("4-MODEL CROSS-MODAL GEOMETRIC ATLAS (ALL 12L x 768D TRANSFORMERS, G=256 x 3D, l0=6)")
    print("=" * 96)
    print(
        f"{'Model':<12} {'L':>2} | {'BSF R^2':>7} {'Elig':>4} {'Om>0.5':>6} | "
        f"{'Nonlinear%':>10} {'Lin+LRH%':>9} {'Null%':>6} | {'Rings':>5} {'Arcs':>4} {'Brnch':>5} {'2DSh':>4} {'Clust':>5} {'Causal Wins'}"
    )
    print("-" * 96)

    summary: Dict[str, Any] = {"tag": tag, "layers": layers, "models": {}}
    for key, label, _ in MODELS_4:
        summary["models"][key] = {"label": label.replace("\n", " "), "layers": {}}
        for L in layers:
            ld = loaded[key]["layers"][str(L)]
            cc = ld["class_counts"]
            nl = _pct(ld, NONLINEAR_CLASSES)
            lin = _pct(ld, LINEAR_CLASSES)
            nul = _pct(ld, NULL_CLASSES)
            r2 = float(ld["bsf_metrics"]["r2"])
            om_pairs = int(ld.get("high_overlap_pairs_gt_0.5", 0))

            c_dict = ld.get("causal_curve_vs_chord", {})
            if c_dict:
                wins = sum(1 for v in c_dict.values() if v.get("curve_beats_chord_target"))
                mean_ratio = float(np.mean([v["curve_over_rand_ratio"] for v in c_dict.values()]))
                c_str = f"{wins}/{len(c_dict)} ({mean_ratio:.2f}x)"
            else:
                wins, mean_ratio, c_str = 0, 0.0, "n/a (target)"

            print(
                f"{key:<12} {L:2d} | {r2:7.3f} {ld['n_eligible']:4d} {om_pairs:6d} | "
                f"{nl:9.1f}% {lin:8.1f}% {nul:5.1f}% | "
                f"{cc.get('Closed Ring (S1)', 0):5d} {cc.get('Curved Arc', 0):4d} "
                f"{cc.get('Branching / Starburst', 0):5d} {cc.get('2D Sheet / Disk', 0):4d} "
                f"{cc.get('Discrete Clusters', 0):5d} {c_str}"
            )
            summary["models"][key]["layers"][str(L)] = {
                "r2": round(r2, 4),
                "n_eligible": int(ld["n_eligible"]),
                "high_overlap_pairs_gt_0.5": om_pairs,
                "nonlinear_pct": round(nl, 2),
                "linear_plus_lrh_pct": round(lin, 2),
                "unstructured_null_pct": round(nul, 2),
                "class_counts": cc,
                "causal_curve_vs_chord_wins": f"{wins}/{len(c_dict)}" if c_dict else None,
                "causal_mean_shift_over_rand": round(mean_ratio, 3) if c_dict else None,
            }
        print("-" * 96)

    # Build 2-row publication-grade figure
    fig = plt.figure(figsize=(19.5, 9.8))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.95)

    # Top row: 4 stacked 9-class periodic table bar charts (each spans 3 columns)
    x = np.arange(len(layers))
    for i, (key, title, _) in enumerate(MODELS_4):
        ax = fig.add_subplot(gs[0, i * 3 : (i + 1) * 3])
        bottom = np.zeros(len(layers))
        for cls in CLASS_ORDER:
            pcts = [_pct(loaded[key]["layers"][str(L)], [cls]) for L in layers]
            ax.bar(x, pcts, bottom=bottom, label=cls, color=CLASS_COLORS[cls], width=0.56)
            bottom += np.array(pcts)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"L{L}\n(R2={loaded[key]['layers'][str(L)]['bsf_metrics']['r2']:.2f})" for L in layers],
            fontsize=8.5,
        )
        ax.set_ylim(0, 102)
        if i == 0:
            ax.set_ylabel("% of Active BSF Blocks")
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
        if i == 1:
            ax.legend(loc="upper center", bbox_to_anchor=(1.1, -0.19), ncol=5, fontsize=8.3)

    # Bottom row: 3 cross-modal depth-law comparison overlays (each spans 4 columns)
    ax_nl = fig.add_subplot(gs[1, 0:4])
    ax_lin = fig.add_subplot(gs[1, 4:8])
    ax_r2 = fig.add_subplot(gs[1, 8:12])

    markers = ["o", "s", "^", "D"]
    styles = ["-", "--", "-.", ":"]
    for (key, title, col), mk, ls in zip(MODELS_4, markers, styles):
        short = title.split("\n")[0]
        nl_vals = [_pct(loaded[key]["layers"][str(L)], NONLINEAR_CLASSES) for L in layers]
        lin_vals = [_pct(loaded[key]["layers"][str(L)], LINEAR_CLASSES) for L in layers]
        r2_vals = [float(loaded[key]["layers"][str(L)]["bsf_metrics"]["r2"]) for L in layers]

        ax_nl.plot(layers, nl_vals, marker=mk, linestyle=ls, lw=2.3, color=col, label=short)
        ax_lin.plot(layers, lin_vals, marker=mk, linestyle=ls, lw=2.3, color=col, label=short)
        ax_r2.plot(layers, r2_vals, marker=mk, linestyle=ls, lw=2.3, color=col, label=short)

    for ax, ylabel, title in [
        (ax_nl, "% of Active Blocks", "Nonlinear Manifolds Across Depth"),
        (ax_lin, "% of Active Blocks", "Linear + Packed Linear (LRH) Across Depth"),
        (ax_r2, "3D BSF Reconstruction R^2", "Subspace Compression (BSF R^2) Across Depth"),
    ]:
        ax.set_xticks(layers)
        ax.set_xlabel("Transformer Layer")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Cross-Modal Blind Geometric Atlas: 4 Transformers (12L x 768D, G=256 x 3D BSF)",
        fontsize=13.5,
        y=0.98,
    )
    chart_path = outputs_dir / "cross_modal_4model_atlas.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    json_path = outputs_dir / "cross_modal_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved 4-model cross-modal chart : {chart_path}")
    print(f"Saved 4-model summary JSON      : {json_path}")
    return summary


if __name__ == "__main__":
    run_cross_modal_comparison()
