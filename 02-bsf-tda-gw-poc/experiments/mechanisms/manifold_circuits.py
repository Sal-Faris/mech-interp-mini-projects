"""Tangent-Space Manifold-to-Manifold Circuit Tracing (Vision & Language).

Builds the first prototype of the "Nonlinear Circuit Tracing" pillar of the
Sparse Geometric Atlas: tracing how infinitesimal motion *along* a compiled
intrinsic coordinate in Layer 3 causally drives specific downstream manifolds
in Layer 7 and Layer 11!

How It Works (Beginner's Guide to Pushforward Jacobians):
    1. Take a compiled Layer-3 manifold chart (`CircleChart` or `CurveChart`
       from `src/chart_compiler.py`), e.g.:
           - DINOv2 `L3 Blk 41` (Closed S^1 Color Wheel, theta in [0, 2pi))
           - GPT-2  `L3 Blk 46` (Curved Arc: Pronoun -> Person Role -> Name, t in [0, 1])
    2. At each real active patch/token i along the curve, compute its exact
       analytical unit tangent vector in R^768:
           v_tan = (d gamma / d theta) @ D_g
       plus an equal-norm random orthogonal control vector `v_rand` in R^768.
    3. Compute the exact directional pushforward Jacobian to Layer 7 and Layer 11
       via central finite differences (exact to O(eps^2) in one batched GPU pass!):
           J(v) = (h_target(h_3 + eps * v) - h_target(h_3 - eps * v)) / (2 * eps)
    4. Project J(v_tan) and J(v_rand) onto ALL 256 downstream BSF subspaces
       {D_h^(L7)} and {D_h^(L11)} and rank downstream blocks by:
           - Tangent coupling strength: E[||D_h J(v_tan)||_2]
           - Tangent selectivity:       E[||D_h J(v_tan)||_2] / E[||D_h J(v_rand)||_2]
    5. Plot a clean **Manifold-to-Manifold Circuit Diagram** (`outputs/manifold_circuits_diagram.png`)
       linking the Layer-3 source manifold to its strongest causally driven
       Layer-7 and Layer-11 downstream manifolds!
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer

from run_atlas import _embed_pixels, _get_encoder_layers, _load_vision_model, _num_prefix_tokens, _run_block
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.chart_compiler import _load_block_cloud, compile_block_chart
from src.geom_scanner import CLASS_COLORS
from src.natural_data import load_center_cropped_224, load_imagenette_subset


def _load_downstream_decoders(
    model_key: str,
    target_layers: List[int],
    cache_dir: Path,
    outputs_dir: Path,
    is_llm: bool,
) -> Dict[int, Dict[str, Any]]:
    census_path = outputs_dir / f"atlas_{model_key}_v2_g256" / f"atlas_{model_key}_census.json"
    census = json.load(open(census_path, encoding="utf-8"))
    out: Dict[int, Dict[str, Any]] = {}
    for L in target_layers:
        if is_llm:
            ckpt = torch.load(cache_dir / f"atlas_llm_bsf_{model_key}_l{L}_n1600_g256_b3_k6_ep120.pt", map_location="cpu", weights_only=False)
            rms = float(np.load(cache_dir / f"atlas_llm_{model_key}_l{L}_n1600_stats.npz")["global_rms"])
        else:
            ckpt = torch.load(cache_dir / f"atlas_bsf_{model_key}_l{L}_n3000_g256_b3_k6_ep120.pt", map_location="cpu", weights_only=False)
            rms = float(np.load(cache_dir / f"atlas_{model_key}_l{L}_n3000_stats.npz")["global_rms"])
        dec = ckpt["model"]["decoder"].numpy()  # (256, 3, 768)
        cls_map = {int(b["block_id"]): b["geometry_class"] for b in census["layers"][str(L)]["blocks"]}
        out[L] = {"decoder": dec, "rms": rms, "class_map": cls_map}
    return out


def _summarize_downstream_jacobians(
    j_tan_by_L: Dict[int, List[np.ndarray]],
    j_rand_by_L: Dict[int, List[np.ndarray]],
    downstream: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Project pushforward Jacobian vectors onto all 256 downstream BSF frames."""
    summary: Dict[str, Any] = {}
    for L, ds in downstream.items():
        dec = ds["decoder"]  # (256, 3, 768)
        rms = ds["rms"]
        cls_map = ds["class_map"]

        jt = np.stack(j_tan_by_L[L], axis=0) / rms   # (N, 768)
        jr = np.stack(j_rand_by_L[L], axis=0) / rms  # (N, 768)

        # Projection norms onto every downstream 3D block: (N, 256)
        proj_t = np.einsum("nd,gbd->ngb", jt, dec)
        proj_r = np.einsum("nd,gbd->ngb", jr, dec)
        sens_t = np.sqrt(np.sum(proj_t ** 2, axis=-1)).mean(axis=0)  # (256,)
        sens_r = np.sqrt(np.sum(proj_r ** 2, axis=-1)).mean(axis=0)  # (256,)
        ratio = sens_t / np.maximum(sens_r, 1e-8)

        # Total normalized pushforward gain (tangent vs random)
        total_tan = float(np.linalg.norm(jt, axis=-1).mean())
        total_rand = float(np.linalg.norm(jr, axis=-1).mean())

        # Rank top-8 downstream blocks by tangent coupling strength (among eligible blocks)
        eligible = [g for g in range(256) if g in cls_map]
        top_by_strength = sorted(eligible, key=lambda g: float(sens_t[g]), reverse=True)[:8]
        top_by_selectivity = sorted(eligible, key=lambda g: float(ratio[g]), reverse=True)[:8]

        # Concentration: fraction of top-10 block energy vs uniform 10/256 = 3.9%
        e_t = sens_t[eligible] ** 2
        top10_conc = float(np.sort(e_t)[::-1][:10].sum() / max(float(e_t.sum()), 1e-12))

        def _pack(ids: List[int]) -> List[Dict[str, Any]]:
            return [
                {
                    "block_id": int(g),
                    "geometry_class": cls_map[g],
                    "tangent_sens": round(float(sens_t[g]), 4),
                    "rand_sens": round(float(sens_r[g]), 4),
                    "selectivity_over_rand": round(float(ratio[g]), 2),
                }
                for g in ids
            ]

        summary[str(L)] = {
            "total_tangent_gain_over_rand": round(total_tan / max(total_rand, 1e-8), 3),
            "top10_energy_concentration_pct": round(100.0 * top10_conc, 1),
            "top_by_tangent_strength": _pack(top_by_strength),
            "top_by_selectivity": _pack(top_by_selectivity),
        }
        top1 = _pack(top_by_strength)[0]
        top1_sel = _pack(top_by_selectivity)[0]
        print(
            f"  -> Layer {L:2d}: total tangent gain = {summary[str(L)]['total_tangent_gain_over_rand']:.2f}x rand | "
            f"top10 energy={summary[str(L)]['top10_energy_concentration_pct']:.1f}% | "
            f"strongest=Blk {top1['block_id']} [{top1['geometry_class']}] ({top1['selectivity_over_rand']:.2f}x) | "
            f"most selective=Blk {top1_sel['block_id']} [{top1_sel['geometry_class']}] ({top1_sel['selectivity_over_rand']:.2f}x)",
            flush=True,
        )
    return summary


@torch.no_grad()
def trace_dinov2_color_wheel_circuit(cache_dir: Path, outputs_dir: Path, n_samples: int = 28, seed: int = 42) -> Dict[str, Any]:
    """Trace tangent pushforward Jacobian from DINOv2 L3 Blk 41 (Color Wheel) -> L7 & L11."""
    print("\n[Circuit:DINOv2] Tracing L3 Blk 41 (Color Wheel S1) tangent Jacobian -> L7 & L11...", flush=True)
    bundle = _load_block_cloud("dinov2", 3, 41, cache_dir, is_llm=False, seed=seed)
    chart, chart_stats = compile_block_chart(bundle["fps_u"], "Closed Ring (S1)")
    downstream = _load_downstream_decoders("dinov2", [7, 11], cache_dir, outputs_dir, is_llm=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_info = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    image_paths = data_info["image_paths"]
    sel_indices = bundle["stats"]["patch_indices"]
    n_sel = len(sel_indices)
    patch_img_ids = np.repeat(np.arange(3000, dtype=np.int32), n_sel)
    patch_pos_grid = np.tile(sel_indices, 3000)

    processor, vit = _load_vision_model("dinov2", device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens("dinov2", vit)
    d_g = bundle["d_g"]
    rms_l3 = bundle["global_rms"]
    eps = 0.25 * rms_l3  # Small clean tangent perturbation for exact central difference

    rng = np.random.default_rng(seed)
    picks = rng.choice(len(bundle["fps_u"]), size=min(n_samples, len(bundle["fps_u"])), replace=False)
    j_tan = {7: [], 11: []}
    j_rand = {7: [], 11: []}

    for loc in picks:
        u_i = bundle["fps_u"][loc]
        th_i = float(chart.encode(u_i))
        # Exact analytical unit tangent vector along the compiled S^1 ring in R^768!
        v_tan = chart.tangent(th_i) @ d_g  # unit vector in R^768
        v_tan = v_tan / max(float(np.linalg.norm(v_tan)), 1e-12)

        v_rand = rng.normal(0.0, 1.0, size=768).astype(np.float32)
        v_rand = v_rand - (v_rand @ d_g.T) @ d_g
        v_rand = v_rand / max(float(np.linalg.norm(v_rand)), 1e-12)

        gi = int(bundle["fps_ds_idx"][loc])
        img_i, pos_i = int(patch_img_ids[gi]), int(patch_pos_grid[gi])
        tok_i = n_prefix + pos_i

        im = load_center_cropped_224(image_paths[img_i])
        pv = processor(images=im, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
        h = _embed_pixels(vit, pv)
        for blk in enc_layers[:3]:
            h = _run_block(blk, h)

        # 4-way central difference batch: [+tan, -tan, +rand, -rand]
        h_b = h.repeat(4, 1, 1).clone()
        vt_t = torch.as_tensor(v_tan * eps, dtype=h_b.dtype, device=device)
        vr_t = torch.as_tensor(v_rand * eps, dtype=h_b.dtype, device=device)
        h_b[0, tok_i] += vt_t
        h_b[1, tok_i] -= vt_t
        h_b[2, tok_i] += vr_t
        h_b[3, tok_i] -= vr_t

        for idx_l in range(3, 11):
            h_b = _run_block(enc_layers[idx_l], h_b)
            out_layer = idx_l + 1
            if out_layer in (7, 11):
                # Central difference Jacobian normalized by input step scale (eps / rms_l3 = 0.25)
                denom = 2.0 * (eps / rms_l3)
                j_tan[out_layer].append(((h_b[0, tok_i] - h_b[1, tok_i]) / denom).cpu().numpy())
                j_rand[out_layer].append(((h_b[2, tok_i] - h_b[3, tok_i]) / denom).cpu().numpy())

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "source": {"model": "dinov2", "layer": 3, "block_id": 41, "label": "Color Wheel (Closed S1 Ring)", **chart_stats},
        "downstream": _summarize_downstream_jacobians(j_tan, j_rand, downstream),
    }


@torch.no_grad()
def trace_gpt2_pronoun_arc_circuit(cache_dir: Path, outputs_dir: Path, n_samples: int = 28, seed: int = 42) -> Dict[str, Any]:
    """Trace tangent pushforward Jacobian from GPT-2 L3 Blk 46 (Pronoun->Name Arc) -> L7 & L11."""
    print("\n[Circuit:GPT-2] Tracing L3 Blk 46 (Pronoun->Role->Name Arc) tangent Jacobian -> L7 & L11...", flush=True)
    bundle = _load_block_cloud("gpt2", 3, 46, cache_dir, is_llm=True, seed=seed)
    chart, chart_stats = compile_block_chart(bundle["fps_u"], "Curved Arc")
    downstream = _load_downstream_decoders("gpt2", [7, 11], cache_dir, outputs_dir, is_llm=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, lm = _load_llm("gpt2", device=device)
    _, blocks, _ = _get_lm_backbone_and_blocks(lm)
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=1600, seq_len=128, seed=42)
    tok_seq_ids = np.repeat(np.arange(len(token_seqs), dtype=np.int32), 120)
    tok_pos_ids = np.tile(np.arange(8, 128, dtype=np.int32), len(token_seqs))

    d_g = bundle["d_g"]
    rms_l3 = bundle["global_rms"]
    eps = 0.25 * rms_l3

    rng = np.random.default_rng(seed)
    picks = rng.choice(len(bundle["fps_u"]), size=min(n_samples, len(bundle["fps_u"])), replace=False)
    j_tan = {7: [], 11: []}
    j_rand = {7: [], 11: []}

    for loc in picks:
        u_i = bundle["fps_u"][loc]
        t_i = float(chart.encode(u_i))
        v_tan = chart.tangent(t_i) @ d_g
        v_tan = v_tan / max(float(np.linalg.norm(v_tan)), 1e-12)

        v_rand = rng.normal(0.0, 1.0, size=768).astype(np.float32)
        v_rand = v_rand - (v_rand @ d_g.T) @ d_g
        v_rand = v_rand / max(float(np.linalg.norm(v_rand)), 1e-12)

        gi = int(bundle["fps_ds_idx"][loc])
        seq_i, pos_i = int(tok_seq_ids[gi]), int(tok_pos_ids[gi])
        inp = torch.as_tensor(token_seqs[seq_i : seq_i + 1], dtype=torch.long, device=device)
        out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
        h3 = out.hidden_states[3].detach()

        h_b = h3.repeat(4, 1, 1).clone()
        vt_t = torch.as_tensor(v_tan * eps, dtype=h_b.dtype, device=device)
        vr_t = torch.as_tensor(v_rand * eps, dtype=h_b.dtype, device=device)
        h_b[0, pos_i] += vt_t
        h_b[1, pos_i] -= vt_t
        h_b[2, pos_i] += vr_t
        h_b[3, pos_i] -= vr_t

        for idx_l in range(3, 11):
            out_b = blocks[idx_l](h_b)
            h_b = out_b[0] if isinstance(out_b, tuple) else out_b
            out_layer = idx_l + 1
            if out_layer in (7, 11):
                denom = 2.0 * (eps / rms_l3)
                j_tan[out_layer].append(((h_b[0, pos_i] - h_b[1, pos_i]) / denom).cpu().numpy())
                j_rand[out_layer].append(((h_b[2, pos_i] - h_b[3, pos_i]) / denom).cpu().numpy())

    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "source": {"model": "gpt2", "layer": 3, "block_id": 46, "label": "Pronoun->Name (Curved Arc)", **chart_stats},
        "downstream": _summarize_downstream_jacobians(j_tan, j_rand, downstream),
    }


def plot_circuit_diagrams(dino_circ: Dict[str, Any], gpt_circ: Dict[str, Any], out_path: Path) -> None:
    """Render side-by-side Manifold-to-Manifold Tangent Jacobian Circuit Diagrams."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))

    for ax, circ, title in [
        (axes[0], dino_circ, "Vision Circuit: DINOv2 L3 Blk 41 (Color Wheel S1) -> L7 & L11"),
        (axes[1], gpt_circ, "Language Circuit: GPT-2 L3 Blk 46 (Pronoun->Name Arc) -> L7 & L11"),
    ]:
        ax.set_xlim(-0.15, 2.55)
        ax.set_ylim(-0.3, 5.4)
        ax.axis("off")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

        # Source box at x=0.1, y=2.5
        src = circ["source"]
        src_col = "#e53e3e" if "S1" in src["chart_type"] else "#dd6b20"
        ax.text(
            0.05, 2.55,
            f"L3 Blk {src['block_id']}\n{src['label']}\nChart R2={src['chart_r2']:.2f}",
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=src_col, alpha=0.22, edgecolor=src_col, lw=2.0),
        )

        # Draw top-5 L7 and top-5 L11 downstream blocks by tangent coupling strength
        for col_x, L_str, heading in [(1.15, "7", "Layer 7 Driven Blocks"), (2.25, "11", "Layer 11 Driven Blocks")]:
            ds = circ["downstream"][L_str]
            ax.text(
                col_x, 5.15,
                f"{heading}\n(Gain={ds['total_tangent_gain_over_rand']:.2f}x rand)",
                ha="center", va="center", fontsize=9.0, fontweight="bold",
            )
            top5 = ds["top_by_tangent_strength"][:5]
            max_s = max(r["tangent_sens"] for r in top5)
            ys = [4.2, 3.35, 2.5, 1.65, 0.8]
            for r, y_pos in zip(top5, ys):
                cls = r["geometry_class"]
                col = CLASS_COLORS.get(cls, "#718096")
                lw = 1.0 + 3.2 * (r["tangent_sens"] / max(max_s, 1e-8))
                # Edge from source -> L7 (and faint skip/cascade lines L7 -> L11)
                if L_str == "7":
                    ax.annotate(
                        "", xy=(col_x - 0.36, y_pos), xytext=(0.42, 2.55),
                        arrowprops=dict(arrowstyle="->", color=col, lw=lw, alpha=0.75),
                    )
                else:
                    ax.annotate(
                        "", xy=(col_x - 0.36, y_pos), xytext=(1.50, 2.55),
                        arrowprops=dict(arrowstyle="->", color=col, lw=lw, alpha=0.55, linestyle="--"),
                    )
                short_cls = cls.replace("Packed Linear (LRH)", "Packed Linear").replace("Branching / Starburst", "Branching")
                ax.text(
                    col_x, y_pos,
                    f"L{L_str} Blk {r['block_id']} [{short_cls}]\nJ={r['tangent_sens']:.2f} ({r['selectivity_over_rand']:.1f}x rand)",
                    ha="center", va="center", fontsize=7.8,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=col, alpha=0.18, edgecolor=col, lw=1.4),
                )

    fig.suptitle("Tangent-Space Manifold-to-Manifold Circuit Tracing (Exact Pushforward Jacobians)", fontsize=12.8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    dino_c = trace_dinov2_color_wheel_circuit(cache_dir, outputs_dir)
    gpt_c = trace_gpt2_pronoun_arc_circuit(cache_dir, outputs_dir)

    report = {
        "dinov2_color_wheel_circuit": dino_c,
        "gpt2_pronoun_arc_circuit": gpt_c,
        "runtime_sec": round(time.time() - t0, 2),
    }
    json_path = outputs_dir / "manifold_circuits_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_path = outputs_dir / "manifold_circuits_diagram.png"
    plot_circuit_diagrams(dino_c, gpt_c, plot_path)

    print(f"\n=== MANIFOLD-TO-MANIFOLD CIRCUIT TRACING COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON : {json_path}", flush=True)
    print(f"Saved Plot : {plot_path}", flush=True)


if __name__ == "__main__":
    main()
