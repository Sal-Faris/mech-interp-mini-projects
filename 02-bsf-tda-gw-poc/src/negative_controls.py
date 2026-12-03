"""Random-Input & Untrained-Model Negative Controls (Layer 7, Vision & Language).

Directly tests the critical negative-control question:
    "What happens to our 9-class geometric census when you feed RANDOM INPUTS
    into a trained model, or feed REAL INPUTS into an UNTRAINED random model?"

Runs 4 crisp Layer 7 negative controls (`G=256 x 3D, l0=6, epochs=100`) and
compares them directly against our trained-model + real-data baselines:

    1. `dinov2_white_noise`: Trained DINOv2-base L7 on 1,500 random white-noise RGB images
    2. `untrained_vit_real`: Randomly initialized ViT-base L7 on 1,500 real Imagenette photos
    3. `gpt2_random_tokens`: Trained GPT-2 L7 on 800 uniform-random token-ID sequences
    4. `untrained_gpt2_real`: Randomly initialized GPT-2 L7 on 800 real WikiText-2 sequences

Together, (Trained + Real) vs. (Trained + Random Inputs) vs. (Untrained + Real)
cleanly separates:
    - Raw input-data statistics (Untrained + Real)
    - Architecture / LayerNorm / GELU effects (Trained + Random Inputs)
    - Genuine learned representation geometry (Trained + Real)
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from run_atlas import (
    MODEL_SPECS,
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
    _select_patch_indices,
)
from run_llm_atlas import build_token_sequences
from src.bsf_train import encode_blocks, train_bsf
from src.geom_scanner import CLASS_COLORS, CLASS_ORDER, compute_subspace_affinity_matrix, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset


def _normalize_in_place(raw_f16: np.ndarray) -> np.ndarray:
    """Per-position mean subtraction + global RMS = sqrt(d) scaling in-place."""
    d_hidden = raw_f16.shape[-1]
    arr = raw_f16.astype(np.float32)
    mu_pos = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
    arr -= mu_pos[None, :, :]
    mean_sq = float(np.mean(np.sum(arr * arr, axis=-1, dtype=np.float64)))
    rms = math.sqrt(max(mean_sq, 1e-12)) / math.sqrt(float(d_hidden))
    arr /= np.float32(rms)
    return arr


@torch.no_grad()
def _extract_dinov2_layer7(
    untrained: bool,
    white_noise: bool,
    image_paths: List[Path],
    n_images: int = 1500,
    layer: int = 7,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = MODEL_SPECS["dinov2"]
    sel_indices = _select_patch_indices(int(spec["grid_size"]), all_patches=False)
    n_sel = len(sel_indices)

    processor, vit_trained = _load_vision_model("dinov2", device=device)
    if untrained:
        cfg = vit_trained.config
        del vit_trained
        torch.manual_seed(seed)
        vit = AutoModel.from_config(cfg).to(device).eval()
    else:
        vit = vit_trained

    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens("dinov2", vit)
    d_hidden = int(vit.config.hidden_size)
    buf = np.empty((n_images, n_sel, d_hidden), dtype=np.float16)
    rng = np.random.default_rng(seed)

    batch_size = 32
    for start in range(0, n_images, batch_size):
        end = min(start + batch_size, n_images)
        bsz = end - start
        if white_noise:
            # Standardized random RGB pixels (exact same shape/dtype as processed images)
            pv = torch.as_tensor(
                rng.normal(0.0, 1.0, size=(bsz, 3, 224, 224)).astype(np.float32),
                device=device,
            )
        else:
            imgs = [load_center_cropped_224(p) for p in image_paths[start:end]]
            pv = processor(images=imgs, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)

        h = _embed_pixels(vit, pv)
        for idx_blk, blk in enumerate(enc_layers[:layer], start=1):
            h = _run_block(blk, h)
        buf[start:end] = h[:, n_prefix:, :][:, sel_indices, :].cpu().numpy().astype(np.float16)

    del vit
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    norm_arr = _normalize_in_place(buf)
    del buf
    flat = norm_arr.reshape(-1, d_hidden)
    img_ids = np.repeat(np.arange(n_images, dtype=np.int32), n_sel)
    return flat, img_ids


@torch.no_grad()
def _extract_gpt2_layer7(
    untrained: bool,
    random_tokens: bool,
    token_seqs: np.ndarray,
    n_sequences: int = 800,
    layer: int = 7,
    skip_prefix: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if untrained:
        cfg = AutoConfig.from_pretrained("gpt2", local_files_only=True)
        torch.manual_seed(seed)
        lm = AutoModelForCausalLM.from_config(cfg).to(device).eval()
    else:
        lm = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device).eval()

    seq_len = token_seqs.shape[1]
    n_sel = seq_len - skip_prefix
    d_hidden = int(lm.config.hidden_size)
    vocab_size = int(lm.config.vocab_size)
    buf = np.empty((n_sequences, n_sel, d_hidden), dtype=np.float16)
    rng = np.random.default_rng(seed)

    batch_size = 16
    for start in range(0, n_sequences, batch_size):
        end = min(start + batch_size, n_sequences)
        if random_tokens:
            inp_np = rng.integers(0, vocab_size, size=(end - start, seq_len), dtype=np.int64)
            inp = torch.as_tensor(inp_np, dtype=torch.long, device=device)
        else:
            inp = torch.as_tensor(token_seqs[start:end], dtype=torch.long, device=device)
        out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
        buf[start:end] = out.hidden_states[layer][:, skip_prefix:, :].cpu().numpy().astype(np.float16)

    del lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    norm_arr = _normalize_in_place(buf)
    del buf
    flat = norm_arr.reshape(-1, d_hidden)
    seq_ids = np.repeat(np.arange(n_sequences, dtype=np.int32), n_sel)
    return flat, seq_ids


def _run_bsf_and_scan_control(
    name: str,
    flat_acts: np.ndarray,
    group_ids: np.ndarray,
    n_groups: int = 256,
    l0: int = 6,
    epochs: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n--- Control: {name} (N={len(flat_acts):,} vectors) ---", flush=True)
    model_bsf, bsf_metrics = train_bsf(
        activations=flat_acts,
        n_groups=n_groups,
        group_size=3,
        l0=l0,
        epochs=epochs,
        batch_size=2048,
        lr=3e-3,
        resample_dead=True,
        seed=seed,
        verbose=False,
    )
    decoder_np = model_bsf.decoder.detach().cpu().numpy()
    omega = compute_subspace_affinity_matrix(decoder_np)
    off_diag = omega[~np.eye(n_groups, dtype=bool)]
    high_overlap = int(np.sum(off_diag > 0.5) // 2)

    enc = encode_blocks(model_bsf, flat_acts, batch_size=4096, return_u=False)
    scanned = scan_all_blocks(
        z_codes=enc["z"],
        active_mask=enc["active_mask"],
        min_active=150,
        image_ids=group_ids,
        min_images=25,
        n_fps=200,
        n_null=15,
        seed=seed,
        verbose=False,
    )
    del enc, model_bsf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    counts = {c: 0 for c in CLASS_ORDER}
    for r in scanned:
        counts[r["geometry_class"]] = counts.get(r["geometry_class"], 0) + 1

    n_elig = max(len(scanned), 1)
    nl_cls = ["Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "Branching / Starburst", "2D Sheet / Disk", "Discrete Clusters"]
    lin_cls = ["Linear Slider", "Packed Linear (LRH)"]
    nl_pct = 100.0 * sum(counts[c] for c in nl_cls) / n_elig
    lin_pct = 100.0 * sum(counts[c] for c in lin_cls) / n_elig
    null_pct = 100.0 * counts["Unstructured / Null-Matched"] / n_elig

    print(
        f"  [{name}] R^2={bsf_metrics['r2']:.3f} | elig={len(scanned)}/{n_groups} | Om>0.5={high_overlap} | "
        f"Nonlinear={nl_pct:.1f}% | Lin+LRH={lin_pct:.1f}% | Null={null_pct:.1f}%",
        flush=True,
    )
    for c in CLASS_ORDER:
        if counts[c] > 0:
            print(f"    - {c:<28}: {counts[c]:3d} ({100.0 * counts[c] / n_elig:5.1f}%)", flush=True)

    return {
        "name": name,
        "bsf_r2": round(float(bsf_metrics["r2"]), 4),
        "dead_blocks": int(bsf_metrics["dead_blocks"]),
        "n_eligible": len(scanned),
        "high_overlap_pairs_gt_0.5": high_overlap,
        "nonlinear_pct": round(nl_pct, 2),
        "linear_plus_lrh_pct": round(lin_pct, 2),
        "unstructured_null_pct": round(null_pct, 2),
        "class_counts": counts,
    }


def plot_negative_controls(report: Dict[str, Any], out_path: Path) -> None:
    entries = [
        ("DINOv2 L7\nTrained + Real", report["baselines"]["dinov2_l7_real"]),
        ("DINOv2 L7\nTrained + Noise", report["controls"]["dinov2_white_noise"]),
        ("ViT L7\nUntrained + Real", report["controls"]["untrained_vit_real"]),
        ("GPT-2 L7\nTrained + Real", report["baselines"]["gpt2_l7_real"]),
        ("GPT-2 L7\nTrained + RandTok", report["controls"]["gpt2_random_tokens"]),
        ("GPT-2 L7\nUntrained + Real", report["controls"]["untrained_gpt2_real"]),
    ]

    fig, ax = plt.subplots(figsize=(14.0, 5.5))
    x = np.arange(len(entries))
    bottom = np.zeros(len(entries))
    for cls in CLASS_ORDER:
        pcts = [
            100.0 * e["class_counts"].get(cls, 0) / max(int(e["n_eligible"]), 1)
            for _, e in entries
        ]
        ax.bar(x, pcts, bottom=bottom, label=cls, color=CLASS_COLORS[cls], width=0.58)
        bottom += np.array(pcts)

    ax.axvline(2.5, color="black", linestyle="--", lw=1.2, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{lbl}\n(R2={e['bsf_r2']:.2f}, n={e['n_eligible']})" for lbl, e in entries],
        fontsize=8.8,
    )
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of Active BSF Blocks")
    ax.set_title("Negative Controls (Layer 7): Trained+Real vs. Random Inputs vs. Untrained Models")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_negative_controls() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    print("\n" + "=" * 84, flush=True)
    print("RANDOM-INPUT & UNTRAINED-MODEL NEGATIVE CONTROLS (LAYER 7)", flush=True)
    print("=" * 84, flush=True)

    # Load our Trained + Real Layer 7 baselines from existing censuses
    dino_c = json.load(open(outputs_dir / "atlas_dinov2_v2_g256" / "atlas_dinov2_census.json", encoding="utf-8"))["layers"]["7"]
    gpt_c = json.load(open(outputs_dir / "atlas_gpt2_v2_g256" / "atlas_gpt2_census.json", encoding="utf-8"))["layers"]["7"]

    def _pack_base(ld):
        n_el = max(int(ld["n_eligible"]), 1)
        cc = ld["class_counts"]
        nl = ["Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "Branching / Starburst", "2D Sheet / Disk", "Discrete Clusters"]
        return {
            "bsf_r2": round(float(ld["bsf_metrics"]["r2"]), 4),
            "n_eligible": int(ld["n_eligible"]),
            "nonlinear_pct": round(100.0 * sum(cc.get(c, 0) for c in nl) / n_el, 2),
            "linear_plus_lrh_pct": round(100.0 * (cc.get("Linear Slider", 0) + cc.get("Packed Linear (LRH)", 0)) / n_el, 2),
            "unstructured_null_pct": round(100.0 * cc.get("Unstructured / Null-Matched", 0) / n_el, 2),
            "class_counts": cc,
        }

    data_info = load_imagenette_subset(cache_dir, n_images=1500, seed=42)
    image_paths = data_info["image_paths"]
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    token_seqs = build_token_sequences(cache_dir / "wikitext2_raw.txt", tok, n_sequences=800, seq_len=128, seed=42)

    controls: Dict[str, Any] = {}

    # 1. Trained DINOv2 L7 on White-Noise RGB images
    flat, gids = _extract_dinov2_layer7(untrained=False, white_noise=True, image_paths=image_paths, n_images=1500)
    controls["dinov2_white_noise"] = _run_bsf_and_scan_control("dinov2_white_noise", flat, gids, seed=42)
    del flat, gids
    gc.collect()

    # 2. Untrained Random ViT L7 on Real Imagenette photos
    flat, gids = _extract_dinov2_layer7(untrained=True, white_noise=False, image_paths=image_paths, n_images=1500)
    controls["untrained_vit_real"] = _run_bsf_and_scan_control("untrained_vit_real", flat, gids, seed=42)
    del flat, gids
    gc.collect()

    # 3. Trained GPT-2 L7 on Random Uniform Token IDs
    flat, gids = _extract_gpt2_layer7(untrained=False, random_tokens=True, token_seqs=token_seqs, n_sequences=800)
    controls["gpt2_random_tokens"] = _run_bsf_and_scan_control("gpt2_random_tokens", flat, gids, seed=42)
    del flat, gids
    gc.collect()

    # 4. Untrained Random GPT-2 L7 on Real WikiText-2
    flat, gids = _extract_gpt2_layer7(untrained=True, random_tokens=False, token_seqs=token_seqs, n_sequences=800)
    controls["untrained_gpt2_real"] = _run_bsf_and_scan_control("untrained_gpt2_real", flat, gids, seed=42)
    del flat, gids
    gc.collect()

    report = {
        "layer": 7,
        "baselines": {
            "dinov2_l7_real": _pack_base(dino_c),
            "gpt2_l7_real": _pack_base(gpt_c),
        },
        "controls": controls,
        "runtime_sec": round(time.time() - t0, 2),
    }
    json_path = outputs_dir / "negative_controls_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_path = outputs_dir / "negative_controls_comparison.png"
    plot_negative_controls(report, plot_path)

    print(f"\n=== NEGATIVE CONTROLS COMPLETE in {report['runtime_sec']}s ===", flush=True)
    print(f"Saved JSON : {json_path}", flush=True)
    print(f"Saved Plot : {plot_path}", flush=True)


if __name__ == "__main__":
    run_negative_controls()
