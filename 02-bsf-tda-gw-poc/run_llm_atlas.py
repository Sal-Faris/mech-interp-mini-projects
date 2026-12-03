"""Blind Natural-Language Geometric Atlas for Autoregressive Transformers (GPT-2 / Pythia).

Cross-modal counterpart to `run_atlas.py` using the EXACT SAME:
    - 3D GrassmannianBSF (`n_groups=256, group_size=3, l0=6`)
    - 9-family calibrated geometric + Packed Linear (LRH) scanner (`src/geom_scanner.py`)
    - Causal "Curve vs. Chord" downstream patching (`L3/L7 -> L11`)
    - Matched transformer depth & width (`12 layers x 768D`, Layers 3, 7, 11)

Key LLM-Specific Scientific Safeguards (Beginner's Guide):
    1. **Skip Attention-Sink Prefix Tokens (positions 0..7):**
       Early positions (especially position 0) in GPT-2 carry huge norm spikes
       ("attention sinks"). Keeping positions 8..127 (120 tokens/sequence x 1,600
       WikiText-2 sequences = 192,000 tokens) avoids norm-outlier artifacts.
    2. **Per-Position Mean Subtraction (`mu_pos`):**
       Just as we subtract per-patch-location mean in ViTs to remove static 2D
       positional embeddings, subtracting `mu_pos` removes static GPT-2 positional
       embeddings (`wpe`) so every discovered curve/ring reflects *contextual*
       language geometry rather than trivial token-index curves!
    3. **Readable Token-Context Galleries:**
       Instead of image patch thumbnails, each gallery pairs the 3D manifold cloud
       with the exact highlighted `[token]` and surrounding context ordered along
       the discovered ring, arc, branch, or 2D sheet.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_atlas import _order_points_along_manifold, plot_depth_periodic_table
from src.bsf_train import GrassmannianBSF, encode_blocks, train_bsf
from src.geom_scanner import CLASS_ORDER, compute_subspace_affinity_matrix, scan_all_blocks


LLM_SPECS: Dict[str, Dict[str, Any]] = {
    "gpt2": {
        "hf_id": "gpt2",
        "layers": [3, 7, 11],
    },
    "pythia-160m": {
        "hf_id": "EleutherAI/pythia-160m-deduped",
        "layers": [3, 7, 11],
    },
}


def _load_llm(model_key: str, device: str):
    hf_id = LLM_SPECS[model_key]["hf_id"]
    try:
        tok = AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(hf_id, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model.to(device).eval()
    return tok, model


def _get_lm_backbone_and_blocks(model):
    """Return (backbone, blocks, is_gpt2_style) for GPT-2 and GPT-NeoX/Pythia."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer, list(model.transformer.h), "gpt2"
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox, list(model.gpt_neox.layers), "neox"
    raise AttributeError("Unsupported causal LM architecture")


def build_token_sequences(
    text_path: Path,
    tokenizer,
    n_sequences: int = 1600,
    seq_len: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Pack natural prose paragraphs into deterministic `(n_sequences, seq_len)` token IDs."""
    text = text_path.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.splitlines() if len(p.strip()) >= 80]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(paragraphs))

    # Concatenate shuffled paragraphs separated by EOS so sequences cover diverse topics
    all_ids: List[int] = []
    eos_id = tokenizer.eos_token_id
    target_tokens = n_sequences * seq_len
    for idx in perm:
        ids = tokenizer.encode(paragraphs[int(idx)], add_special_tokens=False)
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(int(eos_id))
        if len(all_ids) >= target_tokens:
            break

    n_avail = len(all_ids) // seq_len
    arr = np.asarray(all_ids[: n_avail * seq_len], dtype=np.int32).reshape(n_avail, seq_len)
    return arr[:n_sequences]


def extract_multilayer_llm(
    model_key: str,
    token_seqs: np.ndarray,
    cache_dir: Path,
    layers: List[int],
    skip_prefix: int = 8,
    batch_size: int = 16,
    device: str | None = None,
) -> Dict[int, Dict[str, Any]]:
    """Extract and cache per-position-centered residual activations across `layers`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_seqs, seq_len = token_seqs.shape
    n_sel = seq_len - skip_prefix

    layer_files = {
        L: (
            cache_dir / f"atlas_llm_{model_key}_l{L}_n{n_seqs}_norm.npy",
            cache_dir / f"atlas_llm_{model_key}_l{L}_n{n_seqs}_stats.npz",
        )
        for L in layers
    }

    missing_layers = [L for L, (nf, sf) in layer_files.items() if not (nf.exists() and sf.exists())]
    if missing_layers:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"  [LLM-Atlas:{model_key}] Extracting layers {missing_layers} on {device} "
            f"for {n_seqs} sequences ({n_sel} tokens/seq = {n_seqs * n_sel:,} tokens)...",
            flush=True,
        )
        _, lm = _load_llm(model_key, device=device)
        d_hidden = int(lm.config.hidden_size)
        raw_buffers = {
            L: np.empty((n_seqs, n_sel, d_hidden), dtype=np.float16) for L in missing_layers
        }

        with torch.inference_mode():
            for start in range(0, n_seqs, batch_size):
                end = min(start + batch_size, n_seqs)
                inp = torch.as_tensor(token_seqs[start:end], dtype=torch.long, device=device)
                out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
                # hidden_states[0] is embeddings; hidden_states[L] is output after block L (1-indexed)
                for L in missing_layers:
                    h_l = out.hidden_states[L][:, skip_prefix:, :]
                    raw_buffers[L][start:end] = h_l.cpu().numpy().astype(np.float16)
                if (start // batch_size) % 25 == 0 or end == n_seqs:
                    print(f"  [LLM-Atlas:{model_key}] Extracted {end}/{n_seqs} sequences", flush=True)

        del lm
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

        # Normalize each newly extracted layer IN-PLACE (1/3 the peak RAM!)
        for L in missing_layers:
            buf = raw_buffers.pop(L)
            arr = buf.astype(np.float32)
            del buf
            mu_pos = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
            arr -= mu_pos[None, :, :]
            mean_sq_norm = float(np.mean(np.sum(arr * arr, axis=-1, dtype=np.float64)))
            global_rms = math.sqrt(mean_sq_norm) / math.sqrt(float(d_hidden))
            arr /= np.float32(global_rms)

            norm_path, stats_path = layer_files[L]
            np.save(norm_path, arr)
            np.savez(
                stats_path,
                mu_pos=mu_pos,
                global_rms=np.float32(global_rms),
                skip_prefix=np.int32(skip_prefix),
            )
            print(
                f"  [LLM-Atlas:{model_key}] Cached Layer {L:2d}: shape={arr.shape}, "
                f"global_rms={global_rms:.4f}",
                flush=True,
            )
            del arr
            gc.collect()
        del raw_buffers
        gc.collect()
    else:
        print(f"  [LLM-Atlas:{model_key}] Loaded cached layers {layers} from {cache_dir}")

    out: Dict[int, Dict[str, Any]] = {}
    for L in layers:
        norm_path, stats_path = layer_files[L]
        stats = np.load(stats_path)
        out[L] = {
            "norm_path": norm_path,
            "mu_pos": stats["mu_pos"],
            "global_rms": float(stats["global_rms"]),
            "skip_prefix": int(stats["skip_prefix"]),
        }
    return out


def _format_token_snippet(tokenizer, token_seqs: np.ndarray, seq_id: int, pos_id: int, window: int = 5) -> str:
    """Format readable context snippet with the target token wrapped in [[...]]."""
    row = token_seqs[seq_id]
    lo = max(0, pos_id - window)
    hi = min(len(row), pos_id + window + 1)
    left = tokenizer.decode(row[lo:pos_id].tolist()).replace("\n", " ")
    mid = tokenizer.decode([int(row[pos_id])]).replace("\n", "\\n")
    right = tokenizer.decode(row[pos_id + 1 : hi].tolist()).replace("\n", " ")
    # Keep ASCII-clean for matplotlib rendering
    snippet = f"...{left[-24:]} [[{mid}]] {right[:24]}..."
    return snippet.encode("ascii", errors="replace").decode("ascii")


def save_llm_block_gallery(
    model_key: str,
    layer: int,
    entry: Dict[str, Any],
    tokenizer,
    token_seqs: np.ndarray,
    tok_seq_ids: np.ndarray,
    tok_pos_ids: np.ndarray,
    out_path: Path,
    causal_note: str = "",
) -> None:
    """Save 3D PCA manifold cloud (left) + 12 ordered token-context snippets (right)."""
    pts = entry["pts_norm"]
    ds_idx = entry["dataset_indices"]
    cls = entry["geometry_class"]

    c = pts - pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    order, coord = _order_points_along_manifold(pts, cls)
    pick_positions = np.linspace(0, len(order) - 1, 12, dtype=int)
    chosen_local = order[pick_positions]

    fig = plt.figure(figsize=(15.0, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.14)

    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    cmap = "hsv" if cls == "Closed Ring (S1)" else "viridis"
    ax3d.scatter(pca[:, 0], pca[:, 1], pca[:, 2], c=coord, cmap=cmap, s=16, alpha=0.65)
    ax3d.scatter(pca[chosen_local, 0], pca[chosen_local, 1], pca[chosen_local, 2], c="black", s=55, depthshade=False)
    ax3d.set_xlabel("PC1", fontsize=8)
    ax3d.set_ylabel("PC2", fontsize=8)
    ax3d.set_zlabel("PC3", fontsize=8)
    ax3d.view_init(elev=35, azim=-55)
    ax3d.set_title(
        f"{model_key.upper()} L{layer} Blk {entry['block_id']} — {cls}\n"
        f"d_ext={entry['d_ext']:.2f} | str={entry['geo_stretch']:.2f} (Z={entry['stretch_z']:.1f})\n"
        f"Br={entry['branch_ratio']:.2f} | H0_Z={entry['h0_z']:.1f} | H1_Z={entry['h1_z']:.1f} | N={entry['n_active']}",
        fontsize=8.8,
    )

    ax_txt = fig.add_subplot(gs[0, 1])
    ax_txt.axis("off")
    lines = []
    for k_i, loc_i in enumerate(chosen_local):
        g_i = int(ds_idx[loc_i])
        snip = _format_token_snippet(tokenizer, token_seqs, int(tok_seq_ids[g_i]), int(tok_pos_ids[g_i]))
        lines.append(f"#{k_i + 1:2d} (t={coord[loc_i]:.2f})  {snip}")

    ax_txt.text(
        0.01,
        0.96,
        "\n".join(lines),
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.6,
        linespacing=1.65,
        transform=ax_txt.transAxes,
    )
    ax_txt.set_title("Ordered Token Contexts Along Discovered Manifold ([[target token]])", fontsize=9.5, loc="left")

    title_extra = f"  |  {causal_note}" if causal_note else ""
    fig.suptitle(
        f"Blind Language Atlas ({model_key.upper()} L{layer}): Block {entry['block_id']} [{cls}]{title_extra}",
        fontsize=11.0,
        y=1.02,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_llm_causal_curve_vs_chord(
    model_key: str,
    layer: int,
    target_layer: int,
    blocks_to_test: List[Dict[str, Any]],
    model_bsf: GrassmannianBSF,
    causal_x_slices: Dict[int, np.ndarray],
    global_rms: float,
    token_seqs: np.ndarray,
    tok_seq_ids: np.ndarray,
    tok_pos_ids: np.ndarray,
    n_samples_per_block: int = 24,
    seed: int = 42,
) -> Dict[int, Dict[str, float]]:
    """Causal Curve-vs-Chord patching for GPT-2 / Pythia (`layer -> target_layer`)."""
    if not blocks_to_test or layer >= target_layer:
        return {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"\n  [Causal:{model_key}] Curve-vs-Chord patching L{layer} -> L{target_layer} "
        f"({len(blocks_to_test)} blocks on {device})...",
        flush=True,
    )
    _, lm = _load_llm(model_key, device=device)
    _, blocks, style = _get_lm_backbone_and_blocks(lm)
    decoder_np = model_bsf.decoder.detach().cpu().numpy()
    rng = np.random.default_rng(seed)

    # Pre-cache clean layer `layer` and `target_layer` hidden states per sequence
    h_cache: Dict[int, torch.Tensor] = {}
    ht_cache: Dict[int, torch.Tensor] = {}

    def _get_clean(seq_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_id not in h_cache:
            inp = torch.as_tensor(token_seqs[seq_id : seq_id + 1], dtype=torch.long, device=device)
            out = lm(input_ids=inp, output_hidden_states=True, use_cache=False)
            h_cache[seq_id] = out.hidden_states[layer].detach()
            ht_cache[seq_id] = out.hidden_states[target_layer].detach()
        return h_cache[seq_id], ht_cache[seq_id]

    def _run_from_layer(h_in: torch.Tensor) -> torch.Tensor:
        if style == "gpt2":
            h = h_in
            for blk in blocks[layer:target_layer]:
                out = blk(h)
                h = out[0] if isinstance(out, tuple) else out
            return h
        # Fallback for NeoX/other architectures using forward hook
        raise NotImplementedError(f"Direct tail execution not implemented for style={style}")

    causal_results: Dict[int, Dict[str, float]] = {}

    for entry in blocks_to_test:
        g = int(entry["block_id"])
        ds_idx = entry["dataset_indices"]
        x_pts = causal_x_slices[g]
        d_g = decoder_np[g]
        u_pts = x_pts @ d_g.T
        centroid = u_pts.mean(axis=0)

        dists = cdist(u_pts, u_pts)
        diam = float(dists.max())
        sample_locals = rng.choice(len(ds_idx), size=min(n_samples_per_block, len(ds_idx)), replace=False)

        curve_shifts, chord_shifts, rand_shifts = [], [], []
        curve_t_cos, chord_t_cos, rand_t_cos = [], [], []

        for loc_i in sample_locals:
            cand_js = np.flatnonzero((dists[loc_i] >= 0.30 * diam) & (dists[loc_i] <= 0.55 * diam))
            if len(cand_js) == 0:
                continue
            loc_j = int(rng.choice(cand_js))

            du_curve = u_pts[loc_j] - u_pts[loc_i]
            step_norm = float(np.linalg.norm(du_curve))
            if step_norm < 1e-6:
                continue

            to_center = centroid - u_pts[loc_i]
            if np.linalg.norm(to_center) < 1e-6:
                continue
            du_chord = to_center / float(np.linalg.norm(to_center)) * step_norm

            dx_curve = (du_curve @ d_g) * global_rms
            dx_chord = (du_chord @ d_g) * global_rms

            rand_v = rng.normal(0.0, 1.0, size=d_g.shape[1]).astype(np.float32)
            rand_v = rand_v - (rand_v @ d_g.T) @ d_g
            rand_v = rand_v / max(float(np.linalg.norm(rand_v)), 1e-8)
            dx_rand = rand_v * float(np.linalg.norm(dx_curve))

            gi, gj = int(ds_idx[loc_i]), int(ds_idx[loc_j])
            seq_i, pos_i = int(tok_seq_ids[gi]), int(tok_pos_ids[gi])
            seq_j, pos_j = int(tok_seq_ids[gj]), int(tok_pos_ids[gj])

            h_i, ht_i = _get_clean(seq_i)
            _, ht_j = _get_clean(seq_j)

            h_batch = h_i.repeat(3, 1, 1).clone()
            h_batch[0, pos_i] += torch.as_tensor(dx_curve, dtype=h_batch.dtype, device=device)
            h_batch[1, pos_i] += torch.as_tensor(dx_chord, dtype=h_batch.dtype, device=device)
            h_batch[2, pos_i] += torch.as_tensor(dx_rand, dtype=h_batch.dtype, device=device)

            ht_batch = _run_from_layer(h_batch)
            base_vec = ht_i[0, pos_i]
            targ_vec = ht_j[0, pos_j]

            for k_idx, (sh_list, cos_list) in enumerate([
                (curve_shifts, curve_t_cos),
                (chord_shifts, chord_t_cos),
                (rand_shifts, rand_t_cos),
            ]):
                steered = ht_batch[k_idx, pos_i]
                sh_list.append(float(torch.linalg.norm(steered - base_vec).item()))
                c_steered = float(torch.nn.functional.cosine_similarity(steered.unsqueeze(0), targ_vec.unsqueeze(0)).item())
                c_base = float(torch.nn.functional.cosine_similarity(base_vec.unsqueeze(0), targ_vec.unsqueeze(0)).item())
                cos_list.append(c_steered - c_base)

        if not curve_shifts:
            continue

        res = {
            "n_trials": int(len(curve_shifts)),
            "curve_shift_l11": round(float(np.mean(curve_shifts)), 3),
            "chord_shift_l11": round(float(np.mean(chord_shifts)), 3),
            "rand_shift_l11": round(float(np.mean(rand_shifts)), 3),
            "curve_to_target_dcos": round(float(np.mean(curve_t_cos)), 4),
            "chord_to_target_dcos": round(float(np.mean(chord_t_cos)), 4),
            "rand_to_target_dcos": round(float(np.mean(rand_t_cos)), 4),
            "curve_over_rand_ratio": round(
                float(np.mean(curve_shifts)) / max(float(np.mean(rand_shifts)), 1e-8), 3
            ),
            "curve_beats_chord_target": bool(np.mean(curve_t_cos) > np.mean(chord_t_cos)),
            "curve_beats_rand_shift": bool(np.mean(curve_shifts) > 1.2 * np.mean(rand_shifts)),
        }
        causal_results[g] = res
        print(
            f"    L{layer} Blk {g:3d} ({entry['geometry_class']:<21}) | "
            f"L{target_layer} shift: {res['curve_over_rand_ratio']:.2f}x rand | "
            f"dCos->target: curve={res['curve_to_target_dcos']:+.4f} vs chord={res['chord_to_target_dcos']:+.4f}",
            flush=True,
        )

    del lm, h_cache, ht_cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    return causal_results


def run_llm_atlas(
    model_key: str = "gpt2",
    text_file: Optional[Path] = None,
    layers: Optional[List[int]] = None,
    n_sequences: int = 1600,
    seq_len: int = 128,
    skip_prefix: int = 8,
    n_groups: int = 256,
    group_size: int = 3,
    l0: int = 6,
    epochs: int = 120,
    run_tag: str = "v2_g256",
    force_rescan: bool = False,
    seed: int = 42,
) -> None:
    """Run the Blind Natural-Language Geometric Atlas on GPT-2 or Pythia-160M."""
    t0 = time.time()
    spec = LLM_SPECS[model_key]
    target_layers = sorted(set(layers)) if layers else list(spec["layers"])

    root = Path(__file__).resolve().parent
    cache_dir = root / "outputs" / "cache"
    outputs_dir = root / "outputs" / f"atlas_{model_key}_{run_tag}"
    gallery_dir = outputs_dir / "galleries"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    json_path = outputs_dir / f"atlas_{model_key}_census.json"

    if text_file is None:
        text_file = cache_dir / "wikitext2_raw.txt"
    if not text_file.exists():
        raise FileNotFoundError(f"Text corpus not found at {text_file}")

    print("\n" + "=" * 78, flush=True)
    print(f"BLIND LANGUAGE GEOMETRIC ATLAS — {model_key.upper()} ({spec['hf_id']})", flush=True)
    print(
        f"Config: corpus={text_file.name} | seqs={n_sequences} x {seq_len} (skip {skip_prefix}) | "
        f"layers={target_layers} | G={n_groups} x {group_size}D | l0={l0}",
        flush=True,
    )
    print("=" * 78, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    token_seqs = build_token_sequences(text_file, tokenizer, n_sequences=n_sequences, seq_len=seq_len, seed=seed)
    n_actual_seqs = len(token_seqs)
    n_sel = seq_len - skip_prefix
    print(f"Prepared {n_actual_seqs} sequences ({n_actual_seqs * n_sel:,} contextual tokens).", flush=True)

    layer_bundles = extract_multilayer_llm(
        model_key=model_key,
        token_seqs=token_seqs,
        cache_dir=cache_dir,
        layers=target_layers,
        skip_prefix=skip_prefix,
        batch_size=16,
    )

    tok_seq_ids = np.repeat(np.arange(n_actual_seqs, dtype=np.int32), n_sel)
    tok_pos_ids = np.tile(np.arange(skip_prefix, seq_len, dtype=np.int32), n_actual_seqs)

    if json_path.exists() and not force_rescan:
        with open(json_path, encoding="utf-8") as f:
            atlas_report = json.load(f)
    else:
        atlas_report = {
            "model_key": model_key,
            "hf_id": spec["hf_id"],
            "modality": "language",
            "dataset": f"{text_file.name} ({n_actual_seqs} seqs x {n_sel} tokens)",
            "bsf_config": {"n_groups": n_groups, "group_size": group_size, "l0": l0, "epochs": epochs},
            "layers": {},
        }

    layer_summaries: Dict[int, Dict[str, Any]] = {
        int(k): v for k, v in atlas_report.get("layers", {}).items()
    }

    for L in target_layers:
        if str(L) in atlas_report["layers"] and not force_rescan:
            print(f"\n  [Resume] Layer {L} already saved — skipping.", flush=True)
            continue

        print("\n" + "-" * 78, flush=True)
        print(f"{model_key.upper()} LAYER {L}: {group_size}D BSF (G={n_groups}) -> BLIND SCAN -> CAUSAL -> GALLERIES", flush=True)
        print("-" * 78, flush=True)

        norm_arr = np.load(layer_bundles[L]["norm_path"])
        flat_acts = norm_arr.reshape(-1, norm_arr.shape[-1])
        del norm_arr

        ckpt_path = cache_dir / f"atlas_llm_bsf_{model_key}_l{L}_n{n_actual_seqs}_g{n_groups}_b{group_size}_k{l0}_ep{epochs}.pt"
        model_bsf, bsf_metrics = train_bsf(
            activations=flat_acts,
            n_groups=n_groups,
            group_size=group_size,
            l0=l0,
            epochs=epochs,
            batch_size=2048,
            lr=3e-3,
            resample_dead=True,
            checkpoint_path=ckpt_path,
            seed=seed + L,
            verbose=True,
        )

        decoder_np = model_bsf.decoder.detach().cpu().numpy()
        omega = compute_subspace_affinity_matrix(decoder_np)
        off_diag = omega[~np.eye(n_groups, dtype=bool)]
        high_overlap_pairs = int(np.sum(off_diag > 0.5) // 2)

        enc = encode_blocks(model_bsf, flat_acts, batch_size=4096, return_u=False)
        scanned = scan_all_blocks(
            z_codes=enc["z"],
            active_mask=enc["active_mask"],
            min_active=200,
            image_ids=tok_seq_ids,
            min_images=30,
            n_fps=200,
            n_null=15,
            seed=seed + L,
            verbose=True,
        )
        del enc
        gc.collect()

        class_counts = {c: 0 for c in CLASS_ORDER}
        for r in scanned:
            class_counts[r["geometry_class"]] = class_counts.get(r["geometry_class"], 0) + 1

        print(
            f"  [Layer {L}] BSF R^2={bsf_metrics['r2']:.4f} | dead={bsf_metrics['dead_blocks']}/{n_groups} | "
            f"max_omega={float(off_diag.max()):.3f} | pairs(omega>0.5)={high_overlap_pairs}",
            flush=True,
        )
        print(f"  [Layer {L}] Periodic Table counts ({len(scanned)} eligible blocks):", flush=True)
        for c in CLASS_ORDER:
            cnt = class_counts[c]
            pct = 100.0 * cnt / max(len(scanned), 1)
            print(f"    - {c:<28}: {cnt:3d} ({pct:5.1f}%)", flush=True)

        causal_candidates = [
            r for r in scanned
            if r["geometry_class"] in ("Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "Branching / Starburst")
        ]
        causal_candidates.sort(key=lambda r: max(r["h1_z"], r["stretch_z"]), reverse=True)
        top_causal_blocks = causal_candidates[:6]

        causal_x_slices = {
            int(r["block_id"]): flat_acts[r["dataset_indices"]].copy()
            for r in top_causal_blocks
        }
        del flat_acts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        causal_res: Dict[int, Dict[str, float]] = {}
        final_layer = max(target_layers)
        if L < final_layer and top_causal_blocks and model_key == "gpt2":
            causal_res = run_llm_causal_curve_vs_chord(
                model_key=model_key,
                layer=L,
                target_layer=final_layer,
                blocks_to_test=top_causal_blocks,
                model_bsf=model_bsf,
                causal_x_slices=causal_x_slices,
                global_rms=layer_bundles[L]["global_rms"],
                token_seqs=token_seqs,
                tok_seq_ids=tok_seq_ids,
                tok_pos_ids=tok_pos_ids,
                n_samples_per_block=24,
                seed=seed + L,
            )

        gallery_files: List[str] = []
        for cls_name in [
            "Closed Ring (S1)",
            "Helix / 3D Curve",
            "Curved Arc",
            "Branching / Starburst",
            "2D Sheet / Disk",
            "Discrete Clusters",
        ]:
            cls_blocks = [r for r in scanned if r["geometry_class"] == cls_name]
            for rank_i, r in enumerate(cls_blocks[:2], start=1):
                g = int(r["block_id"])
                c_note = ""
                if g in causal_res:
                    cr = causal_res[g]
                    c_note = (
                        f"Causal L{final_layer}: {cr['curve_over_rand_ratio']:.2f}x rand, "
                        f"dCos curve={cr['curve_to_target_dcos']:+.3f} vs chord={cr['chord_to_target_dcos']:+.3f}"
                    )
                slug = cls_name.lower().replace(" ", "_").replace("/", "").replace("(", "").replace(")", "")
                g_path = gallery_dir / f"L{L}_{slug}_rank{rank_i}_blk{g}.png"
                save_llm_block_gallery(
                    model_key=model_key,
                    layer=L,
                    entry=r,
                    tokenizer=tokenizer,
                    token_seqs=token_seqs,
                    tok_seq_ids=tok_seq_ids,
                    tok_pos_ids=tok_pos_ids,
                    out_path=g_path,
                    causal_note=c_note,
                )
                gallery_files.append(g_path.name)

        clean_blocks = []
        for r in scanned:
            row = {k: v for k, v in r.items() if k not in ("pts_norm", "kept_idx", "dataset_indices", "all_active_indices")}
            if int(r["block_id"]) in causal_res:
                row["causal_downstream"] = causal_res[int(r["block_id"])]
            clean_blocks.append(row)

        summary = {
            "bsf_metrics": bsf_metrics,
            "n_eligible": len(scanned),
            "max_subspace_affinity": round(float(off_diag.max()), 4),
            "mean_subspace_affinity": round(float(off_diag.mean()), 4),
            "high_overlap_pairs_gt_0.5": high_overlap_pairs,
            "class_counts": class_counts,
            "causal_curve_vs_chord": {str(k): v for k, v in causal_res.items()},
            "galleries_saved": gallery_files,
            "blocks": clean_blocks,
        }
        atlas_report["layers"][str(L)] = summary
        layer_summaries[L] = summary

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(atlas_report, f, indent=2)

        del model_bsf, causal_x_slices
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    chart_path = outputs_dir / f"atlas_{model_key}_depth_table.png"
    plot_depth_periodic_table(model_key, n_actual_seqs, n_groups, layer_summaries, chart_path)

    print("\n" + "=" * 78, flush=True)
    print(f"BLIND {model_key.upper()} LANGUAGE ATLAS COMPLETE in {time.time() - t0:.1f}s!", flush=True)
    print(f"Saved census JSON : {json_path}", flush=True)
    print(f"Saved depth chart : {chart_path}", flush=True)
    print(f"Saved galleries   : {gallery_dir}", flush=True)
    print("=" * 78, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Blind Natural-Language Geometric Atlas (GPT-2 / Pythia).")
    parser.add_argument("--model", choices=sorted(LLM_SPECS.keys()), default="gpt2")
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--n-sequences", type=int, default=1600)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--n-groups", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--l0", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--tag", type=str, default="v2_g256")
    parser.add_argument("--force-rescan", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_llm_atlas(
        model_key=args.model,
        text_file=args.text_file,
        layers=args.layers,
        n_sequences=args.n_sequences,
        seq_len=args.seq_len,
        n_groups=args.n_groups,
        group_size=args.group_size,
        l0=args.l0,
        epochs=args.epochs,
        run_tag=args.tag,
        force_rescan=args.force_rescan,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
