"""Blind Natural-Image Geometric Atlas for Vision Transformers (DINOv2, CLIP, SigLIP).

Modular, swap-ready infrastructure with:
    - Model-agnostic multi-layer extraction (`--model dinov2|clip|siglip`,
      arbitrary `--layers 1 2 ... 11`, optional `--all-patches`)
    - Swap-ready dataset adapter (`--dataset imagenette` or `--dataset folder:<path>`
      for instant ImageNet-1k, COCO, Places365, or custom folder swaps)
    - Matched-capacity 3D GrassmannianBSF (`n_groups=256, group_size=3, l0=6`)
      with per-layer resumable JSON checkpointing
    - 9-family calibrated geometric taxonomy (`src/geom_scanner.py`), separating
      nonlinear manifolds, `Packed Linear (LRH)`, and `Unstructured / Null-Matched`
    - Causal "Curve vs. Chord" patching BEFORE visual interpretation
    - Upgraded visual galleries: true 3x4 2D (PC1 x PC2) patch grids for 2D sheets
      and geodesic filmstrips for curved arcs, rings, helices, and starbursts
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
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist
from sklearn.neighbors import kneighbors_graph
from transformers import AutoImageProcessor, AutoModel

from src.bsf_train import GrassmannianBSF, encode_blocks, train_bsf
from src.geom_scanner import CLASS_COLORS, CLASS_ORDER, compute_subspace_affinity_matrix, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_image_dataset


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "dinov2": {
        "hf_id": "facebook/dinov2-base",
        "patch_size": 14,   # 224 / 14 = 16x16 = 256 patches
        "grid_size": 16,
        "layers": [3, 7, 11],
    },
    "clip": {
        "hf_id": "openai/clip-vit-base-patch16",
        "patch_size": 16,   # 224 / 16 = 14x14 = 196 patches
        "grid_size": 14,
        "layers": [3, 7, 11],
    },
    "vit_sup": {
        "hf_id": "google/vit-base-patch16-224",
        "patch_size": 16,   # 224 / 16 = 14x14 = 196 patches (supervised ImageNet-1k)
        "grid_size": 14,
        "layers": [3, 7, 11],
    },
    "siglip": {
        "hf_id": "google/siglip-base-patch16-224",
        "patch_size": 16,   # 224 / 16 = 14x14 = 196 patches (no CLS prefix token)
        "grid_size": 14,
        "layers": [3, 7, 11],
        "has_cls_token": False,
    },
}


def _select_patch_indices(grid_size: int, all_patches: bool = False) -> np.ndarray:
    """Return spatial patch indices: dense full grid or deterministic stride-2 grid."""
    if all_patches:
        return np.arange(grid_size * grid_size, dtype=np.int32)
    return np.array(
        [r * grid_size + c for r in range(0, grid_size, 2) for c in range(0, grid_size, 2)],
        dtype=np.int32,
    )


def _stride2_patch_indices(grid_size: int) -> np.ndarray:
    """Backward-compatible wrapper returning the stride-2 spatial patch grid."""
    return _select_patch_indices(grid_size, all_patches=False)


def _load_vision_model(model_key: str, device: str):
    """Load frozen Hugging Face vision encoder (`dinov2` or `clip`) on `device`."""
    hf_id = MODEL_SPECS[model_key]["hf_id"]
    try:
        processor = AutoImageProcessor.from_pretrained(hf_id, local_files_only=True)
        full_model = AutoModel.from_pretrained(hf_id, local_files_only=True)
    except OSError:
        processor = AutoImageProcessor.from_pretrained(hf_id)
        full_model = AutoModel.from_pretrained(hf_id)

    # For CLIP, extract just the vision_model tower (saves RAM and matches ViT interface)
    vision_model = full_model.vision_model if hasattr(full_model, "vision_model") else full_model
    vision_model = vision_model.to(device).eval()
    return processor, vision_model


def _get_encoder_layers(vision_model) -> List[Any]:
    """Return list of transformer encoder blocks across DINOv2, CLIP, ViT, and SigLIP."""
    if hasattr(vision_model, "layers"):
        return list(vision_model.layers)
    if hasattr(vision_model, "encoder") and hasattr(vision_model.encoder, "layer"):
        return list(vision_model.encoder.layer)
    if hasattr(vision_model, "encoder") and hasattr(vision_model.encoder, "layers"):
        return list(vision_model.encoder.layers)
    raise AttributeError("Unsupported vision encoder structure")


def _embed_pixels(vision_model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Run patch embeddings + pre-layernorm (if present, as in CLIP)."""
    h = vision_model.embeddings(pixel_values)
    if hasattr(vision_model, "pre_layrnorm"):
        h = vision_model.pre_layrnorm(h)
    return h


def _run_block(block, h: torch.Tensor) -> torch.Tensor:
    """Run one ViT block across both DINOv2 and CLIP call signatures."""
    try:
        out = block(h)
    except TypeError:
        out = block(h, attention_mask=None, causal_attention_mask=None)
    return out[0] if isinstance(out, tuple) else out


def _num_prefix_tokens(model_key: str, vision_model) -> int:
    """Number of leading non-spatial tokens (CLS + register tokens; 0 for SigLIP)."""
    has_cls = bool(MODEL_SPECS[model_key].get("has_cls_token", True))
    n_registers = int(getattr(vision_model.config, "num_register_tokens", 0) or 0)
    return (1 if has_cls else 0) + n_registers


def _cache_prefix(model_key: str, dataset_tag: str, all_patches: bool) -> str:
    """Preserve exact backward-compatible cache filenames for default Imagenette stride-2."""
    parts = [model_key]
    if dataset_tag != "imagenette":
        parts.append(dataset_tag)
    if all_patches:
        parts.append("allp")
    return "_".join(parts)


def extract_multilayer_vision(
    model_key: str,
    image_paths: List[Path],
    cache_dir: Path,
    layers: List[int],
    dataset_tag: str = "imagenette",
    all_patches: bool = False,
    batch_size: int = 32,
    device: str | None = None,
) -> Dict[int, Dict[str, Any]]:
    """Extract and cache normalized patch activations for all `layers` in one GPU pass."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    spec = MODEL_SPECS[model_key]
    grid_size = int(spec["grid_size"])
    sel_indices = _select_patch_indices(grid_size, all_patches=all_patches)
    n_imgs = len(image_paths)
    n_sel = len(sel_indices)
    prefix = _cache_prefix(model_key, dataset_tag, all_patches)

    layer_files = {
        L: (
            cache_dir / f"atlas_{prefix}_l{L}_n{n_imgs}_norm.npy",
            cache_dir / f"atlas_{prefix}_l{L}_n{n_imgs}_stats.npz",
        )
        for L in layers
    }

    missing_layers = [L for L, (nf, sf) in layer_files.items() if not (nf.exists() and sf.exists())]
    if missing_layers:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"  [Atlas:{model_key}] Extracting layers {missing_layers} on {device} "
            f"for {n_imgs} photos ({n_sel} patches/img, dataset={dataset_tag})...",
            flush=True,
        )

        processor, vit = _load_vision_model(model_key, device=device)
        enc_layers = _get_encoder_layers(vit)
        n_prefix = _num_prefix_tokens(model_key, vit)
        d_hidden = int(vit.config.hidden_size)
        max_layer = max(missing_layers)

        raw_buffers = {
            L: np.empty((n_imgs, n_sel, d_hidden), dtype=np.float16) for L in missing_layers
        }

        with torch.inference_mode():
            for start in range(0, n_imgs, batch_size):
                end = min(start + batch_size, n_imgs)
                batch_imgs = [load_center_cropped_224(p) for p in image_paths[start:end]]
                inputs = processor(
                    images=batch_imgs,
                    do_resize=False,
                    do_center_crop=False,
                    return_tensors="pt",
                )
                h = _embed_pixels(vit, inputs["pixel_values"].to(device))
                for idx_blk, block in enumerate(enc_layers[:max_layer], start=1):
                    h = _run_block(block, h)
                    if idx_blk in raw_buffers:
                        spatial = h[:, n_prefix:, :][:, sel_indices, :]
                        raw_buffers[idx_blk][start:end] = spatial.cpu().numpy().astype(np.float16)

                if (start // batch_size) % 20 == 0 or end == n_imgs:
                    print(f"  [Atlas:{model_key}] Extracted {end}/{n_imgs} images", flush=True)

        del vit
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
                patch_indices=sel_indices,
            )
            print(
                f"  [Atlas:{model_key}] Cached Layer {L:2d}: shape={arr.shape}, "
                f"global_rms={global_rms:.4f}",
                flush=True,
            )
            del arr
            gc.collect()
        del raw_buffers
        gc.collect()
    else:
        print(f"  [Atlas:{model_key}] Loaded cached layers {layers} from {cache_dir}")

    out: Dict[int, Dict[str, Any]] = {}
    for L in layers:
        norm_path, stats_path = layer_files[L]
        stats = np.load(stats_path)
        out[L] = {
            "norm_path": norm_path,
            "mu_pos": stats["mu_pos"],
            "global_rms": float(stats["global_rms"]),
            "patch_indices": stats["patch_indices"],
        }
    return out


def crop_patch_with_context(
    img_path: Path,
    patch_idx: int,
    grid_size: int,
    patch_size: int,
    context_px: int = 44,
) -> np.ndarray:
    """Crop a 44x44 RGB context window centered on spatial patch `patch_idx`."""
    im = load_center_cropped_224(img_path, size=224)
    row = int(patch_idx // grid_size)
    col = int(patch_idx % grid_size)
    cx = col * patch_size + patch_size // 2
    cy = row * patch_size + patch_size // 2
    half = context_px // 2
    x0 = max(0, min(224 - context_px, cx - half))
    y0 = max(0, min(224 - context_px, cy - half))
    return np.asarray(im.crop((x0, y0, x0 + context_px, y0 + context_px)))


def _order_points_along_manifold(pts: np.ndarray, geom_class: str) -> Tuple[np.ndarray, np.ndarray]:
    """Order points smoothly along a ring (angle) or open curve (geodesic path)."""
    c = pts - pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    if geom_class == "Closed Ring (S1)":
        angles = np.arctan2(pca[:, 1], pca[:, 0]) % (2.0 * np.pi)
        return np.argsort(angles), angles / (2.0 * np.pi)

    if geom_class in ("Curved Arc", "Helix / 3D Curve", "Branching / Starburst"):
        c_euc = cdist(pts, pts)
        knn = kneighbors_graph(pts, n_neighbors=min(8, len(pts) - 1), mode="distance", include_self=False)
        graph = knn.maximum(knn.T)
        n_comp, _ = connected_components(graph, directed=False)
        if n_comp > 1:
            mst = minimum_spanning_tree(c_euc)
            graph = graph.maximum(mst.maximum(mst.T))
        geo = shortest_path(graph, directed=False)
        end_a = int(np.unravel_index(np.argmax(geo), geo.shape)[0])
        coord = geo[end_a] / max(float(geo[end_a].max()), 1e-12)
        return np.argsort(coord), coord

    coord = pca[:, 0]
    coord = (coord - coord.min()) / max(float(coord.max() - coord.min()), 1e-12)
    return np.argsort(coord), coord


def save_block_patch_gallery(
    model_key: str,
    layer: int,
    entry: Dict[str, Any],
    image_paths: List[Path],
    patch_img_ids: np.ndarray,
    patch_pos_grid: np.ndarray,
    out_path: Path,
    causal_note: str = "",
) -> None:
    """Save a crisp visual gallery: 3D PCA cloud on left + real cropped patches on right.

    - For `2D Sheet / Disk`: renders a TRUE 3x4 2D grid tiled across (PC1, PC2)
      so you can read both independent axes directly!
    - For curves, rings, helices, starbursts, clusters: renders a 12-patch
      geodesic filmstrip ordered smoothly along the discovered manifold.
    """
    spec = MODEL_SPECS[model_key]
    grid_size, patch_size = int(spec["grid_size"]), int(spec["patch_size"])
    pts = entry["pts_norm"]
    ds_idx = entry["dataset_indices"]
    cls = entry["geometry_class"]

    c = pts - pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(c, full_matrices=False)
    pca = c @ vh.T

    if cls == "2D Sheet / Disk":
        # Pick 12 points closest to a 3 (PC2) x 4 (PC1) grid across the 2D sheet!
        pc1, pc2 = pca[:, 0], pca[:, 1]
        xs = np.linspace(np.percentile(pc1, 8), np.percentile(pc1, 92), 4)
        ys = np.linspace(np.percentile(pc2, 92), np.percentile(pc2, 8), 3)  # top->bottom
        used = set()
        chosen_local = []
        tile_labels = []
        for r_i, y_t in enumerate(ys):
            for c_i, x_t in enumerate(xs):
                d2 = (pc1 - x_t) ** 2 + (pc2 - y_t) ** 2
                for cand in np.argsort(d2):
                    if int(cand) not in used:
                        used.add(int(cand))
                        chosen_local.append(int(cand))
                        tile_labels.append(f"({c_i + 1},{r_i + 1})")
                        break
        chosen_local = np.array(chosen_local, dtype=int)

        fig = plt.figure(figsize=(14, 6.5))
        gs = fig.add_gridspec(3, 5, width_ratios=[2.4, 1, 1, 1, 1], wspace=0.16, hspace=0.25)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax3d.scatter(pc1, pc2, pca[:, 2], c=pc1, cmap="viridis", s=16, alpha=0.6)
        ax3d.scatter(pc1[chosen_local], pc2[chosen_local], pca[chosen_local, 2], c="black", s=50, depthshade=False)
        ax3d.set_xlabel("PC1 (cols ->)", fontsize=8)
        ax3d.set_ylabel("PC2 (rows ^)", fontsize=8)
        ax3d.set_zlabel("PC3", fontsize=8)
        ax3d.view_init(elev=55, azim=-70)
        ax3d.set_title(
            f"{model_key.upper()} L{layer} Blk {entry['block_id']} — {cls}\n"
            f"d_ext={entry['d_ext']:.2f} | str={entry['geo_stretch']:.2f} (Z={entry['stretch_z']:.1f})\n"
            f"kurtZ={entry['kurtosis_z']:.1f} | H1_Z={entry['h1_z']:.1f} | N={entry['n_active']}",
            fontsize=9,
        )

        for k_tile, loc_i in enumerate(chosen_local):
            ax = fig.add_subplot(gs[k_tile // 4, 1 + (k_tile % 4)])
            g_i = int(ds_idx[loc_i])
            crop = crop_patch_with_context(
                image_paths[int(patch_img_ids[g_i])], int(patch_pos_grid[g_i]), grid_size, patch_size
            )
            ax.imshow(crop)
            ax.set_title(f"PC1,2={tile_labels[k_tile]}", fontsize=7.5)
            ax.axis("off")
    else:
        order, coord = _order_points_along_manifold(pts, cls)
        pick_positions = np.linspace(0, len(order) - 1, 12, dtype=int)
        chosen_local = order[pick_positions]

        fig = plt.figure(figsize=(15, 5.5))
        gs = fig.add_gridspec(2, 7, width_ratios=[2.3, 1, 1, 1, 1, 1, 1], wspace=0.18, hspace=0.28)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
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
            fontsize=8.5,
        )

        for idx_tile, loc_i in enumerate(chosen_local):
            ax = fig.add_subplot(gs[idx_tile // 6, 1 + (idx_tile % 6)])
            g_i = int(ds_idx[loc_i])
            crop = crop_patch_with_context(
                image_paths[int(patch_img_ids[g_i])], int(patch_pos_grid[g_i]), grid_size, patch_size
            )
            ax.imshow(crop)
            ax.set_title(f"#{idx_tile + 1} (t={coord[loc_i]:.2f})", fontsize=8)
            ax.axis("off")

    title_extra = f"  |  {causal_note}" if causal_note else ""
    fig.suptitle(
        f"Blind Atlas ({model_key.upper()} L{layer}): Block {entry['block_id']} [{cls}]{title_extra}",
        fontsize=11.5,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_causal_curve_vs_chord_check(
    model_key: str,
    layer: int,
    target_layer: int,
    blocks_to_test: List[Dict[str, Any]],
    model_bsf: GrassmannianBSF,
    causal_x_slices: Dict[int, np.ndarray],
    global_rms: float,
    image_paths: List[Path],
    patch_img_ids: np.ndarray,
    patch_pos_grid: np.ndarray,
    n_samples_per_block: int = 24,
    seed: int = 42,
) -> Dict[int, Dict[str, float]]:
    """Causal Curve-vs-Chord test: intervene at `layer`, measure at `target_layer`."""
    if not blocks_to_test or layer >= target_layer:
        return {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"\n  [Causal:{model_key}] Curve-vs-Chord patching L{layer} -> L{target_layer} "
        f"({len(blocks_to_test)} blocks on {device})...",
        flush=True,
    )

    processor, vit = _load_vision_model(model_key, device=device)
    enc_layers = _get_encoder_layers(vit)
    n_prefix = _num_prefix_tokens(model_key, vit)
    decoder_np = model_bsf.decoder.detach().cpu().numpy()
    rng = np.random.default_rng(seed)

    def _run_from_layer(h_in: torch.Tensor) -> torch.Tensor:
        h = h_in
        for blk in enc_layers[layer:target_layer]:
            h = _run_block(blk, h)
        return h

    def _get_layer_h(img_id: int) -> torch.Tensor:
        im = load_center_cropped_224(image_paths[img_id])
        pv = processor(images=im, do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
        h = _embed_pixels(vit, pv)
        for blk in enc_layers[:layer]:
            h = _run_block(blk, h)
        return h

    h_cache: Dict[int, torch.Tensor] = {}
    ht_cache: Dict[int, torch.Tensor] = {}

    def _get_clean(img_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if img_id not in h_cache:
            hl = _get_layer_h(img_id)
            ht = _run_from_layer(hl)
            h_cache[img_id] = hl
            ht_cache[img_id] = ht
        return h_cache[img_id], ht_cache[img_id]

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
            img_i, pos_i = int(patch_img_ids[gi]), int(patch_pos_grid[gi])
            img_j, pos_j = int(patch_img_ids[gj]), int(patch_pos_grid[gj])

            h_i, ht_i = _get_clean(img_i)
            _, ht_j = _get_clean(img_j)
            tok_i, tok_j = n_prefix + pos_i, n_prefix + pos_j

            h_batch = h_i.repeat(3, 1, 1).clone()
            h_batch[0, tok_i] += torch.as_tensor(dx_curve, dtype=h_batch.dtype, device=device)
            h_batch[1, tok_i] += torch.as_tensor(dx_chord, dtype=h_batch.dtype, device=device)
            h_batch[2, tok_i] += torch.as_tensor(dx_rand, dtype=h_batch.dtype, device=device)

            ht_batch = _run_from_layer(h_batch)
            base_vec = ht_i[0, tok_i]
            targ_vec = ht_j[0, tok_j]

            for k_idx, (sh_list, cos_list) in enumerate([
                (curve_shifts, curve_t_cos),
                (chord_shifts, chord_t_cos),
                (rand_shifts, rand_t_cos),
            ]):
                steered = ht_batch[k_idx, tok_i]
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
            f"L11 shift: {res['curve_over_rand_ratio']:.2f}x rand | "
            f"dCos->target: curve={res['curve_to_target_dcos']:+.4f} vs chord={res['chord_to_target_dcos']:+.4f}",
            flush=True,
        )

    del vit, h_cache, ht_cache
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    return causal_results


def plot_depth_periodic_table(
    model_key: str,
    n_images: int,
    n_groups: int,
    layer_summaries: Dict[int, Dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot stacked bar chart + phase transition curves across transformer depth."""
    layers = sorted(layer_summaries.keys())
    colors = CLASS_COLORS

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    x = np.arange(len(layers))
    bottom = np.zeros(len(layers))

    for cls in CLASS_ORDER:
        pcts = [
            100.0 * layer_summaries[L]["class_counts"].get(cls, 0) / max(layer_summaries[L]["n_eligible"], 1)
            for L in layers
        ]
        axes[0].bar(x, pcts, bottom=bottom, label=cls, color=colors[cls], width=0.55)
        bottom += np.array(pcts)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"Layer {L}\n(R2={layer_summaries[L]['bsf_metrics']['r2']:.2f})" for L in layers],
        fontsize=9.5,
    )
    axes[0].set_ylabel("% of Active BSF Blocks")
    axes[0].set_title(f"Blind Periodic Table — {model_key.upper()} (G={n_groups}, N={n_images})")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    grouped = {
        "Smooth Curved (Arcs + Rings + Helices)": ["Curved Arc", "Closed Ring (S1)", "Helix / 3D Curve"],
        "Branching / Starburst (Y-Shapes)": ["Branching / Starburst"],
        "2D Sheets / Disks": ["2D Sheet / Disk"],
        "Discrete Clusters": ["Discrete Clusters"],
        "Linear (Sliders + Packed LRH)": ["Linear Slider", "Packed Linear (LRH)"],
        "Unstructured / Null-Matched": ["Unstructured / Null-Matched"],
    }
    line_cols = ["#dd6b20", "#d69e2e", "#3182ce", "#38a169", "#805ad5", "#718096"]
    for (label, clist), col in zip(grouped.items(), line_cols):
        vals = [
            100.0 * sum(layer_summaries[L]["class_counts"].get(c, 0) for c in clist)
            / max(layer_summaries[L]["n_eligible"], 1)
            for L in layers
        ]
        axes[1].plot(layers, vals, marker="o", linewidth=2.2, label=label, color=col)

    axes[1].set_xticks(layers)
    axes[1].set_xlabel(f"{model_key.upper()} Transformer Layer")
    axes[1].set_ylabel("% of Active BSF Blocks")
    axes[1].set_title(f"Geometric Phase Transition Across Depth ({model_key.upper()})")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_atlas(
    model_key: str = "dinov2",
    dataset: str = "imagenette",
    layers: Optional[List[int]] = None,
    all_patches: bool = False,
    n_images: int = 3000,
    n_groups: int = 256,
    group_size: int = 3,
    l0: int = 6,
    epochs: int = 120,
    run_tag: str = "v2_g256",
    force_rescan: bool = False,
    seed: int = 42,
) -> None:
    """Run the modular Blind Natural-Image Geometric Atlas for any supported ViT."""
    t0 = time.time()
    spec = MODEL_SPECS[model_key]
    target_layers = sorted(set(layers)) if layers else list(spec["layers"])

    root = Path(__file__).resolve().parent
    outputs_dir = root / "outputs" / f"atlas_{model_key}_{run_tag}"
    cache_dir = root / "outputs" / "cache"
    gallery_dir = outputs_dir / "galleries"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    json_path = outputs_dir / f"atlas_{model_key}_census.json"

    print("\n" + "=" * 78)
    print(f"BLIND NATURAL-IMAGE GEOMETRIC ATLAS — {model_key.upper()} ({spec['hf_id']})")
    print(
        f"Config: dataset={dataset} | N={n_images} | layers={target_layers} | "
        f"G={n_groups} x {group_size}D | l0={l0} | epochs={epochs} | all_patches={all_patches}"
    )
    print("=" * 78)

    data_info = load_image_dataset(dataset, cache_dir=cache_dir, n_images=n_images, seed=seed)
    image_paths = data_info["image_paths"]
    dataset_tag = data_info["dataset_tag"]
    n_actual = len(image_paths)
    print(f"Loaded {n_actual} natural photos from '{dataset}' ({len(set(data_info['class_names']))} groups).")

    layer_bundles = extract_multilayer_vision(
        model_key=model_key,
        image_paths=image_paths,
        cache_dir=cache_dir,
        layers=target_layers,
        dataset_tag=dataset_tag,
        all_patches=all_patches,
        batch_size=32,
    )

    sel_indices = layer_bundles[target_layers[0]]["patch_indices"]
    n_sel = len(sel_indices)
    patch_img_ids = np.repeat(np.arange(n_actual, dtype=np.int32), n_sel)
    patch_pos_grid = np.tile(sel_indices, n_actual)
    prefix = _cache_prefix(model_key, dataset_tag, all_patches)

    # Load existing per-layer census JSON if resuming an interrupted multi-layer sweep
    if json_path.exists() and not force_rescan:
        with open(json_path, encoding="utf-8") as f:
            atlas_report = json.load(f)
        print(f"Resuming existing census ({len(atlas_report.get('layers', {}))} layers already saved): {json_path}")
    else:
        atlas_report = {
            "model_key": model_key,
            "hf_id": spec["hf_id"],
            "dataset": f"{dataset} (n={n_actual}, {n_sel} patches/img)",
            "bsf_config": {"n_groups": n_groups, "group_size": group_size, "l0": l0, "epochs": epochs},
            "layers": {},
        }

    layer_summaries: Dict[int, Dict[str, Any]] = {
        int(k): v for k, v in atlas_report.get("layers", {}).items()
    }

    for L in target_layers:
        if str(L) in atlas_report["layers"] and not force_rescan:
            print(f"\n  [Resume] Layer {L} already complete in {json_path.name} — skipping (pass --force-rescan to redo).")
            continue

        print("\n" + "-" * 78)
        print(f"{model_key.upper()} LAYER {L}: {group_size}D BSF (G={n_groups}) -> BLIND SCAN -> CAUSAL -> GALLERIES")
        print("-" * 78)

        norm_arr = np.load(layer_bundles[L]["norm_path"])
        flat_acts = norm_arr.reshape(-1, norm_arr.shape[-1])
        del norm_arr

        ckpt_path = cache_dir / f"atlas_bsf_{prefix}_l{L}_n{n_actual}_g{n_groups}_b{group_size}_k{l0}_ep{epochs}.pt"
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
            image_ids=patch_img_ids,
            min_images=40,
            n_fps=200,
            n_null=15,
            seed=seed + L,
            verbose=True,
        )
        # Free the large (N_patches, G, b) encoded arrays immediately before causal patching
        del enc
        gc.collect()

        class_counts = {c: 0 for c in CLASS_ORDER}
        for r in scanned:
            class_counts[r["geometry_class"]] = class_counts.get(r["geometry_class"], 0) + 1

        print(
            f"  [Layer {L}] BSF R^2={bsf_metrics['r2']:.4f} | dead={bsf_metrics['dead_blocks']}/{n_groups} | "
            f"max_omega={float(off_diag.max()):.3f} | pairs(omega>0.5)={high_overlap_pairs}"
        )
        print(f"  [Layer {L}] Periodic Table counts ({len(scanned)} eligible blocks):")
        for c in CLASS_ORDER:
            cnt = class_counts[c]
            pct = 100.0 * cnt / max(len(scanned), 1)
            print(f"    - {c:<28}: {cnt:3d} ({pct:5.1f}%)")

        # Causal Curve-vs-Chord check on top curved/branching/cyclic blocks BEFORE galleries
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
        if L < final_layer and top_causal_blocks:
            causal_res = run_causal_curve_vs_chord_check(
                model_key=model_key,
                layer=L,
                target_layer=final_layer,
                blocks_to_test=top_causal_blocks,
                model_bsf=model_bsf,
                causal_x_slices=causal_x_slices,
                global_rms=layer_bundles[L]["global_rms"],
                image_paths=image_paths,
                patch_img_ids=patch_img_ids,
                patch_pos_grid=patch_pos_grid,
                n_samples_per_block=24,
                seed=seed + L,
            )

        # Save top 2 galleries for each nontrivial geometric class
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
                save_block_patch_gallery(
                    model_key=model_key,
                    layer=L,
                    entry=r,
                    image_paths=image_paths,
                    patch_img_ids=patch_img_ids,
                    patch_pos_grid=patch_pos_grid,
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

        # Save incremental progress after EVERY layer (crash/interrupt safe!)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(atlas_report, f, indent=2)

        del model_bsf, causal_x_slices
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    chart_path = outputs_dir / f"atlas_{model_key}_depth_table.png"
    plot_depth_periodic_table(model_key, n_actual, n_groups, layer_summaries, chart_path)

    print("\n" + "=" * 78)
    print(f"BLIND {model_key.upper()} ATLAS COMPLETE in {time.time() - t0:.1f}s!")
    print(f"Saved census JSON : {json_path}")
    print(f"Saved depth chart : {chart_path}")
    print(f"Saved galleries   : {gallery_dir}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Blind Natural-Image Geometric Atlas (DINOv2, CLIP, or SigLIP)."
    )
    parser.add_argument("--model", choices=sorted(MODEL_SPECS.keys()), default="dinov2")
    parser.add_argument(
        "--dataset",
        type=str,
        default="imagenette",
        help="Image source: 'imagenette' (default) or 'folder:<path>' (ImageNet/COCO/custom).",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Transformer layers to scan (default: 3 7 11; e.g. --layers 1 2 3 4 5 6 7 8 9 10 11).",
    )
    parser.add_argument(
        "--all-patches",
        action="store_true",
        help="Extract all spatial patches instead of stride-2 grid (4x more patches for scaled GPU runs).",
    )
    parser.add_argument("--n-images", type=int, default=3000)
    parser.add_argument("--n-groups", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--l0", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--tag", type=str, default="v2_g256")
    parser.add_argument("--force-rescan", action="store_true", help="Re-run layers even if already saved in census JSON.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_atlas(
        model_key=args.model,
        dataset=args.dataset,
        layers=args.layers,
        all_patches=args.all_patches,
        n_images=args.n_images,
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
