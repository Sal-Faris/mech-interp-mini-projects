"""Phase 1B Step 2: Frozen DINOv2-base activation extraction, caching, and normalization.

Extracts spatial patch activations from transformer layer 8 of `facebook/dinov2-base`
(stripping the CLS token and any register tokens) in small 100-image `float16`
shards (`outputs/cache/shards/`), then computes dataset normalization in two
low-memory streaming passes:

    1. Subtract the dataset's own per-position mean mu_pos (shape: [256, 768]),
       computed across ALL 1,000 images (never hardcoded ImageNet means).
    2. Divide by a single global RMS scalar so RMS(||x_tilde||_2) = sqrt(768).
    3. Save mu_pos and global_rms to `norm_stats.npz` for future causal patching.

Why 100-image shards?
    - Each shard is only ~39 MB instead of holding a 786 MB array alongside the
      340 MB DINOv2 model in RAM.
    - Resuming after any pause is trivial: any existing shard file is skipped.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


MODEL_NAME = "facebook/dinov2-base"


def _forward_to_layer(
    model: AutoModel,
    pixel_values: torch.Tensor,
    layer_idx: int,
) -> torch.Tensor:
    """Run DINOv2 only up to `layer_idx` (bit-for-bit identical to hidden_states[layer_idx]).

    Skipping layers 9..12 avoids wasted compute and memory when we only inspect
    middle-to-late layer 8. Falls back to `output_hidden_states=True` for models
    with a different encoder attribute structure.
    """
    if hasattr(model, "embeddings") and hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        h = model.embeddings(pixel_values)
        for block in model.encoder.layer[:layer_idx]:
            out = block(h)
            h = out[0] if isinstance(out, tuple) else out
        return h

    outputs = model(pixel_values=pixel_values, output_hidden_states=True)
    return outputs.hidden_states[layer_idx]


def extract_or_load_dinov2_activations(
    images: List[Image.Image],
    fg_masks: np.ndarray,
    cache_dir: Path,
    model_name: str = MODEL_NAME,
    layer_idx: int = 8,
    batch_size: int = 8,
    shard_size: int = 100,
    return_all_patches: bool = False,
    device: str | None = None,
) -> Dict[str, Any]:
    """Extract (or load cached) DINOv2 layer activations and apply dataset normalization.

    Args:
        images: List of 1,000 RGB PIL images (224x224).
        fg_masks: (N_images, 256) boolean foreground patch mask.
        cache_dir: Directory where raw shards and normalization stats are cached.
        model_name: Hugging Face model ID (default: `facebook/dinov2-base`).
        layer_idx: 1-indexed transformer block output (default: 8).
        batch_size: Images per forward pass (8 keeps peak CPU RAM low).
        shard_size: Number of images saved per raw shard file (default: 100).
        return_all_patches: If True, also return full (N, 256, 768) normalized array.

    Returns a dictionary containing:
        - "fg_norm_acts": (N_fg, 768) float32 normalized foreground patch activations
        - "all_norm_acts": optional (N_images, 256, 768) float32 array if requested
        - "mu_pos": (256, 768) float32 per-position mean across all images
        - "global_rms": float scalar such that RMS(||x_tilde||_2) == sqrt(768)
        - "cache_dir": Path to shard cache directory
        - "stats_path": Path to saved normalization statistics (.npz)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace("/", "__")
    n_total = len(images)

    shard_dir = cache_dir / f"{safe_name}_layer{layer_idx}_n{n_total}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    stats_path = cache_dir / f"{safe_name}_layer{layer_idx}_n{n_total}_norm_stats.npz"
    fg_cache_path = cache_dir / f"{safe_name}_layer{layer_idx}_n{n_total}_fg_norm.npy"

    # Build list of (shard_idx, start_img, end_img, shard_path)
    shard_specs = []
    for s_idx, start in enumerate(range(0, n_total, shard_size)):
        end = min(start + shard_size, n_total)
        shard_specs.append((s_idx, start, end, shard_dir / f"shard_{s_idx:03d}.npy"))

    # Fast path: if all shards + normalized foreground cache exist, load immediately
    all_shards_exist = all(p.exists() for _, _, _, p in shard_specs)
    if all_shards_exist and stats_path.exists() and fg_cache_path.exists() and not return_all_patches:
        print(f"  [DINOv2] Loading cached normalized foreground activations from {fg_cache_path}")
        stats = np.load(stats_path)
        fg_norm_acts = np.load(fg_cache_path)
        return {
            "fg_norm_acts": fg_norm_acts,
            "all_norm_acts": None,
            "mu_pos": stats["mu_pos"],
            "global_rms": float(stats["global_rms"]),
            "cache_dir": shard_dir,
            "stats_path": stats_path,
        }

    # --- Pass 1: Extract any missing raw activation shards ---
    missing_shards = [spec for spec in shard_specs if not spec[3].exists()]
    if missing_shards:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print(
            f"  [DINOv2] Loading {model_name} on {device} (layer {layer_idx}, "
            f"{len(shard_specs) - len(missing_shards)}/{len(shard_specs)} shards cached)...",
            flush=True,
        )

        # Try local Hugging Face cache first so offline runs work without network calls
        try:
            processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=True)
            model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device)
        except OSError:
            processor = AutoImageProcessor.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()

        # Strip CLS token plus any register tokens (DINOv2-base has 0, DINOv3 has 4)
        n_registers = int(getattr(model.config, "num_register_tokens", 0) or 0)
        n_prefix = 1 + n_registers

        with torch.inference_mode():
            for s_idx, s_start, s_end, s_path in missing_shards:
                shard_chunks: List[np.ndarray] = []
                for b_start in range(s_start, s_end, batch_size):
                    b_end = min(b_start + batch_size, s_end)
                    # Images are already 224x224 aligned to fg_mask; do not crop/resize
                    inputs = processor(
                        images=images[b_start:b_end],
                        do_resize=False,
                        do_center_crop=False,
                        return_tensors="pt",
                    )
                    pixel_values = inputs["pixel_values"].to(device)
                    hs = _forward_to_layer(model, pixel_values, layer_idx=layer_idx)
                    spatial = hs[:, n_prefix:, :].cpu().numpy().astype(np.float16)
                    shard_chunks.append(spatial)

                shard_arr = np.concatenate(shard_chunks, axis=0)  # (<=100, 256, 768) float16
                np.save(s_path, shard_arr)
                del shard_chunks, shard_arr
                gc.collect()
                print(
                    f"  [DINOv2] Saved shard {s_idx + 1}/{len(shard_specs)} "
                    f"({s_end}/{n_total} images)",
                    flush=True,
                )

        # Free DINOv2 model memory completely before normalization
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()
    else:
        print(f"  [DINOv2] All {len(shard_specs)} raw shards already cached in {shard_dir}")

    # --- Pass 2: Streaming per-position mean mu_pos across ALL 1,000 images ---
    first_shard = np.load(shard_specs[0][3])
    n_patches, d_model = first_shard.shape[1], first_shard.shape[2]
    del first_shard

    pos_sum = np.zeros((n_patches, d_model), dtype=np.float64)
    total_imgs = 0
    for _, _, _, s_path in shard_specs:
        arr = np.load(s_path).astype(np.float64)
        pos_sum += arr.sum(axis=0)
        total_imgs += arr.shape[0]
        del arr
    mu_pos = (pos_sum / float(total_imgs)).astype(np.float32)  # (256, 768)

    # --- Pass 3: Streaming global RMS norm after subtracting mu_pos ---
    sq_norm_sum = 0.0
    total_patches = 0
    for _, _, _, s_path in shard_specs:
        centered = np.load(s_path).astype(np.float64) - mu_pos[None, :, :]
        sq_norm_sum += float(np.sum(centered ** 2))
        total_patches += centered.shape[0] * centered.shape[1]
        del centered

    mean_sq_norm = sq_norm_sum / float(total_patches)
    rms_norm = math.sqrt(mean_sq_norm)
    global_rms = rms_norm / math.sqrt(float(d_model))

    # --- Pass 4: Build normalized foreground patch matrix (and optional full array) ---
    fg_chunks: List[np.ndarray] = []
    all_chunks: List[np.ndarray] = []
    sq_check = 0.0
    for _, s_start, s_end, s_path in shard_specs:
        norm_shard = ((np.load(s_path).astype(np.float32) - mu_pos[None, :, :]) / global_rms).astype(np.float32)
        sq_check += float(np.sum(norm_shard.astype(np.float64) ** 2))

        mask_shard = fg_masks[s_start:s_end]  # (B, 256)
        fg_chunks.append(norm_shard[mask_shard])
        if return_all_patches:
            all_chunks.append(norm_shard)
        del norm_shard

    fg_norm_acts = np.concatenate(fg_chunks, axis=0)  # (N_fg, 768) float32
    all_norm_acts = np.concatenate(all_chunks, axis=0) if return_all_patches else None

    actual_rms_norm = math.sqrt(sq_check / float(total_patches))
    print(
        f"  [DINOv2] Normalized activations: fg_shape={fg_norm_acts.shape}, "
        f"global RMS norm={actual_rms_norm:.3f} (target sqrt({d_model})={math.sqrt(d_model):.3f})",
        flush=True,
    )

    np.save(fg_cache_path, fg_norm_acts)
    np.savez(
        stats_path,
        mu_pos=mu_pos,
        global_rms=np.float32(global_rms),
        layer_idx=np.int32(layer_idx),
    )

    return {
        "fg_norm_acts": fg_norm_acts,
        "all_norm_acts": all_norm_acts,
        "mu_pos": mu_pos,
        "global_rms": float(global_rms),
        "cache_dir": shard_dir,
        "stats_path": stats_path,
    }
