"""Phase 1B Step 1: Synthetic vision stimulus generator (1,000 RGB images, 224x224).

Each image contains a colored sinusoidal grating masked by one of four discrete
shapes on a neutral dark-gray background, varying 4 independent factors:

    1. Orientation theta in [0, pi)        (S^1 periodic cosine grating)
    2. Hue         phi   in [0, 2*pi)      (S^1 constant-S/V HSV tint)
    3. Frequency   f     in [4, 18]        (1D bounded interval, cycles/image)
    4. Shape       c     in {triangle, square, 5-point star, cross}

Small random translation jitter (+/- 14 px) and random grating phase prevent
fixed-pixel shortcuts. A per-patch foreground mask (16x16 = 256 patches, >= 40%
foreground overlap) aligned to DINOv2's patch_size=14 grid is returned alongside
the images and ground-truth labels.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw


SHAPE_NAMES = ["triangle", "square", "star5", "cross"]


def _stratified_uniform(
    low: float,
    high: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n stratified-random samples covering [low, high) evenly, then shuffle."""
    edges = np.linspace(low, high, n + 1, dtype=np.float64)
    vals = edges[:-1] + rng.uniform(0.0, 1.0, size=n) * (edges[1:] - edges[:-1])
    rng.shuffle(vals)
    return vals.astype(np.float32)


def _hsv_to_rgb_array(h: float, s: float, v: np.ndarray) -> np.ndarray:
    """Convert scalar hue h in [0, 1), scalar sat s, and 2D value array v to RGB."""
    h6 = (h * 6.0) % 6.0
    sector = int(math.floor(h6))
    frac = h6 - sector

    p = v * (1.0 - s)
    q = v * (1.0 - s * frac)
    t = v * (1.0 - s * (1.0 - frac))

    if sector == 0:
        r, g, b = v, t, p
    elif sector == 1:
        r, g, b = q, v, p
    elif sector == 2:
        r, g, b = p, v, t
    elif sector == 3:
        r, g, b = p, q, v
    elif sector == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q

    return np.stack([r, g, b], axis=-1)


def _render_shape_mask(
    shape_id: int,
    cx: float,
    cy: float,
    img_size: int = 224,
) -> np.ndarray:
    """Rasterize one of the 4 discrete shapes as a (224, 224) boolean mask."""
    canvas = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(canvas)

    if shape_id == 0:
        # Equilateral triangle pointing upward (radius 80 px)
        r = 80.0
        angles = [math.radians(-90 + 120 * k) for k in range(3)]
        pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]
        draw.polygon(pts, fill=255)

    elif shape_id == 1:
        # Axis-aligned square (half-side 62 px)
        h = 62.0
        draw.rectangle([cx - h, cy - h, cx + h, cy + h], fill=255)

    elif shape_id == 2:
        # 5-point star (outer radius 82 px, inner radius 38 px)
        r_out, r_in = 82.0, 38.0
        pts = []
        for k in range(10):
            angle = math.radians(-90 + 36 * k)
            rad = r_out if k % 2 == 0 else r_in
            pts.append((cx + rad * math.cos(angle), cy + rad * math.sin(angle)))
        draw.polygon(pts, fill=255)

    elif shape_id == 3:
        # Symmetric cross / plus sign (arm half-length 76 px, half-width 26 px)
        arm, w = 76.0, 26.0
        draw.rectangle([cx - w, cy - arm, cx + w, cy + arm], fill=255)
        draw.rectangle([cx - arm, cy - w, cx + arm, cy + w], fill=255)

    else:
        raise ValueError(f"Unknown shape_id: {shape_id}")

    return np.asarray(canvas, dtype=np.uint8) > 127


def _compute_patch_fg_mask(
    pixel_mask: np.ndarray,
    patch_size: int = 14,
    min_overlap: float = 0.40,
) -> np.ndarray:
    """Compute DINOv2 16x16 patch foreground mask (flattened length 256)."""
    grid = pixel_mask.shape[0] // patch_size  # 224 // 14 = 16
    blocks = pixel_mask.reshape(grid, patch_size, grid, patch_size)
    overlap = blocks.mean(axis=(1, 3))
    return (overlap >= min_overlap).reshape(grid * grid)


def generate_synthetic_vision_dataset(
    n_images: int = 1000,
    img_size: int = 224,
    patch_size: int = 14,
    min_fg_overlap: float = 0.40,
    jitter_px: int = 14,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate 1,000 synthetic RGB stimuli, labels, and aligned patch masks.

    Returns a dictionary containing:
        - "images": list of PIL.Image (RGB, 224x224)
        - "fg_masks": (n_images, 256) bool foreground patch mask
        - "orientation": (n_images,) float32 theta in [0, pi)
        - "hue": (n_images,) float32 phi in [0, 2*pi)
        - "frequency": (n_images,) float32 cycles/image in [4, 18]
        - "shape": (n_images,) int64 in {0, 1, 2, 3}
        - "phase": (n_images,) float32 random grating phase
        - "jitter_xy": (n_images, 2) int32 pixel shifts in [-14, 14]
    """
    rng = np.random.default_rng(seed)

    # Independent stratified-random draws for each factor
    orientations = _stratified_uniform(0.0, math.pi, n_images, rng)
    hues = _stratified_uniform(0.0, 2.0 * math.pi, n_images, rng)
    frequencies = _stratified_uniform(4.0, 18.0, n_images, rng)

    shapes = np.tile(np.arange(len(SHAPE_NAMES), dtype=np.int64), n_images // len(SHAPE_NAMES) + 1)[:n_images]
    rng.shuffle(shapes)

    phases = rng.uniform(0.0, 2.0 * math.pi, size=n_images).astype(np.float32)
    jitter_xy = rng.integers(-jitter_px, jitter_px + 1, size=(n_images, 2), dtype=np.int32)

    # Normalized image coordinates in [-0.5, 0.5] for cosine grating
    coords = (np.arange(img_size, dtype=np.float32) - (img_size - 1) / 2.0) / float(img_size)
    xx, yy = np.meshgrid(coords, coords)

    n_patches = (img_size // patch_size) ** 2
    fg_masks = np.zeros((n_images, n_patches), dtype=bool)
    images: List[Image.Image] = []

    bg_gray = 0.16  # Neutral dark-gray background so silhouette & hue both pop
    center = img_size / 2.0

    for i in range(n_images):
        theta = float(orientations[i])
        phi = float(hues[i])
        freq = float(frequencies[i])
        shape_id = int(shapes[i])
        phase = float(phases[i])
        dx, dy = int(jitter_xy[i, 0]), int(jitter_xy[i, 1])

        # Periodic cosine grating rotated by theta
        proj = xx * math.cos(theta) + yy * math.sin(theta)
        grating = np.cos(2.0 * math.pi * freq * proj + phase)

        # Constant hue & saturation (0.85), grating modulates brightness V in [0.22, 0.96]
        val = 0.59 + 0.37 * grating
        fg_rgb = _hsv_to_rgb_array(h=phi / (2.0 * math.pi), s=0.85, v=val)

        # Binary shape silhouette shifted by random translation jitter
        pixel_mask = _render_shape_mask(
            shape_id=shape_id, cx=center + dx, cy=center + dy, img_size=img_size
        )
        fg_masks[i] = _compute_patch_fg_mask(
            pixel_mask, patch_size=patch_size, min_overlap=min_fg_overlap
        )

        # Composite foreground grating over neutral background
        img_arr = np.full((img_size, img_size, 3), bg_gray, dtype=np.float32)
        img_arr[pixel_mask] = fg_rgb[pixel_mask]
        img_uint8 = np.clip(img_arr * 255.0, 0, 255).astype(np.uint8)
        images.append(Image.fromarray(img_uint8, mode="RGB"))

    return {
        "images": images,
        "fg_masks": fg_masks,
        "orientation": orientations,
        "hue": hues,
        "frequency": frequencies,
        "shape": shapes,
        "phase": phases,
        "jitter_xy": jitter_xy,
    }
