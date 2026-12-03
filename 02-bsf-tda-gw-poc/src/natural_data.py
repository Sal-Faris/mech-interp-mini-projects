"""Natural image loader for the Blind Geometric Atlas (Imagenette-320).

Downloads fastai's public `imagenette2-320.tgz` (~325 MB, 10 diverse ImageNet
categories: tench, English springer, cassette player, chainsaw, church,
French horn, garbage truck, gas pump, golf ball, parachute) once into
`outputs/cache/imagenette2-320/`, then returns a deterministic, class-balanced
subset of `n_images = 1500` center-cropped 224x224 RGB images.

Notice: class labels are ONLY used to draw a balanced diverse sample of 1,500
photos — they are NEVER passed to the BSF or geometric scanner!
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image


IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"

WNID_TO_NAME = {
    "n01440764": "tench",
    "n02102040": "english_springer",
    "n02979186": "cassette_player",
    "n03000684": "chainsaw",
    "n03028079": "church",
    "n03394916": "french_horn",
    "n03417042": "garbage_truck",
    "n03425413": "gas_pump",
    "n03445777": "golf_ball",
    "n03888257": "parachute",
}


def ensure_imagenette_downloaded(cache_dir: Path) -> Path:
    """Download and extract `imagenette2-320.tgz` into `cache_dir` if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = cache_dir / "imagenette2-320"
    if (extract_dir / "val").exists() and (extract_dir / "train").exists():
        return extract_dir

    tgz_path = cache_dir / "imagenette2-320.tgz"
    if not tgz_path.exists():
        print(f"  [Data] Downloading Imagenette-320 (~325 MB) from {IMAGENETTE_URL}...", flush=True)
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz_path)
        print(f"  [Data] Download complete: {tgz_path}", flush=True)

    print(f"  [Data] Extracting {tgz_path}...", flush=True)
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=cache_dir)
    print(f"  [Data] Extracted to {extract_dir}", flush=True)
    return extract_dir


def load_center_cropped_224(img_path: Path, size: int = 224) -> Image.Image:
    """Resize shortest side to `size` and center-crop to exact (size x size) RGB."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = size / float(min(w, h))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        return im.crop((left, top, left + size, top + size))


def load_imagenette_subset(
    cache_dir: Path,
    n_images: int = 1500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Return a deterministic balanced list of `n_images` natural photo paths.

    Stores file paths (rather than keeping 1,500 decoded RGB images in RAM) so
    both activation extraction and patch-thumbnail galleries stay low-memory.
    """
    extract_dir = ensure_imagenette_downloaded(cache_dir)
    rng = np.random.default_rng(seed)

    val_root = extract_dir / "val"
    class_dirs = sorted([d for d in val_root.iterdir() if d.is_dir()])
    per_class = n_images // len(class_dirs)

    selected_paths: List[Path] = []
    selected_classes: List[str] = []

    for c_dir in class_dirs:
        imgs = sorted(c_dir.glob("*.JPEG"))
        if len(imgs) < per_class:
            # Top up from train split if needed
            train_dir = extract_dir / "train" / c_dir.name
            imgs = imgs + sorted(train_dir.glob("*.JPEG"))
        chosen_idx = rng.choice(len(imgs), size=per_class, replace=False)
        cname = WNID_TO_NAME.get(c_dir.name, c_dir.name)
        for idx in chosen_idx:
            selected_paths.append(imgs[int(idx)])
            selected_classes.append(cname)

    # Shuffle order deterministically across classes
    perm = rng.permutation(len(selected_paths))
    selected_paths = [selected_paths[int(i)] for i in perm]
    selected_classes = [selected_classes[int(i)] for i in perm]

    return {
        "image_paths": selected_paths,
        "class_names": selected_classes,
        "n_images": len(selected_paths),
        "dataset_tag": "imagenette",
    }


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_folder_dataset(
    folder_path: Path,
    n_images: int = 3000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load a deterministic sample of images from ANY local folder (ImageNet, COCO, custom).

    Beginner's Guide:
        - If `folder_path` contains class subdirectories (e.g. `imagenet/val/n01440764/...`),
          we sample equally across subdirectories so every category is represented.
        - Otherwise (flat folder of images like COCO `val2017/`), we sample uniformly
          across all discovered images.
        - Labels are NEVER passed to BSF or the geometric scanner — only used for
          balanced sampling and optional post-hoc inspection.
    """
    folder_path = Path(folder_path).expanduser().resolve()
    if not folder_path.exists():
        raise FileNotFoundError(f"Image folder not found: {folder_path}")

    rng = np.random.default_rng(seed)
    subdirs = sorted([d for d in folder_path.iterdir() if d.is_dir()])

    # Check if subdirectories hold images (ImageFolder layout like ImageNet / Places365)
    class_to_imgs: Dict[str, List[Path]] = {}
    for d in subdirs:
        imgs = sorted([p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
        if imgs:
            class_to_imgs[d.name] = imgs

    selected_paths: List[Path] = []
    selected_classes: List[str] = []

    if len(class_to_imgs) >= 2:
        # Balanced sampling across class directories
        class_names = sorted(class_to_imgs.keys())
        per_class = max(1, n_images // len(class_names))
        leftovers: List[tuple[Path, str]] = []
        for cname in class_names:
            imgs = class_to_imgs[cname]
            perm_c = rng.permutation(len(imgs))
            take = min(per_class, len(imgs))
            for idx in perm_c[:take]:
                selected_paths.append(imgs[int(idx)])
                selected_classes.append(cname)
            for idx in perm_c[take:]:
                leftovers.append((imgs[int(idx)], cname))
        # Top up to exact n_images if rounding or small classes left a shortfall
        if len(selected_paths) < n_images and leftovers:
            need = min(n_images - len(selected_paths), len(leftovers))
            pick = rng.choice(len(leftovers), size=need, replace=False)
            for idx in pick:
                p, c = leftovers[int(idx)]
                selected_paths.append(p)
                selected_classes.append(c)
    else:
        all_imgs = sorted(
            [p for p in folder_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not all_imgs:
            raise ValueError(f"No images ({IMAGE_EXTENSIONS}) found inside {folder_path}")
        take = min(n_images, len(all_imgs))
        chosen = rng.choice(len(all_imgs), size=take, replace=False)
        for idx in chosen:
            selected_paths.append(all_imgs[int(idx)])
            selected_classes.append(folder_path.name)

    perm = rng.permutation(len(selected_paths))
    selected_paths = [selected_paths[int(i)] for i in perm[:n_images]]
    selected_classes = [selected_classes[int(i)] for i in perm[:n_images]]

    safe_tag = "".join(ch if ch.isalnum() else "_" for ch in folder_path.name.lower()).strip("_") or "folder"
    return {
        "image_paths": selected_paths,
        "class_names": selected_classes,
        "n_images": len(selected_paths),
        "dataset_tag": safe_tag,
    }


def load_image_dataset(
    dataset: str,
    cache_dir: Path,
    n_images: int = 3000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unified swap-ready dataset entry point: `'imagenette'` or `'folder:<path>'`."""
    if dataset.lower() == "imagenette":
        return load_imagenette_subset(cache_dir=cache_dir, n_images=n_images, seed=seed)
    if dataset.lower().startswith("folder:"):
        return load_folder_dataset(Path(dataset[len("folder:"):]), n_images=n_images, seed=seed)
    raise ValueError(f"Unsupported --dataset '{dataset}'. Use 'imagenette' or 'folder:<path>'.")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    info = load_image_dataset("imagenette", root / "outputs" / "cache", n_images=1500, seed=42)
    print(f"Ready: {info['n_images']} natural images across {len(set(info['class_names']))} classes.")
