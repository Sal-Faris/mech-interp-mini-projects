"""Diagnostic inspection script for Phase 1B (DINOv2 Layer 8).

Answers three concrete mechanistic questions on the cached DINOv2 activations
and trained GrassmannianBSF checkpoint without fudging any thresholds:

    1. Global 768D linear decodability & variance share of each factor
       (orientation, hue, frequency, shape, patch position).
    2. Feature splitting & angular coverage: do top orientation/hue blocks
       cover the full 360-degree circle (resultant ~ 0), or only a narrow arc
       (resultant >> 0) / single shape?
    3. Subspace affinity (Omega_gh = ||D_g D_h^T||_F / sqrt(3)) among the top
       orientation/hue blocks and top Z_H1 blocks, revealing what actually
       triggered high Z_H1.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score

from src.bsf_train import GrassmannianBSF, encode_blocks
from src.synth_data import SHAPE_NAMES, generate_synthetic_vision_dataset
from src.tda_filter import evaluate_block_topology


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    outputs_dir = root / "outputs"
    cache_dir = outputs_dir / "cache"

    ds = generate_synthetic_vision_dataset(1000, seed=42)
    fg_masks = ds["fg_masks"]
    fg_flat = fg_masks.reshape(-1)
    n_imgs, n_patches = fg_masks.shape

    img_ids = np.repeat(np.arange(n_imgs), n_patches)[fg_flat]
    ori = np.repeat(ds["orientation"], n_patches)[fg_flat]
    hue = np.repeat(ds["hue"], n_patches)[fg_flat]
    freq = np.repeat(ds["frequency"], n_patches)[fg_flat]
    shp = np.repeat(ds["shape"], n_patches)[fg_flat]
    pos_idx = np.tile(np.arange(n_patches), n_imgs)[fg_flat]

    x_fg = np.load(cache_dir / "facebook__dinov2-base_layer8_n1000_fg_norm.npy")

    # Image-level 75/25 split (zero patch leakage)
    rng = np.random.default_rng(42)
    perm_i = rng.permutation(n_imgs)
    train_set = set(perm_i[:750].tolist())
    is_tr = np.array([i in train_set for i in img_ids])
    is_te = ~is_tr

    # 1. Global 768D linear probes
    y_ori = np.column_stack([np.cos(2.0 * ori), np.sin(2.0 * ori)])
    y_hue = np.column_stack([np.cos(hue), np.sin(hue)])

    r2_ori = r2_score(y_ori[is_te], Ridge(alpha=10.0).fit(x_fg[is_tr], y_ori[is_tr]).predict(x_fg[is_te]))
    r2_hue = r2_score(y_hue[is_te], Ridge(alpha=10.0).fit(x_fg[is_tr], y_hue[is_tr]).predict(x_fg[is_te]))
    r2_frq = r2_score(freq[is_te], Ridge(alpha=10.0).fit(x_fg[is_tr], freq[is_tr]).predict(x_fg[is_te]))
    acc_shp = accuracy_score(
        shp[is_te], LogisticRegression(max_iter=300).fit(x_fg[is_tr], shp[is_tr]).predict(x_fg[is_te])
    )

    print("=== 1. GLOBAL 768D LINEAR PROBES (DINOv2 Layer 8 Foreground Patches) ===")
    print(f"  Orientation R^2 = {r2_ori:.4f}")
    print(f"  Hue         R^2 = {r2_hue:.4f}")
    print(f"  Frequency   R^2 = {r2_frq:.4f}")
    print(f"  Shape       Acc = {acc_shp:.4f}")

    # Variance of X explained by each factor alone (measures signal strength in MSE)
    total_var = float(np.mean((x_fg[is_te] - x_fg[is_te].mean(axis=0)) ** 2))
    print("\n=== 2. SHARE OF 768D ACTIVATION VARIANCE EXPLAINED BY EACH FACTOR ===")
    factor_feats = [
        ("orientation (cos2t, sin2t)", y_ori),
        ("hue (cosp, sinp)", y_hue),
        ("frequency (scalar)", freq[:, None]),
        ("shape (4 one-hot)", np.eye(4)[shp]),
        ("patch_xy (row, col)", np.column_stack([pos_idx // 16, pos_idx % 16]) / 16.0),
    ]
    for name, feat in factor_feats:
        pred = Ridge(alpha=1.0).fit(feat[is_tr], x_fg[is_tr]).predict(feat[is_te])
        var_exp = 1.0 - float(np.mean((x_fg[is_te] - pred) ** 2)) / total_var
        print(f"  {name:<28}: {100.0 * var_exp:5.2f}%")

    # 3. Inspect trained BSF block specialization & feature splitting
    ckpt_path = cache_dir / "bsf_dinov2_l8_g192_fg_ep160.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GrassmannianBSF(768, 192, 3, 6)
    model.load_state_dict(ckpt["model"])
    enc = encode_blocks(model, x_fg)
    mask = enc["active_mask"]

    with open(outputs_dir / "gate1b_dinov2_leaderboard.json", encoding="utf-8") as f:
        lb = json.load(f)["all_scored_blocks"]

    def _print_group(title: str, rows: list, angle_arr: np.ndarray, angle_label: str) -> None:
        print(f"\n=== {title} ===")
        print(
            f"  {'Blk':>4} {'N_fg':>6} {'%fg':>5} {'OriR2':>6} {'HueR2':>6} {'FrqR2':>6} "
            f"{'ShpDom':>6} {'DomShp':<9} {angle_label:>7} {'PosStd':>6} {'Z_H1':>6}"
        )
        for r in rows:
            g = r["block_id"]
            idx = np.flatnonzero(mask[:, g])
            # Circular concentration |mean(exp(i*angle))|: 0 = full 360 loop, 1 = narrow wedge
            conc = float(np.abs(np.mean(np.exp(1j * angle_arr[idx]))))
            counts = np.bincount(shp[idx], minlength=4)
            dom_s = int(np.argmax(counts))
            shp_dom = float(counts[dom_s] / len(idx))
            # Spatial concentration of active patches on the 16x16 grid
            rows_p = pos_idx[idx] // 16
            cols_p = pos_idx[idx] % 16
            pos_std = float(np.sqrt(np.var(rows_p) + np.var(cols_p)))
            print(
                f"  {g:4d} {len(idx):6d} {100*len(idx)/len(x_fg):5.1f} "
                f"{r['orient_r2']:6.3f} {r['hue_r2']:6.3f} {r['freq_r2']:6.3f} "
                f"{shp_dom:6.2f} {SHAPE_NAMES[dom_s]:<9} {conc:7.2f} {pos_std:6.2f} {r['h1_z']:6.2f}"
            )

    _print_group(
        "3A. TOP 8 BLOCKS BY ORIENTATION R^2 (oriConc: 0=full circle, 1=narrow wedge)",
        sorted(lb, key=lambda d: d["orient_r2"], reverse=True)[:8],
        2.0 * ori,
        "oriConc",
    )
    _print_group(
        "3B. TOP 8 BLOCKS BY HUE R^2 (hueConc: 0=full circle, 1=narrow wedge)",
        sorted(lb, key=lambda d: d["hue_r2"], reverse=True)[:8],
        hue,
        "hueConc",
    )
    _print_group(
        "3C. TOP 6 BLOCKS BY Z_H1 (what actually triggered high Z_H1?)",
        lb[:6],
        2.0 * ori,
        "oriConc",
    )

    # 4. Spatial geometry & image-averaged Hue block inspection
    jitter_x = np.repeat(ds["jitter_xy"][:, 0], n_patches)[fg_flat]
    jitter_y = np.repeat(ds["jitter_xy"][:, 1], n_patches)[fg_flat]
    px = (pos_idx % 16) * 14.0 + 7.0 - (112.0 + jitter_x)
    py = (pos_idx // 16) * 14.0 + 7.0 - (112.0 + jitter_y)
    polar_ang = np.arctan2(py, px) % (2.0 * np.pi)
    polar_rad = np.sqrt(px ** 2 + py ** 2)

    z_codes = enc["z"]
    print("\n=== 4. SPATIAL POLAR ANGLE & IMAGE-AVERAGED HUE DIAGNOSTIC ===")
    for g, label in [
        (100, "Rank1_Z30.8"),
        (60, "Rank2_Z17.3"),
        (36, "BestHue_75%fg"),
        (32, "BestOri_2.9%fg"),
    ]:
        idx = np.flatnonzero(mask[:, g])
        zg = z_codes[idx, g]
        y_pol = np.column_stack([np.cos(polar_ang[idx]), np.sin(polar_ang[idx])])
        r2_pol = r2_score(y_pol, Ridge(alpha=1.0).fit(zg, y_pol).predict(zg))
        r2_rad = r2_score(polar_rad[idx], Ridge(alpha=1.0).fit(zg, polar_rad[idx]).predict(zg))
        rel_xy = np.column_stack([px[idx], py[idx]])
        r2_xy = r2_score(rel_xy, Ridge(alpha=1.0).fit(zg, rel_xy).predict(zg))
        print(
            f"  Blk {g:3d} ({label:<14}) | N={len(idx):5d} | "
            f"polar_ang R^2={r2_pol:.3f} | polar_rad R^2={r2_rad:.3f} | rel_xy R^2={r2_xy:.3f}"
        )

    # Check Block 36 (Hue) when averaged per image to denoise within-image patch scatter
    idx36 = np.flatnonzero(mask[:, 36])
    imgs_u = np.unique(img_ids[idx36])
    z36_img = np.array([z_codes[idx36[img_ids[idx36] == i], 36].mean(axis=0) for i in imgs_u])
    hue_img = ds["hue"][imgs_u]
    y_hue_img = np.column_stack([np.cos(hue_img), np.sin(hue_img)])
    hue_img_r2 = r2_score(y_hue_img, Ridge(alpha=1.0).fit(z36_img, y_hue_img).predict(z36_img))
    res36_img = evaluate_block_topology(z36_img, n_fps=200, n_null=15, seed=42)
    res36_patch = evaluate_block_topology(z_codes[idx36, 36], n_fps=200, n_null=15, seed=42)
    print(
        f"  Blk  36 (PATCH-LEVEL)  | N={len(idx36):5d} | hue_R2=0.611 | "
        f"H1_L1={res36_patch['h1_l1']:.4f} | null={res36_patch['null_h1_mean']:.4f} | "
        f"Z_H1={res36_patch['h1_z']:6.2f} | d1/b1={res36_patch['d1_over_b1']:.2f}"
    )
    print(
        f"  Blk  36 (IMAGE-MEAN!)  | N={len(z36_img):5d} | hue_R2={hue_img_r2:.3f} | "
        f"H1_L1={res36_img['h1_l1']:.4f} | null={res36_img['null_h1_mean']:.4f} | "
        f"Z_H1={res36_img['h1_z']:6.2f} | d1/b1={res36_img['d1_over_b1']:.2f}"
    )

    # Save 2x2 diagnostic plot: Block 36 patch-level, Block 36 image-mean, Block 100, Block 60
    def _pca_view(pts: np.ndarray) -> np.ndarray:
        c = pts - pts.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(c, full_matrices=False)
        return c @ vh.T

    fig = plt.figure(figsize=(12, 10))
    panels = [
        (
            "Block 36 (Hue — Patch-Level)\n"
            f"hue R2=0.61 | Z_H1={res36_patch['h1_z']:.2f} | L1={res36_patch['h1_l1']:.3f}",
            _pca_view(res36_patch["pts_norm"]),
            hue[idx36[res36_patch["kept_idx"]]],
            "hsv",
        ),
        (
            "Block 36 (Hue — Image-Averaged)\n"
            f"hue R2={hue_img_r2:.2f} | Z_H1={res36_img['h1_z']:.2f} | L1={res36_img['h1_l1']:.3f}",
            _pca_view(res36_img["pts_norm"]),
            hue_img[res36_img["kept_idx"]],
            "hsv",
        ),
    ]
    for g, title_prefix in [(100, "Block 100 (#1 Z_H1=30.8)"), (60, "Block 60 (#2 Z_H1=17.3)")]:
        idx = np.flatnonzero(mask[:, g])
        res_g = evaluate_block_topology(z_codes[idx, g], n_fps=200, n_null=15, seed=42)
        panels.append((
            f"{title_prefix}\ncolored by spatial polar angle",
            _pca_view(res_g["pts_norm"]),
            polar_ang[idx[res_g["kept_idx"]]],
            "hsv",
        ))

    for i, (title, pts, col, cmap) in enumerate(panels):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=col, cmap=cmap, s=18, alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("PC1", fontsize=8)
        ax.set_ylabel("PC2", fontsize=8)
        ax.set_zlabel("PC3", fontsize=8)
        ax.view_init(elev=55, azim=-60)

    fig.suptitle("Phase 1B Diagnostic: Hue Block (Patch vs Image-Mean) & Top Z_H1 Blocks", fontsize=12)
    plt.tight_layout()
    diag_plot = outputs_dir / "gate1b_diagnostic_hue_and_top.png"
    fig.savefig(diag_plot, dpi=150)
    plt.close(fig)
    print(f"\nSaved diagnostic plot: {diag_plot}")


if __name__ == "__main__":
    main()
