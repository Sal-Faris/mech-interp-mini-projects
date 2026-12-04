"""Iterative Residual Peeling with Mandatory Guardrails (Roadmap Section 4).

Tests whether subtler, causally active manifolds hide inside the "variance shadow"
of Pass-1 BSF reconstructions (`r^(1) = x - x_hat_1`), while strictly enforcing
the 3 mandatory scientific guardrails against subtraction artifacts ("ghosts"):

    1. **Pass 1 -> Residual `r^(1)`:** Load cached Pass-1 BSF (`G=256 x 3D, k=6`) on
       `DINOv2 L7` and `GPT-2 L7`, compute exact reconstruction `x_hat_1` and
       residual `r^(1) = x - x_hat_1`.
    2. **Pass 2 Peeling BSF (`G_peel = 64 x 3D, k = 3`):** Train a 64-block BSF
       directly on `r^(1)` to surface subtler structures hidden in the shadow.
    3. **Guardrail #1 (Joint Refinement on RAW `x` — Kills Ghost Manifolds!):**
       Never trust Pass-2 blocks discovered on `r^(1)` in isolation! Merge Pass 1
       + Pass 2 into a unified `G = 320 x 3D (k = 8)` GrassmannianBSF and jointly
       refine for 35 epochs on RAW UNPEELED activations `x`. Track which Pass-2
       blocks survive (subspace overlap >= 0.65 & active) vs. dissolve as ghosts,
       and re-scan the surviving Pass-2 blocks directly on raw `x`!
    4. **Guardrail #2 & #3 (Unpeeled Causal Verification + Causal Stopping Floor):**
       - Run exact **Post-Step Iso-Norm On-Manifold vs. Off-Manifold Causal
         Patching** (`L7 -> L11`) directly inside the **unpeeled** frozen
         Transformer on the newly discovered, jointly-refined Pass-2 manifolds!
       - Measure the **Causal Stopping Rule**: downstream L11 shift caused by
         replacing `r^(1)` vs. `r^(2)` with norm-matched random noise!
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
import torch.nn.functional as F

from run_atlas import (
    _embed_pixels,
    _get_encoder_layers,
    _load_vision_model,
    _num_prefix_tokens,
    _run_block,
)
from run_llm_atlas import _get_lm_backbone_and_blocks, _load_llm, build_token_sequences
from src.bsf_train import GrassmannianBSF, encode_blocks, train_bsf
from src.geom_scanner import CLASS_ORDER, scan_all_blocks
from src.natural_data import load_center_cropped_224, load_imagenette_subset


NONLINEAR_CLASSES = {"Closed Ring (S1)", "Helix / 3D Curve", "Curved Arc", "2D Sheet / Disk"}


def _iso_norm_off_manifold_step(u_i: np.ndarray, u_j: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact post-step norm-matched & step-size-matched off-manifold step inside the 3D block.

    Returns u_off such that ||u_off - u_i|| == ||u_j - u_i|| AND ||u_off|| == ||u_j||,
    rotated maximally away from u_j around axis u_i!
    """
    ni = float(np.linalg.norm(u_i))
    if ni < 1e-6:
        v = rng.normal(0, 1, size=u_j.shape).astype(np.float32)
        return v * (float(np.linalg.norm(u_j)) / (float(np.linalg.norm(v)) + 1e-8))
    e1 = u_i / ni
    proj_par = float(np.dot(u_j, e1))
    perp = u_j - proj_par * e1
    n_perp = float(np.linalg.norm(perp))
    if n_perp < 1e-6:
        return u_j.copy()
    # Flip perpendicular component 180 deg around u_i -> exact same ||u_off|| and ||u_off - u_i||!
    return (proj_par * e1 - perp).astype(np.float32)


def _joint_refine_merged_bsf(
    flat_acts: np.ndarray,
    d_pass1: np.ndarray,
    d_pass2: np.ndarray,
    l0_joint: int = 8,
    epochs: int = 35,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Tuple[GrassmannianBSF, Dict[str, Any]]:
    """Merge Pass-1 (256) + Pass-2 (64) into G=320 and jointly refine on RAW activations x."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d_merged = np.concatenate([d_pass1, d_pass2], axis=0)  # (320, 3, 768)
    n_groups, b_dim, d_in = d_merged.shape

    model = GrassmannianBSF(d_in=d_in, n_groups=n_groups, group_size=b_dim, l0=l0_joint).to(device)
    with torch.no_grad():
        model.decoder.data.copy_(torch.as_tensor(d_merged, dtype=torch.float32, device=device))
        model.retract_()

    x_all = torch.as_tensor(flat_acts, dtype=torch.float32, device=device)
    n_samples = len(x_all)
    total_var = float(torch.mean(x_all * x_all).item())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    for _ep in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for s in range(0, n_samples, batch_size):
            xb = x_all[perm[s : s + batch_size]]
            opt.zero_grad()
            xh, _, _, _ = model(xb)
            loss = F.mse_loss(xh, xb)
            loss.backward()
            opt.step()
            model.retract_()
        sched.step()

    model.eval()
    mse_tot = 0.0
    with torch.no_grad():
        for s in range(0, n_samples, 4096):
            xb = x_all[s : s + 4096]
            xh, _, _, _ = model(xb)
            mse_tot += float(torch.sum((xb - xh) ** 2).item())
    r2 = 1.0 - (mse_tot / (n_samples * d_in)) / max(total_var, 1e-12)
    del x_all
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return model, {"r2": round(r2, 4), "max_ortho_error": float(model.max_orthonormality_error())}


def run_peeling_for_model(
    label: str,
    model_key: str,
    is_llm: bool,
    layer: int,
    cache_dir: Path,
    image_paths: List[Path],
    text_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Pass-1 -> Pass-2 Peeling -> Joint Refinement -> Unpeeled Iso-Norm Causal Check."""
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[ResidualPeeling] {label} (Layer {layer} -> L11 unpeeled causal check)...", flush=True)

    if is_llm:
        norm_path = cache_dir / f"atlas_llm_{model_key}_l{layer}_n1600_norm.npy"
        stats_path = cache_dir / f"atlas_llm_{model_key}_l{layer}_n1600_stats.npz"
        ckpt_path = cache_dir / f"atlas_llm_bsf_{model_key}_l{layer}_n1600_g256_b3_k6_ep120.pt"
    else:
        norm_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_norm.npy"
        stats_path = cache_dir / f"atlas_{model_key}_l{layer}_n3000_stats.npz"
        ckpt_path = cache_dir / f"atlas_bsf_{model_key}_l{layer}_n3000_g256_b3_k6_ep120.pt"

    stats = np.load(stats_path)
    mu_pos = stats["mu_pos"]
    global_rms = float(stats["global_rms"])
    sel_indices = stats["patch_indices"] if not is_llm else None

    norm_arr = np.load(norm_path)
    n_pos, d_in = norm_arr.shape[1], norm_arr.shape[2]
    flat_full = norm_arr.reshape(-1, d_in)
    del norm_arr

    # Use up to 48,000 samples (exact for DINOv2; stratified subsample for GPT-2)
    rng = np.random.default_rng(seed)
    if len(flat_full) > 48000:
        sub_global_idx = np.sort(rng.choice(len(flat_full), size=48000, replace=False))
        flat_acts = np.ascontiguousarray(flat_full[sub_global_idx], dtype=np.float32)
    else:
        sub_global_idx = np.arange(len(flat_full), dtype=np.int64)
        flat_acts = np.ascontiguousarray(flat_full, dtype=np.float32)
    del flat_full
    entity_ids = (sub_global_idx // n_pos).astype(np.int32)

    # 1. Pass 1: Load cached G=256 BSF and compute exact reconstruction x_hat_1 & residual r^(1)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    bsf1 = GrassmannianBSF(d_in, 256, 3, 6).to(device)
    bsf1.load_state_dict(ckpt["model"])
    bsf1.eval()
    d_pass1 = bsf1.decoder.detach().cpu().numpy()

    x_hat1 = np.empty_like(flat_acts)
    with torch.no_grad():
        for s in range(0, len(flat_acts), 4096):
            xb = torch.as_tensor(flat_acts[s : s + 4096], dtype=torch.float32, device=device)
            xh, _, _, _ = bsf1(xb)
            x_hat1[s : s + 4096] = xh.cpu().numpy()
    del bsf1
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    res1 = flat_acts - x_hat1
    tot_var = float(np.mean(flat_acts ** 2))
    r2_pass1 = float(1.0 - np.mean(res1 ** 2) / tot_var)
    res1_var_frac = float(np.mean(res1 ** 2) / tot_var)
    print(f"  [Pass 1] G=256 R^2={r2_pass1:.4f} | Residual r^(1) holds {res1_var_frac*100:.1f}% of variance", flush=True)

    # 2. Pass 2 Peeling BSF directly on residual r^(1) (G_peel = 64 x 3D, k = 3)
    bsf_peel, m_peel = train_bsf(
        activations=res1, n_groups=64, group_size=3, l0=3, epochs=75,
        batch_size=2048, lr=3e-3, resample_dead=True, seed=seed + 10, verbose=False,
    )
    d_pass2_init = bsf_peel.decoder.detach().cpu().numpy()  # (64, 3, 768)
    print(f"  [Pass 2 Peeling on r^(1)] G_peel=64 R^2_on_residual={m_peel['r2']:.4f} | dead={m_peel['dead_blocks']}", flush=True)
    del bsf_peel, res1, x_hat1
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # 3. GUARDRAIL #1: Merge [Pass 1 (256) ; Pass 2 (64)] -> G=320 and JOINTLY REFINE on RAW x!
    bsf_joint, m_joint = _joint_refine_merged_bsf(
        flat_acts, d_pass1, d_pass2_init, l0_joint=8, epochs=35, seed=seed + 20
    )
    d_joint = bsf_joint.decoder.detach().cpu().numpy()
    d_pass2_ref = d_joint[256:]  # (64, 3, 768)

    # Compute subspace retention of each Pass-2 block after joint refinement (catches ghosts!)
    retentions = [
        float(np.linalg.norm(d_pass2_init[i] @ d_pass2_ref[i].T, ord="fro") / np.sqrt(3.0))
        for i in range(64)
    ]
    n_survived_subspace = int(sum(1 for rv in retentions if rv >= 0.65))

    # Encode ALL 320 blocks on RAW activations x and compute Pass-2 residual r^(2)
    enc_j = encode_blocks(bsf_joint, flat_acts, batch_size=4096, return_u=False)
    z_peel = enc_j["z"][:, 256:, :]
    mask_peel = enc_j["active_mask"][:, 256:]

    # Scan ONLY the 64 jointly-refined Pass-2 blocks directly on RAW x!
    scanned_peel = scan_all_blocks(
        z_codes=z_peel, active_mask=mask_peel, min_active=150, image_ids=entity_ids,
        min_images=25, n_fps=160, n_null=6, seed=seed + 30, verbose=False,
    )
    peel_counts = {c: 0 for c in CLASS_ORDER}
    for s in scanned_peel:
        s["retention"] = round(retentions[int(s["block_id"])], 3)
        peel_counts[s["geometry_class"]] += 1

    new_nl_blocks = [
        s for s in scanned_peel
        if s["geometry_class"] in NONLINEAR_CLASSES and s["retention"] >= 0.65
    ]
    new_nl_blocks = sorted(new_nl_blocks, key=lambda s: s["geo_stretch"], reverse=True)
    print(
        f"  [Guardrail #1 Joint Refine on RAW x] R^2: {r2_pass1:.4f} -> {m_joint['r2']:.4f} (+{m_joint['r2']-r2_pass1:.4f}) | "
        f"Pass-2 subspace survival (>=0.65): {n_survived_subspace}/64 | "
        f"New Surviving Nonlinear Manifolds: {len(new_nl_blocks)} "
        f"(Arc={peel_counts['Curved Arc']}, Sheet={peel_counts['2D Sheet / Disk']}, Ring={peel_counts['Closed Ring (S1)']})",
        flush=True,
    )

    # 4. GUARDRAIL #3: Causal Verification on the UNPEELED Frozen Transformer (L7 -> L11)!
    # Test top newly discovered Pass-2 curved/sheet manifolds with exact Iso-Norm Curve vs Off-Manifold patching
    if is_llm:
        tok, model = _load_llm(model_key, device=device)
        backbone, enc_layers, _ = _get_lm_backbone_and_blocks(model)
        token_seqs = build_token_sequences(text_path, tok, n_sequences=1600, seq_len=128, seed=42)
        n_prefix = 0
    else:
        processor, model = _load_vision_model(model_key, device=device)
        enc_layers = _get_encoder_layers(model)
        n_prefix = _num_prefix_tokens(model_key, model)
        backbone, token_seqs = None, None
    for p in model.parameters():
        p.requires_grad_(False)

    def _run_to_layer(ent_i: int, pos_i: int, end_L: int):
        if is_llm:
            t_idx = 8 + pos_i
            ids = torch.as_tensor(token_seqs[ent_i : ent_i + 1], dtype=torch.long, device=device)
            pos = torch.arange(ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            h = backbone.wte(ids) + backbone.wpe(pos)
            for blk in enc_layers[:end_L]:
                o = blk(h)
                h = o[0] if isinstance(o, tuple) else o
            return h, t_idx
        else:
            t_idx = n_prefix + int(sel_indices[pos_i])
            im = load_center_cropped_224(image_paths[ent_i], size=224)
            pv = processor(images=[im], do_resize=False, do_center_crop=False, return_tensors="pt")["pixel_values"].to(device)
            h = _embed_pixels(model, pv)
            for blk in enc_layers[:end_L]:
                h = _run_block(blk, h)
            return h, t_idx

    def _run_tail(h_in: torch.Tensor, start_L: int, end_L: int) -> torch.Tensor:
        h = h_in
        for blk in enc_layers[start_L:end_L]:
            if is_llm:
                o = blk(h)
                h = o[0] if isinstance(o, tuple) else o
            else:
                h = _run_block(blk, h)
        return h

    # Test up to 6 surviving Pass-2 nonlinear manifolds (or top surviving structured blocks if fewer)
    test_blocks = new_nl_blocks[:6]
    if len(test_blocks) < 3:
        extra = [s for s in scanned_peel if s["retention"] >= 0.65 and s not in test_blocks]
        test_blocks = (test_blocks + extra)[:5]

    causal_peel_results = []
    with torch.no_grad():
        for tb in test_blocks:
            g_local = int(tb["block_id"])
            D_g = torch.as_tensor(d_pass2_ref[g_local], dtype=torch.float32, device=device)
            act_local = np.flatnonzero(mask_peel[:, g_local])
            u_cloud = z_peel[act_local, g_local, :]
            if len(act_local) < 20:
                continue

            # Evaluate 10 pairs per newly peeled block
            dcos_curve, dcos_isooff = [], []
            for _p in range(10):
                i_l, j_l = rng.choice(len(act_local), size=2, replace=False)
                g_i = int(sub_global_idx[act_local[i_l]])
                g_j = int(sub_global_idx[act_local[j_l]])
                ent_i, pos_i = g_i // n_pos, g_i % n_pos
                ent_j, pos_j = g_j // n_pos, g_j % n_pos

                h_i, ti = _run_to_layer(ent_i, pos_i, layer)
                h_j, tj = _run_to_layer(ent_j, pos_j, layer)
                y11_i = _run_tail(h_i, layer, 11)[0, ti]
                y11_j = _run_tail(h_j, layer, 11)[0, tj]
                base_cos = float(F.cosine_similarity(y11_i[None, :], y11_j[None, :]).item())

                mu_pi = torch.as_tensor(mu_pos[pos_i], dtype=torch.float32, device=device)
                x_n = (h_i[0, ti] - mu_pi) / global_rms
                u_i_vec = (D_g @ x_n).cpu().numpy()
                u_j_vec = u_cloud[j_l]
                u_off_vec = _iso_norm_off_manifold_step(u_i_vec, u_j_vec, rng)

                # On-manifold patch vs exact Iso-Norm Off-Manifold patch
                for target_u, bucket in [(u_j_vec, dcos_curve), (u_off_vec, dcos_isooff)]:
                    h_mod = h_i.clone()
                    du = torch.as_tensor(target_u - u_i_vec, dtype=torch.float32, device=device)
                    x_new = x_n + (D_g.T @ du)
                    h_mod[0, ti] = x_new * global_rms + mu_pi
                    y11_m = _run_tail(h_mod, layer, 11)[0, ti]
                    bucket.append(float(F.cosine_similarity(y11_m[None, :], y11_j[None, :]).item()) - base_cos)

            mc = float(np.mean(dcos_curve))
            mo = float(np.mean(dcos_isooff))
            causal_peel_results.append({
                "peel_block_id": 256 + g_local,
                "geometry_class": tb["geometry_class"],
                "retention": tb["retention"],
                "dcos_on_manifold": round(mc, 5),
                "dcos_iso_off": round(mo, 5),
                "beats_iso_off": bool(mc > mo),
            })

        # Causal Stopping Floor: replace r^(1) vs r^(2) with norm-matched noise on 16 real inputs!
        # Load Pass-1 BSF again briefly to get exact x_hat_1 on those 16 inputs
        bsf1 = GrassmannianBSF(d_in, 256, 3, 6).to(device)
        bsf1.load_state_dict(ckpt["model"])
        bsf1.eval()
        r1_shifts, r2_shifts = [], []
        floor_picks = rng.choice(len(sub_global_idx), size=16, replace=False)
        for fp in floor_picks:
            g_id = int(sub_global_idx[fp])
            ent_i, pos_i = g_id // n_pos, g_id % n_pos
            h_i, ti = _run_to_layer(ent_i, pos_i, layer)
            y11_clean = _run_tail(h_i, layer, 11)[0, ti]
            mu_pi = torch.as_tensor(mu_pos[pos_i], dtype=torch.float32, device=device)
            x_n = ((h_i[0, ti] - mu_pi) / global_rms)[None, :]

            xh1, _, _, _ = bsf1(x_n)
            xh2, _, _, _ = bsf_joint(x_n)
            for xh_cur, bucket in [(xh1, r1_shifts), (xh2, r2_shifts)]:
                res_v = x_n - xh_cur
                noise = torch.randn_like(res_v)
                noise = noise * (torch.linalg.norm(res_v) / (torch.linalg.norm(noise) + 1e-8))
                h_mod = h_i.clone()
                h_mod[0, ti] = (xh_cur + noise)[0] * global_rms + mu_pi
                y11_m = _run_tail(h_mod, layer, 11)[0, ti]
                bucket.append(float(1.0 - F.cosine_similarity(y11_m[None, :], y11_clean[None, :]).item()))
        del bsf1

    del model, bsf_joint, enc_j, flat_acts
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    n_wins = sum(1 for c in causal_peel_results if c["beats_iso_off"])
    print(
        f"  [Guardrail #3 Unpeeled Causal] Newly peeled manifolds beating Iso-Norm Off: "
        f"{n_wins}/{len(causal_peel_results)} | "
        f"Causal Noise-Floor L11 Dist: after Pass1={np.mean(r1_shifts):.4f} -> after Pass2={np.mean(r2_shifts):.4f}",
        flush=True,
    )
    for c in causal_peel_results:
        print(
            f"    Blk {c['peel_block_id']} [{c['geometry_class']}, ret={c['retention']:.2f}]: "
            f"On-Manifold={c['dcos_on_manifold']:+.5f} vs IsoOff={c['dcos_iso_off']:+.5f} "
            f"({'WIN' if c['beats_iso_off'] else 'LOSS'})",
            flush=True,
        )

    return {
        "label": label,
        "model": model_key,
        "layer": layer,
        "r2_pass1": round(r2_pass1, 4),
        "r2_pass2_on_residual": round(float(m_peel["r2"]), 4),
        "r2_joint_refined": m_joint["r2"],
        "r2_gain": round(m_joint["r2"] - r2_pass1, 4),
        "pass2_subspace_survival_count": n_survived_subspace,
        "pass2_mean_retention": round(float(np.mean(retentions)), 3),
        "pass2_class_counts": peel_counts,
        "n_new_surviving_nonlinear": len(new_nl_blocks),
        "causal_peel_wins": n_wins,
        "causal_peel_total": len(causal_peel_results),
        "causal_peel_blocks": causal_peel_results,
        "causal_floor_pass1_l11_dist": round(float(np.mean(r1_shifts)), 4),
        "causal_floor_pass2_l11_dist": round(float(np.mean(r2_shifts)), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent.parent
    cache_dir = root / "outputs" / "cache"
    out_dir = root / "outputs" / "mechanisms" / "residual_peeling"
    out_dir.mkdir(parents=True, exist_ok=True)

    img_data = load_imagenette_subset(cache_dir, n_images=3000, seed=42)
    text_path = cache_dir / "wikitext2_raw.txt"

    results = [
        run_peeling_for_model("DINOv2 Layer 7", "dinov2", False, 7, cache_dir, img_data["image_paths"], text_path, seed=42),
        run_peeling_for_model("GPT-2 Layer 7", "gpt2", True, 7, cache_dir, img_data["image_paths"], text_path, seed=142),
    ]

    json_path = out_dir / "residual_peeling_report.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 3-Panel Summary Figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    names = [r["label"] for r in results]
    xs = np.arange(len(results))
    w = 0.32

    # Panel A: R^2 Gain from Pass 1 -> Jointly Refined Pass 1+2
    r1 = [r["r2_pass1"] for r in results]
    rj = [r["r2_joint_refined"] for r in results]
    axes[0].bar(xs - w / 2, r1, width=w, color="#a0aec0", label="Pass 1 BSF (G=256)")
    axes[0].bar(xs + w / 2, rj, width=w, color="#3182ce", label="Merged Pass 1+2 Jointly Refined (G=320)")
    for i in range(len(results)):
        axes[0].text(xs[i] - w / 2, r1[i] + 0.015, f"{r1[i]:.3f}", ha="center", fontsize=8.5)
        axes[0].text(xs[i] + w / 2, rj[i] + 0.015, f"{rj[i]:.3f}\n(+{rj[i]-r1[i]:.3f})", ha="center", fontsize=8.5, fontweight="bold", color="#2b6cb0")
    axes[0].set_title("A. Guardrail #1: Joint Refinement R² on Raw x", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Reconstruction R²")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 0.85)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    # Panel B: Newly Discovered Pass-2 Manifolds — Unpeeled Causal On-Manifold vs Iso-Off!
    on_m = [float(np.mean([b["dcos_on_manifold"] for b in r["causal_peel_blocks"]])) if r["causal_peel_blocks"] else 0.0 for r in results]
    off_m = [float(np.mean([b["dcos_iso_off"] for b in r["causal_peel_blocks"]])) if r["causal_peel_blocks"] else 0.0 for r in results]
    axes[1].bar(xs - w / 2, on_m, width=w, color="#e53e3e", label="Pass-2 On-Manifold Patch (Unpeeled Net)")
    axes[1].bar(xs + w / 2, off_m, width=w, color="#a0aec0", label="Exact Iso-Norm Off-Manifold Control")
    for i in range(len(results)):
        w_str = f"{results[i]['causal_peel_wins']}/{results[i]['causal_peel_total']} wins"
        axes[1].text(xs[i] - w / 2, on_m[i] + 0.0005, f"{on_m[i]:+.4f}\n({w_str})", ha="center", fontsize=8, fontweight="bold", color="#c53030")
        axes[1].text(xs[i] + w / 2, off_m[i] + 0.0005, f"{off_m[i]:+.4f}", ha="center", fontsize=8)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("B. Guardrail #3: Unpeeled L7->L11 Causal Verification", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Mean Layer-11 Cosine Shift Toward Target")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    # Panel C: Causal Stopping Floor (L11 shift when replacing residual with norm-matched noise)
    f1 = [r["causal_floor_pass1_l11_dist"] for r in results]
    f2 = [r["causal_floor_pass2_l11_dist"] for r in results]
    axes[2].bar(xs - w / 2, f1, width=w, color="#dd6b20", label="Noise-Replace Pass-1 Residual r^(1)")
    axes[2].bar(xs + w / 2, f2, width=w, color="#38a169", label="Noise-Replace Pass-2 Residual r^(2)")
    for i in range(len(results)):
        axes[2].text(xs[i] - w / 2, f1[i] + 0.004, f"{f1[i]:.4f}", ha="center", fontsize=8.5)
        axes[2].text(xs[i] + w / 2, f2[i] + 0.004, f"{f2[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold", color="#276749")
    axes[2].set_title("C. Causal Stopping Rule: Residual Noise-Replacement Shift", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("L11 Cosine Distance (1 - cos) vs. Clean")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(names)
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Iterative Residual Peeling with Mandatory Anti-Ghost & Unpeeled Causal Guardrails", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = out_dir / "residual_peeling_summary.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== ITERATIVE RESIDUAL PEELING COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"Saved: {json_path} & {plot_path}", flush=True)


if __name__ == "__main__":
    main()
