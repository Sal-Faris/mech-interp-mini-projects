"""Grassmannian Block-Sparse Featurizer (BSF) implementation and training loop.

A GrassmannianBSF breaks an activation vector x in R^d into a sparse sum of
small b-dimensional subspaces (here b = 3):

    1. Project x onto each orthonormal 3D block:   u_g = x @ D_g^T
    2. Scale each block by a learned scalar:       z_g = gamma_g * u_g
    3. Keep only the top-K blocks by L2 norm ||z_g||_2 (Block Top-K)
    4. Reconstruct:                                x_hat = sum_g z_g @ D_g

After every optimizer step, each decoder block D_g is retracted back onto the
Stiefel manifold so D_g @ D_g^T = I_b holds to machine precision.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def polar_retract_blocks(decoder: torch.Tensor) -> torch.Tensor:
    """Project each block D_g (shape: [n_groups, b, d]) onto D_g @ D_g^T = I_b.

    Beginner's Intuition (Why do we do this after every optimizer step?):
        Adam moves the 3 vectors in each block D_g slightly out of alignment
        (they stop being unit-length and 90 degrees apart). If we left them
        skewed, a circle inside the block could get squashed into an ellipse
        purely by the coordinate system!

        The polar factor  D_ortho = (D @ D^T)^(-1/2) @ D  is the mathematically
        closest row-orthonormal basis to D in Frobenius norm. Unlike Gram-Schmidt
        (QR), it treats all 3 basis directions symmetrically without favoring
        axis 1 over axis 3. Because D @ D^T is only a tiny (3 x 3) matrix per
        block, `torch.linalg.eigh` solves all 192 blocks in < 0.1 ms.
    """
    # Step 1: Compute the tiny (b x b) Gram matrix G_g = D_g @ D_g^T for each block
    gram = torch.bmm(decoder, decoder.transpose(1, 2))
    # Step 2: Eigendecompose G_g = V diag(lambda) V^T (symmetric positive semidefinite)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    # Step 3: Build G_g^(-1/2) = V diag(1 / sqrt(lambda)) V^T
    inv_sqrt_vals = eigvals.clamp(min=1e-8).rsqrt()
    inv_sqrt_gram = (
        eigvecs * inv_sqrt_vals.unsqueeze(1)
    ) @ eigvecs.transpose(1, 2)
    # Step 4: Multiply G_g^(-1/2) @ D_g -> rows are now exact unit orthogonal vectors
    return torch.bmm(inv_sqrt_gram, decoder)


class GrassmannianBSF(nn.Module):
    """Clean PyTorch implementation of a Grassmannian Block-Sparse Featurizer."""

    def __init__(
        self,
        d_in: int,
        n_groups: int,
        group_size: int = 3,
        l0: int = 6,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_groups = n_groups
        self.group_size = group_size
        self.l0 = l0

        # Decoder blocks D_g of shape (n_groups, group_size, d_in)
        init_decoder = torch.randn(n_groups, group_size, d_in) / math.sqrt(d_in)
        init_decoder = polar_retract_blocks(init_decoder)
        self.decoder = nn.Parameter(init_decoder)

        # One learned positive scale per block, initialized to 1.0
        self.gamma = nn.Parameter(torch.ones(n_groups))

    @torch.no_grad()
    def retract_(self) -> None:
        """Enforce exact intra-block orthonormality D_g D_g^T = I_b and gamma > 0."""
        self.decoder.data.copy_(polar_retract_blocks(self.decoder.data))
        self.gamma.data.clamp_(min=0.05)

    @torch.no_grad()
    def max_orthonormality_error(self) -> float:
        """Compute max_g ||D_g D_g^T - I_b||_inf across all blocks."""
        gram = torch.bmm(self.decoder, self.decoder.transpose(1, 2))
        eye = torch.eye(self.group_size, device=gram.device, dtype=gram.dtype)
        return float((gram - eye.unsqueeze(0)).abs().max().item())

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unscaled orthonormal projections u_g = x @ D_g^T.

        Uses a single flat matrix multiply (faster and simpler than einsum):
            decoder has shape (n_groups, group_size, d_in)
            decoder_flat has shape (n_groups * group_size, d_in)
            x @ decoder_flat.T has shape (batch, n_groups * group_size)

        Args:
            x: Input tensor of shape (batch, d_in).
        Returns:
            u: Tensor of shape (batch, n_groups, group_size).
        """
        decoder_flat = self.decoder.reshape(self.n_groups * self.group_size, self.d_in)
        return (x @ decoder_flat.T).reshape(-1, self.n_groups, self.group_size)

    def encode(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run tied projection, per-block scaling, and Block Top-K selection.

        Returns:
            z: Sparse scaled block codes (batch, n_groups, group_size)
            u_active: Sparse unscaled projections (batch, n_groups, group_size)
            active_mask: Boolean mask of active blocks (batch, n_groups)
            z_pre: Dense pre-Top-K scaled codes (batch, n_groups, group_size)
        """
        u_dense = self.project(x)
        z_pre = u_dense * self.gamma.view(1, self.n_groups, 1)

        # Select top-l0 blocks per sample using Euclidean norm ||z_g||_2
        block_norms = torch.linalg.norm(z_pre, dim=-1)  # (batch, n_groups)
        topk_idx = torch.topk(block_norms, k=self.l0, dim=-1).indices

        active_mask = torch.zeros_like(block_norms, dtype=torch.bool)
        active_mask.scatter_(dim=1, index=topk_idx, value=True)

        mask_f = active_mask.unsqueeze(-1).to(z_pre.dtype)
        z = z_pre * mask_f
        u_active = u_dense * mask_f
        return z, u_active, active_mask, z_pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct activations x_hat = sum_g z_g @ D_g via one flat matmul."""
        z_flat = z.reshape(-1, self.n_groups * self.group_size)
        decoder_flat = self.decoder.reshape(self.n_groups * self.group_size, self.d_in)
        return z_flat @ decoder_flat

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass returning (x_hat, z, active_mask, z_pre)."""
        z, _, active_mask, z_pre = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z, active_mask, z_pre


def train_bsf(
    activations: np.ndarray,
    n_groups: int,
    group_size: int = 3,
    l0: int = 6,
    epochs: int = 160,
    batch_size: int = 512,
    lr: float = 3e-3,
    resample_dead: bool = True,
    checkpoint_path: Optional[Path] = None,
    seed: int = 42,
    device: str | None = None,
    verbose: bool = True,
) -> Tuple[GrassmannianBSF, Dict[str, float]]:
    """Train a GrassmannianBSF on cached activation vectors.

    If `resample_dead=True`, dead or starved blocks are re-initialized twice
    during the first half of training (at 20% and 45% of epochs) onto the
    top-`group_size` principal directions of high-residual neighborhoods.
    This prevents early-winning blocks from merging multiple manifolds into
    spare basis axes while other blocks sit unused.

    If `checkpoint_path` is provided, training checkpoints are saved periodically
    and automatically resumed if the file already exists.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    x_all = torch.as_tensor(activations, dtype=torch.float32)
    n_samples, d_in = x_all.shape

    model = GrassmannianBSF(
        d_in=d_in, n_groups=n_groups, group_size=group_size, l0=l0
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )

    start_epoch = 1
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if (
            ckpt.get("n_groups") == n_groups
            and ckpt.get("group_size") == group_size
            and ckpt.get("l0") == l0
            and ckpt.get("d_in") == d_in
            and ckpt.get("epochs") == epochs
        ):
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = int(ckpt["epoch"]) + 1
            if verbose:
                print(f"  [BSF] Resumed checkpoint from {checkpoint_path} at epoch {start_epoch - 1}/{epochs}")

    # Resample dead/starved blocks twice during the first half of training onto
    # high-residual local subspaces (standard SAE/BSF dead-feature revival).
    resample_epochs = {max(5, int(round(0.20 * epochs))), max(10, int(round(0.45 * epochs)))}
    dead_frac_threshold = max(1e-3, 0.05 * float(l0) / float(n_groups))

    # Keep dataset on GPU if it fits comfortably (< 1.2 GB), else stream batches
    data_bytes = x_all.numel() * 4
    on_gpu = device.startswith("cuda") and data_bytes < 1_200_000_000
    if on_gpu:
        x_all = x_all.to(device)

    total_var = float(((x_all - x_all.mean(dim=0, keepdim=True)) ** 2).mean().item())
    last_r2 = 0.0

    for epoch in range(start_epoch, epochs + 1):
        perm = torch.randperm(n_samples, device=x_all.device)
        epoch_mse_sum = 0.0
        n_batches = 0
        epoch_counts = torch.zeros(n_groups, dtype=torch.long, device=device)

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_all[idx]
            if not on_gpu:
                xb = xb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            x_hat, _, active_mask, _ = model(xb)
            mse_loss = (xb - x_hat).pow(2).mean()

            mse_loss.backward()
            optimizer.step()
            model.retract_()

            epoch_counts += active_mask.sum(dim=0)
            epoch_mse_sum += float(mse_loss.item())
            n_batches += 1

        scheduler.step()
        mean_mse = epoch_mse_sum / max(n_batches, 1)
        last_r2 = 1.0 - (mean_mse / max(total_var, 1e-12))

        # High-residual SVD resampling for dead/underused blocks
        if resample_dead and epoch in resample_epochs:
            dead_ids = torch.where(epoch_counts < dead_frac_threshold * n_samples)[0]
            if len(dead_ids) > 0:
                with torch.no_grad():
                    sub_n = min(n_samples, 16384)
                    sub_idx = torch.randperm(n_samples, device=x_all.device)[:sub_n]
                    x_sub = x_all[sub_idx].to(device)
                    # Compute residuals in chunks to keep VRAM low
                    res_chunks = []
                    for s in range(0, sub_n, batch_size * 2):
                        xb_s = x_sub[s : s + batch_size * 2]
                        xh_s, _, _, _ = model(xb_s)
                        res_chunks.append(xb_s - xh_s)
                    res_sub = torch.cat(res_chunks, dim=0)
                    res_sq = res_sub.pow(2).sum(dim=-1)
                    probs = res_sq / res_sq.sum().clamp(min=1e-12)
                    r_unit = res_sub / res_sub.norm(dim=-1, keepdim=True).clamp(min=1e-8)

                    k_nb = min(64, sub_n)
                    for g in dead_ids.tolist():
                        anchor = int(torch.multinomial(probs, 1).item())
                        top_nb = torch.topk(r_unit @ r_unit[anchor], k=k_nb).indices
                        _, _, vh = torch.linalg.svd(res_sub[top_nb], full_matrices=False)
                        model.decoder.data[g].copy_(vh[:group_size])
                        model.gamma.data[g] = 1.0
                    model.retract_()

                    # Reset Adam moments so resampled blocks compete on equal footing
                    for param in model.parameters():
                        if param in optimizer.state:
                            optimizer.state[param]["exp_avg"].zero_()
                            optimizer.state[param]["exp_avg_sq"].zero_()

        if checkpoint_path is not None and (epoch % 20 == 0 or epoch == epochs):
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "epochs": epochs,
                    "d_in": d_in,
                    "n_groups": n_groups,
                    "group_size": group_size,
                    "l0": l0,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                checkpoint_path,
            )

        if verbose and (epoch == 1 or epoch % max(1, epochs // 8) == 0 or epoch == epochs):
            ortho_err = model.max_orthonormality_error()
            dead_now = int((epoch_counts == 0).sum().item())
            print(
                f"  [BSF] Epoch {epoch:3d}/{epochs} | "
                f"MSE={mean_mse:.5f} | R^2={last_r2:.4f} | "
                f"dead={dead_now}/{n_groups} | ortho_err={ortho_err:.2e}",
                flush=True,
            )

    # Final full-dataset pass to compute exact R^2 and dead block count
    model.eval()
    mse_total = 0.0
    block_counts = torch.zeros(n_groups, dtype=torch.long, device=device)
    with torch.no_grad():
        for start in range(0, n_samples, batch_size * 2):
            xb = x_all[start : start + batch_size * 2]
            if not on_gpu:
                xb = xb.to(device)
            x_hat, _, active_mask, _ = model(xb)
            mse_total += float((xb - x_hat).pow(2).sum().item())
            block_counts += active_mask.sum(dim=0)

    exact_mse = mse_total / (n_samples * d_in)
    exact_r2 = 1.0 - (exact_mse / max(total_var, 1e-12))
    dead_blocks = int((block_counts == 0).sum().item())
    ortho_err = model.max_orthonormality_error()

    metrics = {
        "r2": float(exact_r2),
        "mse": float(exact_mse),
        "dead_blocks": dead_blocks,
        "active_blocks": int(n_groups - dead_blocks),
        "max_ortho_error": float(ortho_err),
        "device": device,
        "epochs": epochs,
    }
    return model, metrics


@torch.no_grad()
def encode_blocks(
    model: GrassmannianBSF,
    activations: np.ndarray,
    batch_size: int = 2048,
) -> Dict[str, np.ndarray]:
    """Encode a dataset into sparse block codes z_g, projections u_g, and masks.

    Returns a dictionary of NumPy arrays:
        - "z": (N, n_groups, group_size) float32 scaled sparse block codes
        - "u": (N, n_groups, group_size) float32 unscaled sparse projections
        - "active_mask": (N, n_groups) bool mask of Top-K active blocks
    """
    model.eval()
    device = next(model.parameters()).device
    n_samples = activations.shape[0]

    z_out = np.zeros((n_samples, model.n_groups, model.group_size), dtype=np.float32)
    u_out = np.zeros((n_samples, model.n_groups, model.group_size), dtype=np.float32)
    mask_out = np.zeros((n_samples, model.n_groups), dtype=bool)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = torch.as_tensor(activations[start:end], dtype=torch.float32, device=device)
        z, u_active, active_mask, _ = model.encode(xb)
        z_out[start:end] = z.cpu().numpy()
        u_out[start:end] = u_active.cpu().numpy()
        mask_out[start:end] = active_mask.cpu().numpy()

    return {"z": z_out, "u": u_out, "active_mask": mask_out}
