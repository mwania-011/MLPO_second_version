"""Validation-only R4 decoder diagnostics; never evaluates official test images."""
from __future__ import annotations

import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from security_evaluation.reconstruction_r3 import build_decoder, seed_everything


class FiLMResidualBlock(nn.Module):
    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, bias = self.film(cond).chunk(2, dim=1)
        h = self.norm1(self.conv1(x))
        h = F.gelu(h * (1 + scale[:, :, None, None]) + bias[:, :, None, None])
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class FullResolutionFiLMDecoder(nn.Module):
    """Observation-conditioned decoder with a learned full-resolution spatial seed.

    This is an exploratory alternative inductive bias, not presumed superior to R3's
    U-Net. It is only selected/reported by validation MSE in the diagnostic runner.
    """
    def __init__(self, input_dim: int, base: int = 32, cond_dim: int = 128, blocks: int = 4):
        super().__init__()
        self.input_dim = int(input_dim)
        self.condition = nn.Sequential(nn.Linear(input_dim, cond_dim), nn.GELU(),
                                       nn.Linear(cond_dim, cond_dim), nn.GELU())
        self.seed = nn.Linear(cond_dim, base * 32 * 32)
        self.blocks = nn.ModuleList(FiLMResidualBlock(base, cond_dim) for _ in range(blocks))
        self.output = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"FullResolutionFiLMDecoder expects [N,{self.input_dim}]")
        cond = self.condition(x)
        h = self.seed(cond).reshape(-1, self.seed.out_features // (32 * 32), 32, 32)
        for block in self.blocks:
            h = block(h, cond)
        return torch.sigmoid(self.output(h))


def build_r4_decoder(kind: str, input_dim: int) -> nn.Module:
    if kind == "fullres_film":
        return FullResolutionFiLMDecoder(input_dim)
    if kind in {"residual_mlp", "conv", "observation_unet"}:
        return build_decoder(kind, input_dim)
    raise ValueError("unsupported R4 diagnostic architecture")


def fit_validation_attacker(train_x: torch.Tensor, train_y: torch.Tensor,
                            val_x: torch.Tensor, val_y: torch.Tensor, *,
                            architecture: str, seed: int, epochs: int = 5,
                            batch_size: int = 128, learning_rate: float = 1e-3,
                            device: str = "cuda", return_model: bool = False) -> tuple[dict[str, Any], Any]:
    """Train only on supplied training tensors and select the epoch by validation MSE."""
    if epochs < 1 or epochs > 200:
        raise ValueError("validation diagnostic epochs must be in [1,200]")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if train_x.ndim != 2 or val_x.ndim != 2 or train_x.shape[1] != val_x.shape[1]:
        raise ValueError("observations must be matching [N,D] matrices")
    if train_y.shape != (len(train_x), 3, 32, 32) or val_y.shape != (len(val_x), 3, 32, 32):
        raise ValueError("targets must match observations and have shape [N,3,32,32]")
    if not torch.isfinite(train_x).all() or not torch.isfinite(val_x).all():
        raise ValueError("observations must be finite")
    if not torch.isfinite(train_y).all() or not torch.isfinite(val_y).all():
        raise ValueError("targets must be finite")
    seed_everything(seed)
    dev = torch.device(device)
    model = build_r4_decoder(architecture, int(train_x.shape[1])).to(dev)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(train_x.float(), train_y.float()), batch_size=batch_size,
                        shuffle=True, drop_last=False, generator=generator)
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    optimizer_steps = 0
    gradient_norms = []
    finite_gradient_checks = 0
    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_sum, train_n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = F.mse_loss(prediction, yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss at epoch {epoch}")
            loss.backward()
            grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
            if any(not torch.isfinite(g).all() for g in grads):
                raise FloatingPointError(f"nonfinite gradient at epoch {epoch}")
            finite_gradient_checks += len(grads)
            if grads:
                batch_grad_norm = float(torch.sqrt(sum(g.float().square().sum() for g in grads)).item())
                if not np.isfinite(batch_grad_norm):
                    raise FloatingPointError(f"nonfinite gradient norm at epoch {epoch}")
                gradient_norms.append(batch_grad_norm)
            optimizer.step()
            optimizer_steps += 1
            train_sum += float(loss.detach()) * yb.numel()
            train_n += yb.numel()
        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(val_x), batch_size):
                xb = val_x[start:start + batch_size].to(dev).float()
                yb = val_y[start:start + batch_size].to(dev).float()
                pred = model(xb)
                val_sum += float(F.mse_loss(pred, yb, reduction="sum"))
                val_n += yb.numel()
        row = {"epoch": epoch, "train_mse": train_sum / train_n,
               "val_mse": val_sum / val_n,
               "learning_rate": float(optimizer.param_groups[0]["lr"]),
               "optimizer_steps": int(optimizer_steps),
               "gradient_norm_mean_so_far": float(np.mean(gradient_norms)) if gradient_norms else None,
               "gradient_norm_max_so_far": float(np.max(gradient_norms)) if gradient_norms else None}
        history.append(row)
        if row["val_mse"] < best_val:
            best_val = row["val_mse"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no finite validation-selected checkpoint was produced")
    model.load_state_dict(best_state)
    model.eval()
    metadata = {
        "architecture": architecture, "seed": int(seed), "epochs_requested": int(epochs),
        "best_epoch": int(best_epoch), "best_validation_mse": float(best_val),
        "parameter_count": int(parameter_count), "batch_size": int(batch_size),
        "learning_rate": float(learning_rate), "history": history,
        "optimizer_diagnostics": {
            "optimizer": "Adam", "optimizer_steps": int(optimizer_steps),
            "finite_gradient_tensor_checks": int(finite_gradient_checks),
            "gradient_norm_samples": int(len(gradient_norms)),
            "gradient_norm_mean": float(np.mean(gradient_norms)) if gradient_norms else None,
            "gradient_norm_max": float(np.max(gradient_norms)) if gradient_norms else None,
            "final_optimizer_state_parameter_count": int(len(optimizer.state)),
            "final_optimizer_state_tensors": int(sum(
                1 for state in optimizer.state.values() for value in state.values()
                if torch.is_tensor(value))),
        },
        "elapsed_seconds": float(time.perf_counter() - start_time),
        "selection_rule": "minimum validation MSE; official test partition not accessed",
    }
    return metadata, (model if return_model else int(best_epoch))


def pixel_mean_mse(train_images: torch.Tensor, evaluation_images: torch.Tensor) -> float:
    if train_images.ndim != 4 or evaluation_images.ndim != 4:
        raise ValueError("image tensors must be NCHW")
    if tuple(train_images.shape[1:]) != (3, 32, 32) or tuple(evaluation_images.shape[1:]) != (3, 32, 32):
        raise ValueError("expected CIFAR-10 RGB image shape")
    prior = train_images.float().mean(dim=0, keepdim=True)
    return float((evaluation_images.float() - prior).square().mean().item())


def shuffled_observation_control(train_x: torch.Tensor, *, seed: int) -> torch.Tensor:
    """Permute training observations only; image targets and validation pairs stay fixed."""
    if train_x.ndim != 2 or len(train_x) < 2:
        raise ValueError("at least two training observations are required")
    g = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(train_x), generator=g)
    if torch.equal(permutation, torch.arange(len(train_x))):
        permutation = torch.roll(permutation, shifts=1)
    return train_x[permutation]
