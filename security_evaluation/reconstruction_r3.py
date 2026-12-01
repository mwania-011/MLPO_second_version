"""R3 adaptive reconstruction protocol. R2 source and data are read-only."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

# Reuse R2's audited metric implementation without modifying it.
from security_evaluation.reconstruction_r2 import image_metrics

R3_CHANNELS = ("v4_public", "v5_public", "v5_compromised")
R3_SEEDS = (20261017, 20261018, 20261019, 20261020, 20261021)
EXPECTED_OPERATOR = {
    "q": 17, "gamma": 4, "sigma": 1.0, "noise_bound": 2,
    "matrix_seed": 71017, "adapter_temperature": 2.0, "adapter_bound": 1.0,
}
EXPECTED_BUNDLE_SHA256 = "6EA7F6CE19512D96D2B7013F0EB132892F65648D390769373DEDAE9E737F0A62"
EXPECTED_STAGE_A_SHA256 = "581F5730ACE3E1F8A97D23F19EBA38EC9796EBABA4C642783A73B852F882EA47"
EXPECTED_STAGE_C_SHA256 = "8231701C053EE093D36AB5F3A8B2817AF347E1A4D4ED0FD06B39C7915EEDEF74"
EXPECTED_SCHEMA = "mlpo-reconstruction-r2-observation-bundle-v1"
REQUIRED_PROVENANCE = {
    "stage_a_checkpoint_sha256", "protected_checkpoint_sha256", "operator",
    "adapter_transform", "model_input_normalization", "metric_target_range",
    "noise_policy", "source_revision", "channel_semantics", "split_policy",
    "leakage_audit",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic kernels where available; do not silently permit nondeterministic fallback.
    torch.use_deterministic_algorithms(True, warn_only=True)


class ResidualMLPBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, width))
    def forward(self, x):
        return x + 0.5 * self.net(self.norm(x))


class ResidualMLPDecoder(nn.Module):
    """Vector observation -> RGB image, with residual fully-connected blocks."""
    def __init__(self, input_dim: int, width: int = 1024, blocks: int = 4):
        super().__init__()
        self.input_dim = int(input_dim)
        self.project = nn.Sequential(nn.Linear(input_dim, width), nn.GELU())
        self.blocks = nn.Sequential(*(ResidualMLPBlock(width) for _ in range(blocks)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3072), nn.Sigmoid())
    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"ResidualMLPDecoder expects [N,{self.input_dim}] observations")
        return self.head(self.blocks(self.project(x))).reshape(-1, 3, 32, 32)


class ConvDecoder(nn.Module):
    """Vector observation -> learned spatial seed -> convolutional upsampling decoder."""
    def __init__(self, input_dim: int, base: int = 128):
        super().__init__()
        self.input_dim = int(input_dim)
        self.fc = nn.Sequential(nn.Linear(input_dim, base * 4 * 4), nn.GELU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(base, base // 2, 4, 2, 1), nn.BatchNorm2d(base // 2), nn.GELU(),
            nn.ConvTranspose2d(base // 2, base // 4, 4, 2, 1), nn.BatchNorm2d(base // 4), nn.GELU(),
            nn.ConvTranspose2d(base // 4, base // 8, 4, 2, 1), nn.BatchNorm2d(base // 8), nn.GELU(),
            nn.Conv2d(base // 8, 3, 3, padding=1), nn.Sigmoid())
    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"ConvDecoder expects [N,{self.input_dim}] observations")
        return self.net(self.fc(x).reshape(-1, self.fc[0].out_features // 16, 4, 4))


class FiLMBlock(nn.Module):
    """Convolutional block modulated by the observation embedding."""
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
    def forward(self, x, cond):
        scale, bias = self.film(cond).chunk(2, dim=1)
        h = self.norm1(self.conv1(x))
        h = F.gelu(h * (1 + scale[:, :, None, None]) + bias[:, :, None, None])
        h = self.norm2(self.conv2(h))
        return F.gelu(self.skip(x) + h)


class ObservationUNetDecoder(nn.Module):
    """Observation-conditioned U-Net-like decoder; no raw image enters the model."""
    def __init__(self, input_dim: int, base: int = 64, cond_dim: int = 256):
        super().__init__()
        self.input_dim = int(input_dim)
        self.condition = nn.Sequential(nn.Linear(input_dim, cond_dim), nn.GELU(),
                                       nn.Linear(cond_dim, cond_dim), nn.GELU())
        self.seed = nn.Linear(cond_dim, base * 8 * 4 * 4)
        self.enc0 = FiLMBlock(base * 8, base * 8, cond_dim)
        self.down1 = nn.Conv2d(base * 8, base * 8, 4, 2, 1)
        self.enc1 = FiLMBlock(base * 8, base * 4, cond_dim)
        self.down2 = nn.Conv2d(base * 4, base * 4, 4, 2, 1)
        self.mid = FiLMBlock(base * 4, base * 4, cond_dim)
        self.up1 = nn.ConvTranspose2d(base * 4, base * 4, 4, 2, 1)
        self.dec1 = FiLMBlock(base * 8, base * 4, cond_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        # up2(d1): 2b + e0: 8b + resized e1: 4b = 14b input channels.
        self.dec2 = FiLMBlock(base * 14, base * 2, cond_dim)
        self.up3 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        # up3(d2): b + resized e0: 8b + resized e1: 4b = 13b input channels.
        self.dec3 = FiLMBlock(base * 13, base, cond_dim)
        self.out = nn.Sequential(nn.Conv2d(base, 3, 3, padding=1), nn.Sigmoid())
    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"ObservationUNetDecoder expects [N,{self.input_dim}] observations")
        c = self.condition(x)
        z = self.seed(c).reshape(-1, self.seed.out_features // 16, 4, 4)
        e0 = self.enc0(z, c)                         # 4x4
        e1 = self.enc1(self.down1(e0), c)            # 2x2
        m = self.mid(self.down2(e1), c)              # 1x1
        d1 = self.dec1(torch.cat([self.up1(m), e1], 1), c)  # 2x2
        d2 = self.dec2(torch.cat([self.up2(d1), e0,
                                  F.interpolate(e1, size=(4,4), mode="nearest")], 1), c)  # 4x4
        d3 = self.dec3(torch.cat([self.up3(d2),
                                  F.interpolate(e0, size=(8,8), mode="nearest"),
                                  F.interpolate(e1, size=(8,8), mode="nearest")], 1), c)  # intended 8x8
        # Upsample to 32x32; conditioning remains the only input signal.
        h = F.interpolate(d3, size=(32, 32), mode="bilinear", align_corners=False)
        return self.out(h)


def build_decoder(kind: str, input_dim: int) -> nn.Module:
    if kind == "residual_mlp":
        return ResidualMLPDecoder(input_dim)
    if kind == "conv":
        return ConvDecoder(input_dim)
    if kind == "observation_unet":
        return ObservationUNetDecoder(input_dim)
    raise ValueError("architecture must be residual_mlp, conv, or observation_unet")


def validate_channel_bundle(channel: Mapping, name: str) -> None:
    required = {f"{s}_{k}" for s in ("train", "val", "test")
                for k in ("obs", "images", "ids")}
    missing = required - set(channel)
    if missing:
        raise ValueError(f"{name}: missing fields {sorted(missing)}")
    ids_by_split = {}
    dims = set()
    for split in ("train", "val", "test"):
        obs = torch.as_tensor(channel[f"{split}_obs"])
        img = torch.as_tensor(channel[f"{split}_images"])
        ids = np.asarray(channel[f"{split}_ids"]).astype(str)
        if obs.ndim != 2 or len(obs) == 0:
            raise ValueError(f"{name}.{split}_obs must be nonempty [N,D]")
        if img.ndim != 4 or tuple(img.shape[1:]) != (3, 32, 32):
            raise ValueError(f"{name}.{split}_images must be [N,3,32,32]")
        if len(obs) != len(img) or len(ids) != len(img):
            raise ValueError(f"{name}.{split}: observation/image/ID count mismatch")
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{name}.{split}: duplicate IDs")
        if not torch.isfinite(obs.float()).all():
            raise ValueError(f"{name}.{split}: nonfinite observation")
        if not torch.isfinite(img.float()).all() or img.min().item() < 0 or img.max().item() > 1:
            raise ValueError(f"{name}.{split}: targets must be finite raw RGB in [0,1]")
        dims.add(int(obs.shape[1]))
        ids_by_split[split] = set(ids.tolist())
    if len(dims) != 1:
        raise ValueError(f"{name}: observation dimensions differ across splits")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = ids_by_split[a] & ids_by_split[b]
        if overlap:
            raise ValueError(f"{name}: {a}/{b} ID leakage ({len(overlap)} overlapping IDs)")
    if not all(x.startswith("cifar10_train:") for x in np.asarray(channel["train_ids"]).astype(str)):
        raise ValueError(f"{name}: training IDs must identify the CIFAR-10 train partition")
    if not all(x.startswith("cifar10_train:") for x in np.asarray(channel["val_ids"]).astype(str)):
        raise ValueError(f"{name}: validation IDs must come from the CIFAR-10 train partition")
    test_ids = np.asarray(channel["test_ids"]).astype(str)
    if not all(x.startswith("cifar10_test:") for x in test_ids):
        raise ValueError(f"{name}: test IDs must identify the official CIFAR-10 test partition")
    if len(test_ids) != 10000:
        raise ValueError(f"{name}: official test partition must contain exactly 10000 images")


def validate_r3_bundle(bundle: dict) -> dict:
    if not isinstance(bundle, dict) or set(bundle) != {"schema", "channels", "provenance"}:
        raise ValueError("bundle top-level keys must be exactly schema, channels, provenance")
    if bundle.get("schema") != EXPECTED_SCHEMA:
        raise ValueError(f"unexpected bundle schema: {bundle.get('schema')!r}")
    channels, prov = bundle.get("channels"), bundle.get("provenance")
    if not isinstance(channels, dict) or not set(R3_CHANNELS).issubset(channels):
        raise ValueError(f"bundle channels must include all R3 channels {list(R3_CHANNELS)}")
    if not isinstance(prov, dict):
        raise ValueError("bundle provenance must be a mapping")
    missing = REQUIRED_PROVENANCE - set(prov)
    if missing:
        raise ValueError(f"missing provenance fields: {sorted(missing)}")
    if prov.get("operator") != EXPECTED_OPERATOR:
        raise ValueError("fixed operator parameters do not match the audited R2 specification")
    if prov.get("metric_target_range") != "raw_rgb_[0,1]":
        raise ValueError("metric targets must be raw RGB [0,1]")
    if prov.get("adapter_transform") != "h = b*tanh(h/(b*T)); b=1.0; T=2.0":
        raise ValueError("adapter transform/bound/temperature provenance mismatch")
    semantics = prov.get("channel_semantics")
    if not isinstance(semantics, dict) or not set(R3_CHANNELS).issubset(semantics):
        raise ValueError("channel semantics must explicitly describe all R3 channels")
    expected_terms = {
        "v4_public": ("centered", "mod 17"),
        "v5_public": ("public", "release"),
        "v5_compromised": ("unmask",),
    }
    for name, terms in expected_terms.items():
        desc = semantics.get(name)
        if not isinstance(desc, str) or any(term.lower() not in desc.lower() for term in terms):
            raise ValueError(f"{name}: channel semantics do not match audited meaning")
    leakage = prov.get("leakage_audit", {})
    for key in ("attacker_observations_include_labels", "attacker_observations_include_raw_images",
                "attacker_observations_include_masks", "attacker_observations_include_noise_samples"):
        if leakage.get(key) is not False:
            raise ValueError(f"leakage audit must explicitly set {key}=false")
    if leakage.get("mask_retained_only_inside_session") is not True:
        raise ValueError("provenance must confirm mask retained only inside session")
    ref = channels[R3_CHANNELS[0]]
    for name in R3_CHANNELS:
        validate_channel_bundle(channels[name], name)
        for split in ("train", "val", "test"):
            if not np.array_equal(np.asarray(channels[name][f"{split}_ids"]).astype(str),
                                  np.asarray(ref[f"{split}_ids"]).astype(str)):
                raise ValueError(f"{name}.{split}: stable IDs do not align with v4_public")
            if not torch.equal(torch.as_tensor(channels[name][f"{split}_images"]),
                               torch.as_tensor(ref[f"{split}_images"])):
                raise ValueError(f"{name}.{split}: target images differ from v4_public")
            if torch.as_tensor(channels[name][f"{split}_obs"]).shape[0] != \
               torch.as_tensor(ref[f"{split}_obs"]).shape[0]:
                raise ValueError(f"{name}.{split}: observation counts differ")
    return prov


BOOTSTRAP_METRICS = {
    "mse": "higher_is_harder", "psnr_db": "lower_is_harder",
    "ssim": "lower_is_harder", "lpips_alex": "higher_is_harder",
}


def paired_bootstrap_summary(image_ids_v4, image_ids_v5, metric_v4, metric_v5,
                             *, seed: int, replicates: int = 5000,
                             metric_name: str) -> dict:
    """Paired image-level percentile bootstrap for V5-public minus V4-public."""
    if metric_name not in BOOTSTRAP_METRICS:
        raise ValueError(f"unsupported paired metric: {metric_name}")
    ids4, ids5 = np.asarray(image_ids_v4).astype(str), np.asarray(image_ids_v5).astype(str)
    if ids4.ndim != 1 or ids5.ndim != 1 or len(ids4) != len(ids5) or len(ids4) == 0:
        raise ValueError("paired image IDs must have equal nonempty one-dimensional lengths")
    if len(np.unique(ids4)) != len(ids4) or len(np.unique(ids5)) != len(ids5):
        raise ValueError("duplicate test-image IDs are not permitted")
    if not np.array_equal(ids4, ids5):
        raise ValueError("test-image IDs must match exactly in original order")
    a, b = np.asarray(metric_v4, dtype=np.float64), np.asarray(metric_v5, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(ids4) or len(b) != len(ids5):
        raise ValueError("metric arrays must be one-dimensional and match image IDs")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired metric arrays must contain only finite values")
    if replicates != 5000:
        raise ValueError("R3 protocol fixes exactly 5000 bootstrap replicates")
    diff = b - a
    rng = np.random.default_rng(int(seed))
    means = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 64):
        count = min(64, replicates - start)
        idx = rng.integers(0, len(diff), size=(count, len(diff)))
        means[start:start+count] = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return {
        "v4_mean": float(a.mean()), "v5_mean": float(b.mean()),
        "mean_difference": float(diff.mean()),
        "std_difference": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        "ci95_lower": float(lo), "ci95_upper": float(hi),
        "n_images": int(len(diff)), "bootstrap_replicates": 5000,
        "bootstrap_seed": int(seed), "interpretation_direction": BOOTSTRAP_METRICS[metric_name],
        "resampling_unit": "paired official test image; identical sampled indices",
        "uncertainty_scope": "conditional on validation-selected attackers; excludes training-seed uncertainty",
    }


def select_seed_by_validation(run_metadata: list[dict]) -> int:
    """Select minimum validation MSE; ties go to the lowest integer seed ID."""
    if not run_metadata:
        raise ValueError("cannot select from an empty candidate list")
    for item in run_metadata:
        if not np.isfinite(float(item["selected_val_mse"])):
            raise ValueError("validation selection scores must be finite")
    return min(range(len(run_metadata)),
               key=lambda i: (float(run_metadata[i]["selected_val_mse"]), int(run_metadata[i]["seed"])))


def train_one(kind: str, train_x: torch.Tensor, train_y: torch.Tensor,
              val_x: torch.Tensor, val_y: torch.Tensor, *, device: str,
              seed: int, epochs: int = 40, batch_size: int = 128,
              learning_rate: float = 1e-3, num_workers: int = 0) -> tuple[nn.Module, dict]:
    if not 1 <= epochs <= 40:
        raise ValueError("R3 epochs must be in [1,40]")
    if batch_size != 128:
        raise ValueError("R3 protocol fixes batch_size=128")
    seed_everything(seed)
    model = build_decoder(kind, int(train_x.shape[1])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(TensorDataset(train_x.float(), train_y.float()),
                        batch_size=batch_size, shuffle=True, drop_last=False,
                        num_workers=num_workers,
                        generator=torch.Generator().manual_seed(seed))
    best_val, best_epoch, best_state = float("inf"), None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(val_x), batch_size):
                xb = val_x[start:start+batch_size].to(device, non_blocking=True).float()
                yb = val_y[start:start+batch_size].to(device, non_blocking=True).float()
                mse = F.mse_loss(model(xb), yb, reduction="sum")
                val_sum += float(mse.item())
                val_n += yb.numel()
        val_mse = val_sum / val_n
        history.append({"epoch": epoch, "train_mse": float(np.mean(losses)),
                        "val_mse": val_mse})
        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("validation-only checkpoint selection produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, {
        "architecture": kind, "seed": int(seed), "epochs_requested": int(epochs),
        "batch_size": int(batch_size), "learning_rate": float(learning_rate),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "selected_epoch": int(best_epoch), "selected_val_mse": float(best_val),
        "selection_metric": "validation MSE only", "history": history,
    }


@torch.inference_mode()
def predict_batched(model: nn.Module, x: torch.Tensor, device: str,
                    batch_size: int = 128) -> torch.Tensor:
    model.eval()
    pieces = []
    for start in range(0, len(x), batch_size):
        pieces.append(model(x[start:start+batch_size].to(device).float()).cpu().clamp(0, 1))
    return torch.cat(pieces, dim=0)


def metric_summary(reference: torch.Tensor, prediction: torch.Tensor,
                   *, device: str, lpips_model=None) -> tuple[dict, dict]:
    """R2-compatible per-image metrics; arrays preserve original test-image order."""
    if reference.shape != prediction.shape:
        raise ValueError("reference and prediction tensors must have identical shapes")
    arrays = {"mse": [], "psnr_db": [], "ssim": []}
    for start in range(0, len(reference), 128):
        ref = reference[start:start+128].to(device).float()
        pred = prediction[start:start+128].to(device).float()
        for k, v in image_metrics(ref, pred).items():
            arrays[k].extend(np.asarray(v, dtype=np.float64).tolist())
    if lpips_model is not None:
        vals = []
        for start in range(0, len(reference), 32):
            ref = reference[start:start+32].to(device).float().mul(2).sub(1)
            pred = prediction[start:start+32].to(device).float().mul(2).sub(1)
            vals.extend(lpips_model(ref, pred).flatten(1).mean(1).detach().cpu().to(torch.float64).tolist())
        arrays["lpips_alex"] = vals
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                   "n_images": len(v)} for k, v in arrays.items()}
    return summary, {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
