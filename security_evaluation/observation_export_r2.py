"""Audited R2 real-model observation generation.

Observations are derived from frozen checkpoints and the repository's real operator
and keyed-release session. No attacker model is trained here.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision import datasets

from models.mlpo_operator import MLPOOperator
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from mlpo_v5.keyed_release import session_from_hidden_state, sample_v4_noise, center_modular
from security_evaluation.models import file_sha256, load_models
from training.data import MEAN, STD, stratified_indices
from security_evaluation.reconstruction_r2 import CHANNELS, validate_bundle

ADAPTER_TRANSFORM = "h = b*tanh(h/(b*T)); b=1.0; T=2.0"
OPERATOR_SPEC = {"q": 17, "gamma": 4, "sigma": 1.0, "noise_bound": 2,
                 "matrix_seed": 71017, "adapter_temperature": 2.0, "adapter_bound": 1.0}


def adapter_transform(h: torch.Tensor, bound: float = 1.0, temperature: float = 2.0) -> torch.Tensor:
    """Apply the frozen Stage-C adapter bound/temperature transform."""
    if not (bound > 0 and temperature > 0):
        raise ValueError("adapter bound and temperature must be positive")
    return bound * torch.tanh(h / (bound * temperature))


def release_triplet(h: torch.Tensor, operator: MLPOOperator,
                    generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
    """Build paired V4/V5 observations from one state and one fresh noise sample.

    Public channels expose only normalized centered residues. The V5 session's
    mask remains internal; compromised observations are generated through unmask().
    Receiver input is the authorized input recovered from that same release.
    """
    if h.ndim != 1:
        raise ValueError("release_triplet expects one adapter vector")
    session = session_from_hidden_state(h, operator)
    try:
        noise = sample_v4_noise(operator, generator=generator)
        q = int(operator.q)
        t = torch.floor(float(operator.gamma) * h.detach().to("cpu") + 0.5).to(torch.int64)
        state = torch.remainder(t, q)
        A = operator.A.detach().to(device="cpu", dtype=torch.int64)
        projection = torch.remainder(A @ state, q)
        v4_residue = torch.remainder(projection + noise, q)
        v5_public_residue = session.release(noise)
        v5_compromised_residue = session.unmask(v5_public_residue)
        if not torch.equal(v4_residue, v5_compromised_residue):
            raise RuntimeError("V5 session unmasking did not recover the paired V4 noisy residue")
        encode = lambda x: center_modular(x, q).to(torch.float32) / float(q)
        return {
            "v4_public": encode(v4_residue),
            "v5_public": encode(v5_public_residue),
            "v5_compromised": encode(v5_compromised_residue),
            "receiver_input": encode(v5_compromised_residue),
        }
    finally:
        session.close()


def validate_channel_consistency(channels: dict[str, dict]) -> None:
    """Validate all channel bundles and enforce identical IDs/raw targets."""
    if set(channels) != set(CHANNELS):
        raise ValueError(f"Expected exactly channels {list(CHANNELS)}")
    reference = channels[CHANNELS[0]]
    for name in CHANNELS:
        validate_bundle(channels[name], name)
        for split in ("train", "val", "test"):
            if not np.array_equal(channels[name][f"{split}_ids"], reference[f"{split}_ids"]):
                raise ValueError(f"Image IDs differ across channels for {name}.{split}")
            if not torch.equal(torch.as_tensor(channels[name][f"{split}_images"]),
                               torch.as_tensor(reference[f"{split}_images"])):
                raise ValueError(f"Raw RGB targets differ across channels for {name}.{split}")


def _source_revision(repo_root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root,
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _load_raw_cifar(data_root: Path, download: bool):
    if not data_root.exists() and not download:
        raise FileNotFoundError(f"CIFAR-10 root missing: {data_root}; pass --download-data only if permitted.")
    train = datasets.CIFAR10(str(data_root), train=True, download=download, transform=None)
    test = datasets.CIFAR10(str(data_root), train=False, download=download, transform=None)
    return train, test


def _indices(data_root: Path, train_targets: list[int], seed: int,
             split_file: Path | None):
    candidate = split_file or (data_root / "splits" / f"seed_{seed}.json")
    if candidate.is_file():
        import json
        split = json.loads(candidate.read_text(encoding="utf-8"))
        tr, va = list(map(int, split["train_indices"])), list(map(int, split["val_indices"]))
        if int(split.get("seed", seed)) != seed:
            raise ValueError(f"Split file seed differs from requested seed: {candidate}")
        if set(tr) & set(va) or len(set(tr)) != len(tr) or len(set(va)) != len(va):
            raise ValueError("Persisted training/validation indices overlap or contain duplicates")
        if sorted(tr + va) != list(range(len(train_targets))):
            raise ValueError("Persisted split must partition the complete original CIFAR-10 training set")
        return tr, va, str(candidate.resolve())
    tr, va = stratified_indices(train_targets, seed, val_fraction=0.1)
    return tr, va, "deterministic stratified split; training.data.stratified_indices; seed=" + str(seed)


def _normalize(raw_nchw: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, dtype=raw_nchw.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=raw_nchw.dtype).view(1, 3, 1, 1)
    return (raw_nchw - mean) / std


def _raw_tensor(data: np.ndarray, indices: list[int]) -> torch.Tensor:
    arr = torch.as_tensor(np.asarray(data)[indices].copy(), dtype=torch.float32) / 255.0
    return arr.permute(0, 3, 1, 2).contiguous()


def _load_frozen_models(stage_a_path: Path, protected_path: Path, device: torch.device):
    cfg = {"stage_a_checkpoint": str(stage_a_path), "protected_checkpoint": str(protected_path),
           "seed": 20261017, "matrix_seed": 71017, "q": 17, "gamma": 4,
           "sigma": 1.0, "noise_bound": 2, "beta": 1.0,
           "adapter_bound": 1.0, "temperature": 2.0}
    baseline, protected, stage_a, protected_ck, hashes = load_models(cfg, device)
    pcfg = protected_ck.get("config", {})
    if abs(float(pcfg.get("adapter_bound", 1.0)) - 1.0) > 1e-9:
        raise RuntimeError("Protected checkpoint adapter_bound is not the R2 bound b=1.0")
    if abs(float(pcfg.get("adapter_tanh_temperature", 2.0)) - 2.0) > 1e-9:
        raise RuntimeError("Protected checkpoint adapter temperature is not T=2.0")
    baseline_encoder = encoder_from_classifier(make_resnet18()).to(device)
    enc_state = {k: v for k, v in stage_a["model"].items() if not k.startswith("fc.")}
    baseline_encoder.load_state_dict(enc_state, strict=True)
    baseline_encoder.eval()
    baseline.eval()
    protected.eval()
    return baseline_encoder, protected, hashes


@torch.inference_mode()
def export_observations(*, data_root: str | Path, stage_a_checkpoint: str | Path,
                        protected_checkpoint: str | Path, output: str | Path,
                        repo_root: str | Path, batch_size: int = 128,
                        seed: int = 20261017, split_file: str | Path | None = None,
                        download_data: bool = False, device: str = "cuda") -> dict[str, Any]:
    """Generate a versioned, provenance-complete bundle; output must not exist."""
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no CPU fallback is permitted by R2 policy")
    dev = torch.device(device)
    data_root = Path(data_root)
    stage_a_checkpoint, protected_checkpoint = Path(stage_a_checkpoint), Path(protected_checkpoint)
    before = {"stage_a_checkpoint_sha256": file_sha256(stage_a_checkpoint),
              "protected_checkpoint_sha256": file_sha256(protected_checkpoint)}
    baseline_encoder, protected, loaded_hashes = _load_frozen_models(stage_a_checkpoint, protected_checkpoint, dev)
    if before != loaded_hashes:
        raise RuntimeError("Checkpoint hash changed or disagreed during model loading")
    train_ds, test_ds = _load_raw_cifar(data_root, download_data)
    tr, va, split_provenance = _indices(data_root, train_ds.targets, seed,
                                        Path(split_file) if split_file else None)
    test_idx = list(range(len(test_ds)))
    splits = {"train": (train_ds.data, tr, "train"), "val": (train_ds.data, va, "train"),
              "test": (test_ds.data, test_idx, "test")}
    channels = {name: {} for name in CHANNELS}
    noise_gen = torch.Generator(device="cpu").manual_seed(seed + 1907)

    for split_name, (raw_data, indices, partition) in splits.items():
        observations = {name: [] for name in CHANNELS}
        raw_targets, ids = [], []
        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start:start + batch_size]
            raw = _raw_tensor(raw_data, batch_ids)
            model_input = _normalize(raw).to(dev)
            observations["unprotected"].append(baseline_encoder(model_input).float().cpu())
            h = protected.adapter(protected.encoder(model_input))
            h = adapter_transform(h, float(getattr(protected, "adapter_bound", 1.0)),
                                  float(getattr(protected, "adapter_tanh_temperature", 2.0)))
            triplets = [release_triplet(one.detach(), protected.operator, noise_gen) for one in h]
            for name in ("v4_public", "v5_public", "v5_compromised"):
                observations[name].append(torch.stack([x[name] for x in triplets]))
            receiver_input = torch.stack([x["receiver_input"] for x in triplets]).to(dev)
            observations["receiver_logits"].append(protected.receiver(receiver_input).float().cpu())
            raw_targets.append(raw.cpu())
            prefix = "cifar10_train" if partition == "train" else "cifar10_test"
            ids.extend([f"{prefix}:{i}" for i in batch_ids])
        targets = torch.cat(raw_targets, dim=0).contiguous()
        for name in CHANNELS:
            channels[name][f"{split_name}_obs"] = torch.cat(observations[name], dim=0).contiguous()
            channels[name][f"{split_name}_images"] = targets.clone()
            channels[name][f"{split_name}_ids"] = np.asarray(ids, dtype=str)

    validate_channel_consistency(channels)
    after = {"stage_a_checkpoint_sha256": file_sha256(stage_a_checkpoint),
             "protected_checkpoint_sha256": file_sha256(protected_checkpoint)}
    if before != after:
        raise RuntimeError("Frozen checkpoint SHA-256 changed during export; refusing to save bundle")
    provenance = {
        **before, "operator": dict(OPERATOR_SPEC), "adapter_transform": ADAPTER_TRANSFORM,
        "model_input_normalization": {"type": "channelwise standardization", "mean": list(MEAN),
                                      "std": list(STD), "applied_to": "model inputs only"},
        "metric_target_range": "raw_rgb_[0,1]",
        "noise_policy": {"distribution": "MLPOOperator.noise_values/noise_probs",
                         "fresh_per_image": True, "paired_v4_v5_noise": True,
                         "generator": "CPU torch.Generator", "seed": seed + 1907},
        "source_revision": _source_revision(Path(repo_root)),
        "channel_semantics": {
            "unprotected": "512-D frozen Stage-A encoder features from normalized CIFAR-10 RGB inputs",
            "v4_public": "centered (A*s+e) mod 17, scaled by 1/17; authentic frozen operator quantizer/noise law",
            "v5_public": "centered (A*s+K+e) mod 17, scaled by 1/17; public residues only from StateMaskSession.release",
            "v5_compromised": "centered unmask(public_release) mod 17, scaled by 1/17; generated only via StateMaskSession.unmask",
            "receiver_logits": "10-D logits from frozen Stage-C Receiver on centered unmasked noisy residues / 17"},
        "split_policy": {"training": "original CIFAR-10 train partition",
                         "validation": "held-out subset of original CIFAR-10 train partition",
                         "test": "official CIFAR-10 test partition", "split_source": split_provenance,
                         "seed": seed, "counts": {k: len(v[1]) for k, v in splits.items()}},
        "leakage_audit": {"attacker_observations_include_labels": False, "attacker_observations_include_raw_images": False,
                          "attacker_observations_include_masks": False, "attacker_observations_include_noise_samples": False,
                          "mask_retained_only_inside_session": True},
        "schema": "mlpo-reconstruction-r2-observation-bundle-v1"}
    bundle = {"schema": "mlpo-reconstruction-r2-observation-bundle-v1",
              "channels": channels, "provenance": provenance}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    try:
        torch.save(bundle, tmp)
        tmp.replace(out)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return {"output": str(out.resolve()), "provenance": provenance,
            "counts": provenance["split_policy"]["counts"], "bundle_sha256": file_sha256(out)}
