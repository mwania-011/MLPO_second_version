"""Frozen-checkpoint CIFAR-10 utility pilot for external feature-protection controls.

No training or checkpoint mutation occurs. Fixed parameters are applied to the official
test split once; this script does not tune on test results. The Gaussian mechanism is
calibrated on clipped MLPO receiver-input vectors, and its DP scope is one release per
image (no repeated-release composition is covered).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlpo_v5.real_model_repeated_release import load_frozen
from security_evaluation.feature_protection_baselines import (
    gaussian_feature_mechanism, inverse_orthogonal_feature_transform,
    orthogonal_feature_transform,
)
from training.data import MEAN, STD


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def new_output_dir(path: Path) -> Path:
    path = path.resolve()
    root = (ROOT / "results_r4").resolve()
    if path == root or root not in path.parents:
        raise RuntimeError(f"output must be a fresh child directory of {root}")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261027)
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--orthogonal-seed", type=int, default=20261028)
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing silent CPU fallback")
    if not (1 <= a.limit <= 10000):
        raise ValueError("limit must be in [1,10000]")
    if a.batch_size < 1 or a.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers nonnegative")
    checkpoint = Path(a.checkpoint).resolve()
    data_root = Path(a.data_root).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    before_hash = sha256_file(checkpoint)
    out = Path(a.output_dir) if a.output_dir else (
        ROOT / "results_r4" / ("privacy_utility_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    out = new_output_dir(out)

    device = torch.device(a.device)
    model, cfg = load_frozen(str(checkpoint), device)
    model.eval()
    clean = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_dataset = datasets.CIFAR10(str(data_root), train=False, download=False, transform=clean)
    if len(test_dataset) != 10000:
        raise RuntimeError("expected the complete official CIFAR-10 test partition")
    test_loader = DataLoader(test_dataset, batch_size=a.batch_size, shuffle=False,
                             num_workers=a.num_workers, pin_memory=device.type == "cuda")

    # Distinct generators make the operator and Gaussian randomness reproducible.
    operator_rng = torch.Generator(device="cpu").manual_seed(a.seed)
    gaussian_rng = torch.Generator(device="cpu").manual_seed(a.seed + 1)
    baseline_logits, gaussian_logits, orthogonal_logits, all_labels = [], [], [], []
    start_time = time.perf_counter()
    seen = 0
    gaussian_meta = None
    orthogonal_meta = None
    with torch.inference_mode():
        for images, labels in test_loader:
            remaining = a.limit - seen
            if remaining <= 0:
                break
            images = images[:remaining].to(device, non_blocking=True)
            labels = labels[:remaining].to(device, non_blocking=True)
            h = model.adapter(model.encoder(images))
            bound = cfg.get("adapter_bound")
            if bound is not None:
                b = float(bound)
                if not (b > 0):
                    raise ValueError("checkpoint adapter_bound must be positive")
                h = b * torch.tanh(h / b)
            receiver_input = model.operator(h, generator=operator_rng)
            base_logits = model.receiver(receiver_input)
            noisy_input, gaussian_meta = gaussian_feature_mechanism(
                receiver_input, clip_norm=a.clip_norm, epsilon=a.epsilon,
                delta=a.delta, generator=gaussian_rng)
            dp_logits = model.receiver(noisy_input)
            rotated, orthogonal_meta = orthogonal_feature_transform(
                receiver_input, seed=a.orthogonal_seed)
            restored = inverse_orthogonal_feature_transform(rotated, seed=a.orthogonal_seed)
            ortho_logits = model.receiver(restored)
            baseline_logits.append(base_logits.detach().cpu())
            gaussian_logits.append(dp_logits.detach().cpu())
            orthogonal_logits.append(ortho_logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
            seen += len(labels)
    labels = torch.cat(all_labels)
    logits_by_method = {
        "v4_frozen_receiver_input": torch.cat(baseline_logits),
        "gaussian_feature_dp_frozen_receiver": torch.cat(gaussian_logits),
        "orthogonal_transform_known_inverse_control": torch.cat(orthogonal_logits),
    }
    rows = []
    for name, logits in logits_by_method.items():
        rows.append({
            "method": name, "n_test_images": int(len(labels)),
            "accuracy": float((logits.argmax(1) == labels).float().mean()),
            "mean_cross_entropy": float(F.cross_entropy(logits, labels).item()),
        })
    base_logits = logits_by_method["v4_frozen_receiver_input"]
    ortho_logits = logits_by_method["orthogonal_transform_known_inverse_control"]
    orthogonal_equivalence = {
        "prediction_disagreements": int((base_logits.argmax(1) != ortho_logits.argmax(1)).sum()),
        "max_absolute_logit_difference": float((base_logits - ortho_logits).abs().max()),
    }
    after_hash = sha256_file(checkpoint)
    if before_hash != after_hash:
        raise RuntimeError("frozen checkpoint hash changed during utility evaluation")
    report = {
        "schema": "mlpo-r4-privacy-utility-pilot-v1", "status": "PASS",
        "checkpoint_sha256_before": before_hash, "checkpoint_sha256_after": after_hash,
        "checkpoint_unchanged": True, "data_root": str(data_root),
        "dataset": "CIFAR-10 official test split", "test_images_evaluated": int(seen),
        "test_labels_used_only_for_final_fixed-configuration_utility_evaluation": True,
        "hyperparameters_tuned_on_test": False, "training_performed": False,
        "seed": a.seed, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "runtime_seconds": float(time.perf_counter() - start_time),
        "configuration": vars(a).copy(),
        "gaussian_mechanism": gaussian_meta, "orthogonal_control": orthogonal_meta,
        "orthogonal_known_inverse_equivalence": orthogonal_equivalence,
        "utility_results": rows,
        "limitations": [
            "This is a fixed-checkpoint utility pilot, not a matched reconstruction-attack comparison.",
            "The Gaussian mechanism's stated guarantee is for one clipped feature release per image; repeated releases require composition accounting.",
            "The Gaussian mechanism is evaluated with the frozen receiver, without retraining or fine-tuning the receiver.",
            "The orthogonal control applies the known inverse before the receiver and is not a privacy defense against an attacker who knows the transform.",
            "The recorded PRNG seeds are for experiment reproducibility; this report does not describe a production randomness/key-management design.",
        ],
    }
    (out / "privacy_utility_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "utility_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": "PASS", "output_dir": str(out),
                      "checkpoint_unchanged": True, "test_images_evaluated": seen,
                      "results": rows}, indent=2))


if __name__ == "__main__":
    main()
