"""Matched-budget reconstruction comparison for a Gaussian feature-privacy baseline.

Training and validation use only the frozen bundle's train/validation partitions.
Official test observations/targets are first indexed after both attackers are trained
and their validation-MSE-selected checkpoints are finalized. This is an exploratory
pilot, not a confirmatory result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_reconstruction_r3 import load_lpips
from security_evaluation.reconstruction_r3 import (
    EXPECTED_BUNDLE_SHA256, metric_summary, predict_batched, train_one,
)
from security_evaluation.feature_protection_baselines import gaussian_feature_mechanism


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fresh_output(path: Path) -> Path:
    path = path.resolve()
    root = (ROOT / "results_r4").resolve()
    if path == root or root not in path.parents:
        raise RuntimeError(f"output must be a fresh child of {root}")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def validate_train_validation(channel: dict) -> None:
    for split in ("train", "val"):
        x = torch.as_tensor(channel[f"{split}_obs"])
        y = torch.as_tensor(channel[f"{split}_images"])
        ids = np.asarray(channel[f"{split}_ids"]).astype(str)
        if x.ndim != 2 or y.shape != (len(x), 3, 32, 32) or len(ids) != len(x):
            raise ValueError(f"invalid {split} observations, targets, or IDs")
        if not torch.isfinite(x.float()).all() or not torch.isfinite(y.float()).all():
            raise ValueError(f"nonfinite {split} data")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError(f"duplicate {split} IDs")
    tr_ids = set(np.asarray(channel["train_ids"]).astype(str).tolist())
    va_ids = set(np.asarray(channel["val_ids"]).astype(str).tolist())
    if tr_ids & va_ids:
        raise ValueError("train/validation image IDs overlap")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261027)
    p.add_argument("--train-size", type=int, default=512)
    p.add_argument("--val-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--architecture", choices=("residual_mlp", "conv", "observation_unet"),
                   default="observation_unet")
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    if a.epochs < 1 or a.epochs > 10:
        raise ValueError("pilot epochs must be in [1,10]")
    if a.batch_size != 128:
        raise ValueError("R3-compatible attacker training fixes batch size at 128")
    if min(a.train_size, a.val_size) < 2:
        raise ValueError("train-size and val-size must be at least 2")
    bundle_path = Path(a.bundle).resolve()
    digest = sha256_file(bundle_path)
    if digest.lower() != EXPECTED_BUNDLE_SHA256.lower():
        raise RuntimeError(f"frozen observation bundle SHA-256 mismatch: {digest}")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    channel = bundle["channels"]["v4_public"]
    validate_train_validation(channel)

    gt = torch.Generator().manual_seed(a.seed)
    train_n = min(a.train_size, len(channel["train_obs"]))
    val_n = min(a.val_size, len(channel["val_obs"]))
    train_idx = torch.randperm(len(channel["train_obs"]), generator=gt)[:train_n]
    val_idx = torch.randperm(len(channel["val_obs"]), generator=gt)[:val_n]
    train_x = torch.as_tensor(channel["train_obs"])[train_idx].float()
    train_y = torch.as_tensor(channel["train_images"])[train_idx].float()
    val_x = torch.as_tensor(channel["val_obs"])[val_idx].float()
    val_y = torch.as_tensor(channel["val_images"])[val_idx].float()

    dp_train, dp_meta = gaussian_feature_mechanism(
        train_x, clip_norm=a.clip_norm, epsilon=a.epsilon, delta=a.delta,
        generator=torch.Generator(device="cpu").manual_seed(a.seed + 101))
    dp_val, _ = gaussian_feature_mechanism(
        val_x, clip_norm=a.clip_norm, epsilon=a.epsilon, delta=a.delta,
        generator=torch.Generator(device="cpu").manual_seed(a.seed + 102))

    out = Path(a.output_dir) if a.output_dir else (
        ROOT / "results_r4" / ("external_baselines_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    out = fresh_output(out)
    start_time = time.perf_counter()
    common = dict(device=a.device, seed=a.seed, epochs=a.epochs, batch_size=a.batch_size,
                  learning_rate=a.learning_rate)
    # Both attackers have the same architecture, seed, sample counts, epoch budget,
    # optimizer, learning rate, and validation-only model-selection criterion.
    v4_model, v4_meta = train_one(
        a.architecture, train_x, train_y, val_x, val_y, **common)
    dp_model, dp_attack_meta = train_one(
        a.architecture, dp_train, train_y, dp_val, val_y, **common)
    # Only now are official test observations and targets indexed.
    test_x = torch.as_tensor(channel["test_obs"]).float()
    test_y = torch.as_tensor(channel["test_images"]).float()
    test_ids = np.asarray(channel["test_ids"]).astype(str)
    if len(test_x) != 10000 or len(test_y) != 10000 or len(np.unique(test_ids)) != 10000:
        raise ValueError("expected 10,000 unique official CIFAR-10 test IDs")
    dp_test, _ = gaussian_feature_mechanism(
        test_x, clip_norm=a.clip_norm, epsilon=a.epsilon, delta=a.delta,
        generator=torch.Generator(device="cpu").manual_seed(a.seed + 103))
    v4_prediction = predict_batched(v4_model, test_x, a.device)
    dp_prediction = predict_batched(dp_model, dp_test, a.device)
    lpips_model = load_lpips().to(a.device).eval()
    v4_metrics, v4_per_image = metric_summary(test_y, v4_prediction, device=a.device, lpips_model=lpips_model)
    dp_metrics, dp_per_image = metric_summary(test_y, dp_prediction, device=a.device, lpips_model=lpips_model)
    prior = torch.as_tensor(channel["train_images"]).float().mean(dim=0, keepdim=True).expand_as(test_y).clamp(0, 1)
    prior_metrics, prior_per_image = metric_summary(test_y, prior, device=a.device, lpips_model=lpips_model)

    methods = {
        "v4_public_features": (v4_metrics, v4_per_image, v4_meta),
        "gaussian_feature_dp": (dp_metrics, dp_per_image, dp_attack_meta),
        "training_pixel_mean_prior": (prior_metrics, prior_per_image, None),
    }
    summary = []
    image_rows = []
    for method, (metrics, per_image, metadata) in methods.items():
        row = {"method": method, "architecture": a.architecture,
               "selected_epoch": metadata["selected_epoch"] if metadata else None,
               "selected_validation_mse": metadata["selected_val_mse"] if metadata else None}
        for metric, values in metrics.items():
            row[f"{metric}_mean"] = values["mean"]
            row[f"{metric}_std_image_level"] = values["std"]
        summary.append(row)
        for i, image_id in enumerate(test_ids):
            for metric, values in per_image.items():
                image_rows.append({"image_id": image_id, "method": method,
                                   "metric": metric, "value": float(values[i])})

    report = {
        "schema": "mlpo-r4-gaussian-reconstruction-pilot-v1", "status": "PASS",
        "bundle_sha256": digest, "device": a.device,
        "official_test_images_evaluated": 10000,
        "official_test_access_after_validation_selection": True,
        "selection_rule": "minimum validation MSE",
        "same_attacker_budget": {
            "architecture": a.architecture, "seed": a.seed, "epochs": a.epochs,
            "batch_size": a.batch_size, "learning_rate": a.learning_rate,
            "train_examples": int(train_n), "validation_examples": int(val_n),
            "optimizer": "Adam", "test_set_used_for_selection": False,
        },
        "gaussian_baseline": dp_meta,
        "v4_attacker": v4_meta, "gaussian_attacker": dp_attack_meta,
        "test_metrics": {k: v[0] for k, v in methods.items()},
        "runtime_seconds": float(time.perf_counter() - start_time),
        "limitations": [
            "Exploratory pilot with a limited attacker-training budget, not confirmatory evidence.",
            "The Gaussian guarantee is for a clipped feature-vector release per image; repeated releases require composition accounting.",
            "The DP attacker is trained on independently perturbed train features and selected on independently perturbed validation features.",
            "No downstream classification utility is measured in this script; use the separate fixed-checkpoint utility pilot.",
            "No claims are made about V5 public-channel privacy from this baseline alone.",
        ],
    }
    (out / "baseline_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "baseline_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    with (out / "per_image_metrics_long.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(image_rows)
    print(json.dumps({"status": "PASS", "output_dir": str(out),
                      "official_test_images_evaluated": 10000,
                      "selected_epochs": {"v4": v4_meta["selected_epoch"],
                                          "gaussian": dp_attack_meta["selected_epoch"]},
                      "test_metrics": report["test_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
