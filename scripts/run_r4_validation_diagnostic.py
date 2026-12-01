"""Train/validation-only R4 attacker diagnostics; official test fields are never indexed."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import argparse
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from security_evaluation.reconstruction_r3 import EXPECTED_BUNDLE_SHA256, R3_CHANNELS
from security_evaluation.reconstruction_r4_diagnostics import (
    fit_validation_attacker, pixel_mean_mse, shuffled_observation_control,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mse(model, x: torch.Tensor, y: torch.Tensor, device: str, batch_size: int) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size].to(device).float()
            yb = y[start:start + batch_size].to(device).float()
            total += float((model(xb) - yb).square().sum().item())
            count += yb.numel()
    return total / max(count, 1)


def output_delta(model, x_ref: torch.Tensor, x_alt: torch.Tensor,
                 device: str, batch_size: int) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for start in range(0, len(x_ref), batch_size):
            a = model(x_ref[start:start + batch_size].to(device).float())
            b = model(x_alt[start:start + batch_size].to(device).float())
            total += float((a - b).abs().sum().item())
            count += a.numel()
    return total / max(count, 1)


def repeated_rows(row: torch.Tensor, n: int) -> torch.Tensor:
    return row.reshape(1, -1).expand(n, -1).clone()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--train-size", type=int, default=512)
    p.add_argument("--val-size", type=int, default=512)
    p.add_argument("--overfit-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--overfit-epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seeds", nargs="+", type=int, default=[20261027])
    p.add_argument("--device", default="cuda")
    p.add_argument("--conditions", nargs="+", choices=R3_CHANNELS,
                   default=["v4_public", "v5_public"])
    p.add_argument("--architectures", nargs="+",
                   choices=("observation_unet", "fullres_film"),
                   default=["observation_unet", "fullres_film"])
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing silent CPU fallback")
    if min(a.train_size, a.val_size, a.overfit_size, a.batch_size) < 2:
        raise ValueError("sample sizes and batch size must be at least 2")
    if not a.seeds or len(set(a.seeds)) != len(a.seeds):
        raise ValueError("seeds must be nonempty and unique")
    if a.epochs < 1 or a.epochs > 200 or a.overfit_epochs < 1 or a.overfit_epochs > 200:
        raise ValueError("epochs and overfit-epochs must be in [1,200]")
    if a.learning_rate <= 0:
        raise ValueError("learning-rate must be positive")

    bundle_path = Path(a.bundle).resolve()
    digest = sha256(bundle_path)
    if digest.lower() != EXPECTED_BUNDLE_SHA256.lower():
        raise RuntimeError(f"frozen R2 bundle hash mismatch: {digest}")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    # Do not index test_obs, test_images, or test_ids anywhere in this runner.
    reference = bundle["channels"]["v4_public"]
    for split in ("train", "val"):
        if f"{split}_obs" not in reference or f"{split}_images" not in reference:
            raise ValueError(f"bundle is missing {split} fields")
    output = Path(a.output_dir) if a.output_dir else (
        ROOT / "results_r4" /
        ("attacker_suite_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    output = output.resolve()
    root = (ROOT / "results_r4").resolve()
    if output == root or root not in output.parents:
        raise RuntimeError(f"output must be a fresh child of {root}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "schema": "mlpo-r4-validation-attacker-suite-v2",
        "status": "RUNNING",
        "bundle_sha256": digest,
        "code_revision": "record git rev-parse HEAD separately at execution",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": a.device,
        "official_test_fields_indexed": False,
        "official_test_metrics_evaluated": False,
        "model_selection": "validation MSE only except explicitly labeled tiny-subset overfit diagnostic",
        "configuration": vars(a).copy(),
        "results": {},
        "interpretation_notes": [
            "Parameter count alone is not evidence that a decoder is strong.",
            "Observation dependence is measured by changing validation observations while holding target images fixed.",
            "The constant-zero and train-mean observation controls are trained with no image-specific observation signal.",
            "The tiny-subset diagnostic deliberately scores the same small subset used for fitting and is not a generalization estimate.",
            "Only train_obs/train_images and val_obs/val_images are indexed; official test fields are not accessed.",
        ],
    }

    for condition in a.conditions:
        channel = bundle["channels"][condition]
        n_train = min(a.train_size, len(channel["train_obs"]))
        n_val = min(a.val_size, len(channel["val_obs"]))
        for seed in a.seeds:
            generator = torch.Generator().manual_seed(seed)
            train_idx = torch.randperm(len(channel["train_obs"]), generator=generator)[:n_train]
            val_idx = torch.randperm(len(channel["val_obs"]), generator=generator)[:n_val]
            tx = torch.as_tensor(channel["train_obs"])[train_idx].float()
            ty = torch.as_tensor(channel["train_images"])[train_idx].float()
            vx = torch.as_tensor(channel["val_obs"])[val_idx].float()
            vy = torch.as_tensor(channel["val_images"])[val_idx].float()
            ref_ty = torch.as_tensor(reference["train_images"])[train_idx]
            ref_vy = torch.as_tensor(reference["val_images"])[val_idx]
            if not torch.equal(ty, ref_ty) or not torch.equal(vy, ref_vy):
                raise ValueError(f"{condition}: image targets are not aligned with v4_public")
            key = f"{condition}/seed_{seed}"
            condition_result = {
                "train_examples": len(tx), "validation_examples": len(vx),
                "training_pixel_mean_prior_validation_mse": pixel_mean_mse(ty, vy),
                "architectures": {},
            }
            for arch_i, arch in enumerate(a.architectures):
                arch_seed = seed + 1000 * (R3_CHANNELS.index(condition) + 1) + 100 * arch_i
                shuffled_tx = shuffled_observation_control(tx, seed=arch_seed + 1)
                zero_tx = torch.zeros_like(tx)
                zero_vx = torch.zeros_like(vx)
                mean_x = tx.mean(dim=0)
                mean_tx = repeated_rows(mean_x, len(tx))
                mean_vx = repeated_rows(mean_x, len(vx))
                variants = {}

                paired_meta, paired_model = fit_validation_attacker(
                    tx, ty, vx, vy, architecture=arch, seed=arch_seed,
                    epochs=a.epochs, batch_size=a.batch_size,
                    learning_rate=a.learning_rate, device=a.device, return_model=True)
                variants["paired"] = paired_meta

                shuffled_meta, _ = fit_validation_attacker(
                    shuffled_tx, ty, vx, vy, architecture=arch, seed=arch_seed + 11,
                    epochs=a.epochs, batch_size=a.batch_size,
                    learning_rate=a.learning_rate, device=a.device)
                variants["shuffled_training_observations"] = shuffled_meta

                zero_meta, _ = fit_validation_attacker(
                    zero_tx, ty, zero_vx, vy, architecture=arch, seed=arch_seed + 21,
                    epochs=a.epochs, batch_size=a.batch_size,
                    learning_rate=a.learning_rate, device=a.device)
                variants["constant_zero_observation_model"] = zero_meta

                mean_meta, _ = fit_validation_attacker(
                    mean_tx, ty, mean_vx, vy, architecture=arch, seed=arch_seed + 31,
                    epochs=a.epochs, batch_size=a.batch_size,
                    learning_rate=a.learning_rate, device=a.device)
                variants["training_mean_observation_model"] = mean_meta

                # Observation-dependence test: hold each target fixed and perturb only x.
                perm = torch.randperm(len(vx), generator=torch.Generator().manual_seed(arch_seed + 41))
                if torch.equal(perm, torch.arange(len(vx))):
                    perm = torch.roll(perm, 1)
                shuffled_vx = vx[perm]
                paired_controls = {
                    "paired_validation_mse": mse(paired_model, vx, vy, a.device, a.batch_size),
                    "shuffled_validation_observation_mse": mse(paired_model, shuffled_vx, vy, a.device, a.batch_size),
                    "zero_observation_mse": mse(paired_model, zero_vx, vy, a.device, a.batch_size),
                    "training_mean_observation_mse": mse(paired_model, mean_vx, vy, a.device, a.batch_size),
                    "mean_absolute_output_delta_shuffled_vs_paired": output_delta(
                        paired_model, vx, shuffled_vx, a.device, a.batch_size),
                    "mean_absolute_output_delta_zero_vs_paired": output_delta(
                        paired_model, vx, zero_vx, a.device, a.batch_size),
                    "mean_absolute_output_delta_train_mean_vs_paired": output_delta(
                        paired_model, vx, mean_vx, a.device, a.batch_size),
                }
                variants["paired_model_observation_dependence"] = paired_controls

                n_overfit = min(a.overfit_size, len(tx))
                overfit_x, overfit_y = tx[:n_overfit], ty[:n_overfit]
                overfit_meta, overfit_model = fit_validation_attacker(
                    overfit_x, overfit_y, overfit_x, overfit_y,
                    architecture=arch, seed=arch_seed + 51,
                    epochs=a.overfit_epochs, batch_size=min(a.batch_size, n_overfit),
                    learning_rate=a.learning_rate, device=a.device, return_model=True)
                overfit_meta["n_examples"] = n_overfit
                overfit_meta["same_subset_used_for_fit_and_selection"] = True
                overfit_meta["heldout_validation_mse_after_tiny_subset_fit"] = mse(
                    overfit_model, vx, vy, a.device, a.batch_size)
                variants["tiny_subset_overfit"] = overfit_meta

                condition_result["architectures"][arch] = {
                    "parameter_count": paired_meta["parameter_count"],
                    "variants": variants,
                    "paired_minus_shuffled_validation_mse": (
                        paired_meta["best_validation_mse"] -
                        shuffled_meta["best_validation_mse"]),
                    "paired_validation_mse_lower_than_shuffled": (
                        paired_meta["best_validation_mse"] <
                        shuffled_meta["best_validation_mse"]),
                    "tiny_subset_train_mse_final": overfit_meta["history"][-1]["train_mse"],
                    "tiny_subset_best_mse": overfit_meta["best_validation_mse"],
                    "tiny_subset_heldout_validation_mse": overfit_meta["heldout_validation_mse_after_tiny_subset_fit"],
                }
                del paired_model, overfit_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            report["results"][key] = condition_result
            report["status"] = "PARTIAL"
            (output / "diagnostic_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    report["status"] = "PASS"
    (output / "diagnostic_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "output_dir": str(output),
        "bundle_sha256": digest, "official_test_metrics_evaluated": False,
        "runs": len(report["results"]),
    }, indent=2))


if __name__ == "__main__":
    main()
