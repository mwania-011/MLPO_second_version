"""Unified five-method frozen-checkpoint evaluation.

Run from the MLPO-v5-GitHub repository root using
    python -m scripts.run_unified_five_method_evaluation_v1 --help

Reuses the repository's existing reconstruction/latency implementation and
strictly loads the stabilized MLPO checkpoint from an explicit override.
Does not train or modify any classifier checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch

METHODS = (
    "unprotected", "gaussian_perturbation", "learned_feature_obfuscation",
    "quantization_only", "mlpo",
)
EXPECTED_SPLIT = "5948d697f8c118c3f6bb66eb5fb289d9613dc387e17beb177d09cf8d8258166c"
EXPECTED_MLPO = "20d805f76a58b34a27aab307e99688f34aa6f5917e8b684402c09c92f3c0f2be"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint-root", default="results_matched_table_i_classification_v2")
    p.add_argument("--mlpo-checkpoint", default="results_mlpo_stabilized_finetuning_v1/cifar10/mlpo/seed_20261017/best.pt")
    p.add_argument("--output-root", default="results_unified_five_method_v1")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--attacker-seeds", nargs="+", type=int, default=[42017, 42018, 42019])
    p.add_argument("--attacker-epochs", type=int, default=40)
    p.add_argument("--attacker-lr", type=float, default=0.001)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--train-images", type=int, default=0)
    p.add_argument("--val-images", type=int, default=0)
    p.add_argument("--test-images", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--timing-repeats", type=int, default=50)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dry-run", action="store_true", help="Verify checkpoints and imports without training attackers")
    a = p.parse_args()
    if not a.attacker_seeds or len(set(a.attacker_seeds)) != len(a.attacker_seeds):
        p.error("Attacker seeds must be nonempty and unique")
    if min(a.attacker_epochs, a.batch_size, a.timing_repeats) < 1:
        p.error("Epochs, batch size and timing repeats must be positive")
    if min(a.train_images, a.val_images, a.test_images) < 0:
        p.error("Image limits must be >= 0")
    return a


def main():
    a = parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    try:
        from scripts import evaluate_reconstruction_overhead_v1 as original
        from scripts.run_matched_five_methods_v2 import evaluate as classify
    except Exception as exc:
        raise RuntimeError("Unable to import the original project evaluation modules; run from repository root") from exc

    base = Path(a.checkpoint_root)
    paths = {m: base / "cifar10" / m / f"seed_{a.seed}" / "best.pt" for m in METHODS}
    paths["mlpo"] = Path(a.mlpo_checkpoint)
    manifest = {}
    for m, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {m} checkpoint: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        for key, expected in (("method", m), ("dataset", "cifar10"), ("seed", a.seed),
                              ("split_index_sha256", EXPECTED_SPLIT)):
            if ckpt.get(key) != expected:
                raise RuntimeError(f"{m}: {key} mismatch: {ckpt.get(key)!r} != {expected!r}")
        sha = digest(path)
        if m == "mlpo" and sha != EXPECTED_MLPO:
            raise RuntimeError(f"MLPO checkpoint hash mismatch: {sha}")
        manifest[m] = {"path": str(path), "sha256": sha, "epoch": ckpt.get("epoch"),
                       "stored_validation": ckpt.get("validation"),
                       "initialization": ckpt.get("initialization")}

    # The existing module must implement the exact public observation pathway.
    for name in ("FrozenObservation", "load_frozen", "loaders", "main"):
        if not hasattr(original, name):
            raise RuntimeError(f"Original evaluation module lacks {name}")
    output = Path(a.output_root)
    run_dir = output / f"unified_seed_{a.seed}"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")
    if a.dry_run:
        print(json.dumps({"status": "PREFLIGHT_PASS", "checkpoints": manifest,
                          "output_if_executed": str(run_dir)}, indent=2, default=str))
        return

    # Validate the live loader's split before any evaluation or attacker training.
    original.seed_all(a.seed)
    train, val, test, split = original.loaders("cifar10", a.data_root, a.seed,
                                               a.batch_size, workers=0, download=False)
    if split.get("split_index_sha256") != EXPECTED_SPLIT:
        raise RuntimeError("Runtime dataset split does not match the five checkpoints")
    if test is None or len(val.dataset) != 5000:
        raise RuntimeError("Expected 5,000-image validation and an official test loader")

    device = torch.device(a.device)
    frozen = {}
    models = {}
    for method in METHODS:
        ckpt = torch.load(paths[method], map_location="cpu", weights_only=True)
        model = original.MatchedModel(method)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        frozen[method] = original.FrozenObservation(model, method, device)
        models[method] = model

    # Classification is independently recomputed on the same validation loader.
    classification = {}
    for method in METHODS:
        result = classify(models[method], val, device, a.seed)
        classification[method] = result
        print(f"VALIDATION {method}: {result['accuracy_pct']:.4f}%", flush=True)

    # Pre-create only the parent run directory; original.main refuses to overwrite
    # each attacker-seed output subdirectory, preserving interrupted-run artifacts.
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "checkpoint_manifest.json", {
        "checkpoints": manifest, "split": split, "attacker_seeds": a.attacker_seeds,
        "notes": ["All classifiers frozen; MLPO has a different fine-tuning history",
                  "Reconstruction scores use the official test set, not validation",
                  "Stochastic accuracy is one seeded realization unless separately repeated",
                  "Existing FrozenObservation defines the public attacker observation"],
    })
    write_json(run_dir / "classification_metrics.json", classification)

    # Patch only the checkpoint locator; reuse original main and all observation,
    # decoder, timing, and scoring logic unmodified.
    original_load_frozen = original.load_frozen
    def load_frozen_override(method, root, seed, device):
        if method != "mlpo":
            return original_load_frozen(method, root, seed, device)
        path = paths["mlpo"]
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = original.MatchedModel("mlpo")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return original.FrozenObservation(model, "mlpo", device), {
            "path": str(path), "sha256": manifest["mlpo"]["sha256"],
            "epoch": ckpt.get("epoch"), "split_index_sha256": ckpt.get("split_index_sha256"),
            "validation": ckpt.get("validation"),
        }
    original.load_frozen = load_frozen_override
    prior_argv = sys.argv
    runs = {}
    try:
        for attacker_seed in a.attacker_seeds:
            subdir = run_dir / f"attacker_seed_{attacker_seed}"
            sys.argv = ["evaluate_reconstruction_overhead_v1.py",
                        "--data-root", a.data_root, "--checkpoint-root", str(base),
                        "--output-root", str(subdir), "--seed", str(a.seed),
                        "--attacker-seed", str(attacker_seed), "--attacker-epochs", str(a.attacker_epochs),
                        "--attacker-lr", str(a.attacker_lr), "--hidden", str(a.hidden),
                        "--batch-size", str(a.batch_size), "--train-images", str(a.train_images),
                        "--val-images", str(a.val_images), "--test-images", str(a.test_images),
                        "--warmup", str(a.warmup), "--timing-repeats", str(a.timing_repeats),
                        "--device", a.device, "--methods", *METHODS]
            print(f"=== ATTACKER SEED {attacker_seed} ===", flush=True)
            original.main()
            with (subdir / "measured_results.json").open(encoding="utf-8") as f:
                rows = json.load(f)
            if {r["method"] for r in rows} != set(METHODS):
                raise RuntimeError(f"Incomplete results for attacker seed {attacker_seed}")
            runs[str(attacker_seed)] = rows
    finally:
        sys.argv = prior_argv
        original.load_frozen = original_load_frozen

    aggregated = {}
    for method in METHODS:
        entries = [next(r for r in rows if r["method"] == method) for rows in runs.values()]
        def summary(key):
            values = [float(e[key]) for e in entries]
            return {"mean": statistics.mean(values),
                    "sd": statistics.stdev(values) if len(values) > 1 else None,
                    "values": values}
        aggregated[method] = {
            "validation_accuracy_pct": classification[method]["accuracy_pct"],
            "test_reconstruction_mse": summary("mse"),
            "test_reconstruction_psnr_db": summary("mean_per_image_psnr_db"),
            "test_reconstruction_ssim": summary("mean_per_image_ssim"),
            "median_latency_ms": {"mean": statistics.mean(e["latency"]["median_ms"] for e in entries),
                                  "values": [e["latency"]["median_ms"] for e in entries]},
            "latency_overhead_x": summary("latency_overhead_x"),
            "classifier_sha256": manifest[method]["sha256"],
        }
    write_json(run_dir / "unified_results.json", aggregated)
    with (run_dir / "ieee_table_i.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Validation Accuracy (%)", "Test Reconstruction MSE",
                         "Test PSNR (dB)", "Test SSIM", "Median latency (ms)", "Overhead (x)"])
        for method in METHODS:
            row = aggregated[method]
            writer.writerow([method, row["validation_accuracy_pct"],
                             row["test_reconstruction_mse"]["mean"],
                             row["test_reconstruction_psnr_db"]["mean"],
                             row["test_reconstruction_ssim"]["mean"],
                             row["median_latency_ms"]["mean"],
                             row["latency_overhead_x"]["mean"]])
    print(f"COMPLETE: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
