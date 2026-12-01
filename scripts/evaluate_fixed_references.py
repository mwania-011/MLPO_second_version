"""Read-only fixed-checkpoint reference and exploratory post-hoc control evaluation.

The post-hoc controls are not independently trained baselines or MLPO.
Official test data must not be used to tune transform parameters.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from scripts.verified_recovery.verified_core import ClassificationModel, loaders


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_fixed(model, loader, device, transform):
    model.eval()
    correct = total = 0
    loss_sum = elapsed = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            features = model.encoder(images)
            if transform == "gaussian_sigma_0p1":
                features = features + 0.1 * torch.randn_like(features)
            elif transform == "quantization_step_0p25":
                features = torch.round(features * 4.0) / 4.0
            elif transform != "unprotected":
                raise ValueError(transform)
            logits = model.classifier(features)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - start
            correct += (logits.argmax(1) == labels).sum().item()
            loss_sum += torch.nn.functional.cross_entropy(
                logits, labels, reduction="sum"
            ).item()
            total += labels.numel()
    return {
        "accuracy_pct": 100.0 * correct / total,
        "cross_entropy": loss_sum / total,
        "evaluated_images": total,
        "forward_seconds": elapsed,
        "images_per_second": total / elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--reference-root", default="results_verified_v2/classification_50epoch_v1/classification")
    parser.add_argument("--output-root", default="results_fixed_reference_evaluation_v1")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dataset", choices=("cifar10", "svhn"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    base = Path(args.reference_root) / args.dataset / "resnet18" / "unprotected" / f"seed_{args.seed}"
    checkpoint_path = base / "best.pt"
    report = json.loads((base / "classification.json").read_text(encoding="utf-8"))
    if (report["status"] != "CLASSIFICATION_MEASURED_NOT_PRIVACY_VERIFIED"
            or report["dataset"] != args.dataset
            or report["seed"] != args.seed
            or report["method"] != "unprotected"
            or report["epochs_completed"] != 50):
        raise RuntimeError("Reference report metadata mismatch")

    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != report["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint SHA256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["seed"] != args.seed
            or checkpoint["dataset"] != args.dataset
            or checkpoint["method"] != "unprotected"):
        raise RuntimeError("Checkpoint metadata mismatch")

    model = ClassificationModel("resnet18", "unprotected").to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    _, _, test_loader, metadata = loaders(
        args.dataset, args.data_root, args.seed, args.batch_size,
        workers=0, download=False
    )
    if metadata["split_index_sha256"] != checkpoint["split_index_sha256"]:
        raise RuntimeError("Dataset split fingerprint mismatch")

    transforms = ["unprotected"]
    if args.controls:
        transforms.extend(("gaussian_sigma_0p1", "quantization_step_0p25"))

    rows = []
    for transform in transforms:
        torch.manual_seed(args.seed + 300000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + 300000)
        result = evaluate_fixed(model, test_loader, device, transform)
        result.update({
            "transform": transform,
            "classification_model": "unprotected_fixed_resnet18",
            "checkpoint_sha256": checkpoint_hash,
            "status": ("MEASURED_FIXED_CHECKPOINT" if transform == "unprotected"
                       else "EXPLORATORY_POSTHOC_CONTROL_NOT_TRAINED_BASELINE"),
            "privacy_metrics": None,
        })
        rows.append(result)
        print(json.dumps(result), flush=True)

    output_dir = Path(args.output_root) / args.dataset / f"seed_{args.seed}"
    target = output_dir / ("posthoc_controls.json" if args.controls else "reference_only.json")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "seed": args.seed,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "reference_report_test": report["official_test"],
        "results": rows,
        "warning": "No MLPO-v5, learned-obfuscation, reconstruction-privacy or trained-control claims.",
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("WROTE", target)


if __name__ == "__main__":
    main()
