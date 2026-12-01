import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

from mlpo.core.projection import ModularProjectionLayer
from scripts.verified_recovery.verified_core import loaders

EXPECTED_SPLIT = (
    "5948d697f8c118c3f6bb66eb5fb289d9613dc387e17beb177d09cf8d8258166c"
)

EXPECTED_CHECKPOINTS = {
    "unprotected": (
        "checkpoints/cifar10_unprotected_model.pth",
        "7abf18aa32fbc6671461bf4c9ac89ac083584b085b84e78f9f9f285acb476fe8",
    ),
    "gaussian": (
        "checkpoints/cifar10_gaussian_perturbation.pth",
        "dc804a5f31a00efe651f9d701bd8b154c78821efee15311c57ba0027106a5cc9",
    ),
    "obfuscation": (
        "checkpoints/cifar10_learned_feature_obfuscation.pth",
        "7a0b5752492026f1ea6f6c09ca444c11934782c9c67b0608bcf90c9862e93a38",
    ),
    "quantization": (
        "checkpoints/cifar10_quantization_only_baseline.pth",
        "3a9c3a4324969e5b8fa106ac09274a779ff363d126e1a61e6f20dde6d1d4a067",
    ),
}

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class HistoricalBaseline(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = models.efficientnet_b0(weights=None)
        dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.projection = ModularProjectionLayer(
            q=17, gamma=4, proj_dim=dim, seed=71017
        )

        self.classifier = nn.Linear(dim, 10)

    def forward(self, x, method, generator):
        features = self.backbone(x)

        if method == "gaussian":
            noise = torch.randn(
                features.shape,
                device=features.device,
                dtype=features.dtype,
                generator=generator,
            )
            features = features + 0.1 * noise

        elif method == "obfuscation":
            features = torch.tanh(features * 0.5)

        elif method == "quantization":
            features = torch.round(features * 4.0) / 4.0

        return self.classifier(features)


def evaluate(model, loader, method, preprocessing, device, seed):
    model.eval()

    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    correct = 0
    total = 0
    loss_sum = 0.0

    criterion = nn.CrossEntropyLoss(reduction="sum")

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # The verified loader returns normalized images.
            # Recover raw ToTensor() images for the historical pipeline.
            if preprocessing == "historical_unnormalized":
                images = images * std + mean

            logits = model(images, method, generator)

            loss_sum += criterion(logits, labels).item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()

    if total != 5000:
        raise RuntimeError(f"Expected 5000 images, got {total}")

    return {
        "seed": seed,
        "correct": correct,
        "images": total,
        "accuracy_pct": 100.0 * correct / total,
        "cross_entropy": loss_sum / total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    if args.seed != 20261017:
        raise ValueError("This audit is restricted to verified seed 20261017")

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")

    output = Path(args.output)

    if output.exists():
        raise FileExistsError(f"Refusing overwrite: {output}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device(f"cuda:{args.gpu}")

    # Use the exact loader from the verified MLPO experiment.
    _, val, _, metadata = loaders(
        "cifar10",
        args.data_root,
        args.seed,
        args.batch_size,
        workers=0,
        download=False,
    )

    if len(val.dataset) != 5000:
        raise RuntimeError("Validation count mismatch")

    if metadata["split_index_sha256"] != EXPECTED_SPLIT:
        raise RuntimeError("Validation split fingerprint mismatch")

    # Independently reconstruct and verify the original index sequence.
    indices = np.random.default_rng(args.seed).permutation(50000)
    computed = hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes()
    ).hexdigest()

    if computed != EXPECTED_SPLIT:
        raise RuntimeError("Independent split verification failed")

    results = {}

    for method, (filename, expected_hash) in EXPECTED_CHECKPOINTS.items():
        path = Path(filename)

        if not path.is_file():
            raise FileNotFoundError(path)

        before = sha256(path)

        if before != expected_hash:
            raise RuntimeError(
                f"{method}: checkpoint SHA-256 mismatch: {before}"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        model = HistoricalBaseline()
        model.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )

        model.to(device)
        model.eval()

        method_results = {}

        for preprocessing in (
            "historical_unnormalized",
            "verified_normalized",
        ):
            seeds = (
                [20261017, 20261018, 20261019]
                if method == "gaussian"
                else [20261017]
            )

            runs = [
                evaluate(
                    model,
                    val,
                    method,
                    preprocessing,
                    device,
                    seed,
                )
                for seed in seeds
            ]

            method_results[preprocessing] = {
                "runs": runs,
                "mean_accuracy_pct": (
                    sum(r["accuracy_pct"] for r in runs) / len(runs)
                ),
                "mean_cross_entropy": (
                    sum(r["cross_entropy"] for r in runs) / len(runs)
                ),
            }

        after = sha256(path)

        if before != after:
            raise RuntimeError(f"{method}: checkpoint changed")

        results[method] = {
            "status": "MEASURED_VALIDATION",
            "architecture": "EfficientNet-B0",
            "checkpoint": filename,
            "checkpoint_sha256": before,
            "strict_load": True,
            "training_provenance": "UNVERIFIED",
            "projection_used_in_forward": False,
            "preprocessing": method_results,
        }

        print(
            json.dumps(
                {method: method_results},
                indent=2,
                allow_nan=False,
            ),
            flush=True,
        )

        del model
        torch.cuda.empty_cache()

    report = {
        "status": "HISTORICAL_BASELINE_VALIDATION",
        "dataset": "cifar10",
        "split_seed": args.seed,
        "split_index_sha256": EXPECTED_SPLIT,
        "validation_images": 5000,
        "official_test_evaluated": False,
        "training_performed": False,
        "training_provenance_verified": False,
        "preprocessing_conditions": [
            "historical_unnormalized",
            "verified_normalized",
        ],
        "warning": (
            "Historical checkpoints lack sufficient training provenance. "
            "The historical script permits synthetic-data fallback. "
            "These results are not a controlled architecture-matched "
            "comparison against the ResNet-18/MLPO campaign."
        ),
        "methods": results,
    }

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    print("\nEVALUATION COMPLETE")
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
