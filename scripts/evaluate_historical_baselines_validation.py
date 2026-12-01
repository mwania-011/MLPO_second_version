import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from mlpo.core.projection import ModularProjectionLayer

EXPECTED_SPLIT_SHA256 = (
    "5948d697f8c118c3f6bb66eb5fb289d9613dc387e17beb177d09cf8d8258166c"
)

CHECKPOINTS = {
    "unprotected": "checkpoints/cifar10_unprotected_model.pth",
    "gaussian": "checkpoints/cifar10_gaussian_perturbation.pth",
    "obfuscation": "checkpoints/cifar10_learned_feature_obfuscation.pth",
    "quantization": "checkpoints/cifar10_quantization_only_baseline.pth",
}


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

    def forward(self, x, method, generator=None):
        features = self.backbone(x)

        if method == "gaussian":
            noise = torch.randn(
                features.shape,
                generator=generator,
                device=features.device,
                dtype=features.dtype,
            )
            features = features + noise * 0.1

        elif method == "obfuscation":
            features = torch.tanh(features * 0.5)

        elif method == "quantization":
            features = torch.round(features * 4.0) / 4.0

        return self.classifier(features)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate(model, loader, method, device, seed):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    criterion = nn.CrossEntropyLoss(reduction="sum")

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images, method, generator)
            loss_sum += criterion(logits, labels).item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()

    return {
        "accuracy_pct": 100.0 * correct / total,
        "correct": correct,
        "images": total,
        "cross_entropy": loss_sum / total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split-indices", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing overwrite: {output}")

    split_path = Path(args.split_indices)
    if not split_path.is_file():
        raise FileNotFoundError(split_path)

    split_hash = sha256_file(split_path)
    if split_hash != EXPECTED_SPLIT_SHA256:
        raise RuntimeError(
            f"Validation split hash mismatch: {split_hash}"
        )

    # The split file must contain validation indices, not images
    # from the official CIFAR-10 test set.
    indices = torch.load(
        split_path, map_location="cpu", weights_only=True
    )

    if isinstance(indices, dict):
        indices = indices["val_indices"]

    indices = torch.as_tensor(indices, dtype=torch.long)

    if len(indices) != 5000:
        raise RuntimeError("Expected exactly 5,000 validation indices")

    if indices.min() < 0 or indices.max() >= 50000:
        raise RuntimeError("Invalid training-set indices")

    if indices.unique().numel() != 5000:
        raise RuntimeError("Duplicate validation indices")

    dataset = datasets.CIFAR10(
        root=args.data_root,
        train=True,
        download=False,
        transform=transforms.ToTensor(),
    )

    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation")

    device = torch.device(f"cuda:{args.gpu}")
    results = {}

    for method, filename in CHECKPOINTS.items():
        checkpoint_path = Path(filename)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        model = HistoricalBaseline()
        model.load_state_dict(
            checkpoint["state_dict"],
            strict=True,
        )
        model.to(device)

        if method == "gaussian":
            runs = [
                evaluate(model, loader, method, device, seed)
                for seed in [20261017, 20261018, 20261019]
            ]
        else:
            runs = [
                evaluate(model, loader, method, device, 20261017)
            ]

        results[method] = {
            "status": "MEASURED_VALIDATION",
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "runs": runs,
            "training_provenance": "UNVERIFIED",
        }

        print(json.dumps({method: results[method]}, indent=2))

    report = {
        "dataset": "cifar10",
        "partition": "training_derived_validation",
        "validation_images": 5000,
        "split_file_sha256": split_hash,
        "official_test_evaluated": False,
        "methods": results,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)

    print(f"\nREPORT: {output}")


if __name__ == "__main__":
    main()
