"""Measured MLPO training. Scratch initialization; not historical Stage C reproduction."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.verified_recovery.authentic_mlpo import (
    build_authentic_mlpo,
    forward_with_observation,
)
from scripts.verified_recovery.verified_core import (
    loaders,
    seed_everything,
    sha256,
    write_json,
    git_sha,
)


def rng_snapshot():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def evaluate(model, loader, device, seed):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    generator = torch.Generator().manual_seed(seed)

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits, _ = forward_with_observation(
                model, images, noise_generator=generator
            )

            loss_sum += F.cross_entropy(
                logits, targets, reduction="sum"
            ).item()

            correct += (logits.argmax(1) == targets).sum().item()
            total += targets.numel()

    if total != len(loader.dataset):
        raise RuntimeError("Incomplete evaluation")

    return {
        "accuracy_pct": 100.0 * correct / total,
        "cross_entropy": loss_sum / total,
        "evaluated_images": total,
        "noise_seed": seed,
        "releases_per_image": 1,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", choices=["cifar10", "svhn"], required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", default="results_verified_mlpo_v1")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Invalid training parameters")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    seed_everything(args.seed)

    device = torch.device(f"cuda:{args.gpu}")

    output = (
        Path(args.output_root)
        / ("SMOKE_ONLY" if args.smoke else "classification")
        / args.dataset
        / "resnet18"
        / "mlpo_scratch_t2"
        / f"seed_{args.seed}"
    )

    if output.exists():
        raise FileExistsError(f"Refusing overwrite: {output}")

    output.mkdir(parents=True, exist_ok=False)

    train, validation, test, metadata = loaders(
        args.dataset,
        args.data_root,
        args.seed,
        args.batch_size,
        args.workers,
        download=False,
    )

    write_json(output / "dataset.json", metadata)

    model = build_authentic_mlpo(
        matrix_seed=71017,
        adapter_bound=1.0,
        temperature=2.0,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    config = {
        "dataset": args.dataset,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "architecture": "resnet18",
        "method": "authentic_mlpo",
        "initialization": "scratch",
        "historical_stage_c_reproduction": False,
        "adapter_temperature": 2.0,
        "adapter_bound": 1.0,
        "q": 17,
        "gamma": 4,
        "matrix_seed": 71017,
        "selection": "best_single_release_validation_accuracy",
        "validation_noise_seed": args.seed + 100000,
        "test_noise_seed": args.seed + 200000,
        "split_index_sha256": metadata["split_index_sha256"],
        "git_commit": git_sha(),
        "smoke": args.smoke,
    }

    write_json(output / "config.json", config)

    best_accuracy = float("-inf")
    best_epoch = None
    history = []

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            processed = 0
            steps = 0
            loss_sum = 0.0

            start = time.perf_counter()

            for images, targets in train:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                logits, _ = forward_with_observation(model, images)

                loss = F.cross_entropy(logits, targets)

                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=5.0
                )

                optimizer.step()

                processed += targets.numel()
                steps += 1
                loss_sum += loss.item() * targets.numel()

                if args.smoke and steps >= 2:
                    break

            if not args.smoke and processed != len(train.dataset):
                raise RuntimeError(
                    f"Incomplete epoch: {processed}/{len(train.dataset)}"
                )

            torch.cuda.synchronize(device)

            metrics = evaluate(
                model,
                validation,
                device,
                seed=args.seed + 100000,
            )

            row = {
                "epoch": epoch,
                "processed_images": processed,
                "batches": steps,
                "train_loss": loss_sum / processed,
                "validation": metrics,
                "epoch_seconds": time.perf_counter() - start,
            }

            history.append(row)
            write_json(output / "history.json", history)

            if metrics["accuracy_pct"] > best_accuracy:
                best_accuracy = metrics["accuracy_pct"]
                best_epoch = epoch

                checkpoint = {
                    "state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "rng": rng_snapshot(),
                }

                temp = output / "best.pt.tmp"
                torch.save(checkpoint, temp)
                os.replace(temp, output / "best.pt")

            print(json.dumps(row), flush=True)

            if args.smoke:
                break

        if args.smoke:
            write_json(
                output / "status.json",
                {"status": "SMOKE_ONLY_NOT_FOR_PUBLICATION"},
            )
            print("SMOKE PASS; official test not evaluated")
            return

        checkpoint = torch.load(
            output / "best.pt",
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(checkpoint["state_dict"])

        test_metrics = evaluate(
            model,
            test,
            device,
            seed=args.seed + 200000,
        )

        report = {
            "status": "CLASSIFICATION_MEASURED_NOT_PRIVACY_VERIFIED",
            "dataset": args.dataset,
            "method": "authentic_mlpo_scratch_t2",
            "seed": args.seed,
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_validation_accuracy_pct": best_accuracy,
            "official_test": test_metrics,
            "checkpoint_sha256": sha256(output / "best.pt"),
            "split_index_sha256": metadata["split_index_sha256"],
            "initialization": "scratch",
            "historical_stage_c_reproduction": False,
            "privacy_metrics": None,
            "overhead_metrics": None,
            "warning": (
                "Single-release classification only. "
                "Not a staged MLPO reproduction or verified "
                "public keyed-release privacy evaluation."
            ),
        }

        write_json(output / "classification.json", report)

        print("CLASSIFICATION COMPLETE:", output)

    except BaseException as exc:
        write_json(
            output / "failure.json",
            {
                "error": repr(exc),
                "completed_epochs": len(history),
            },
        )
        raise


if __name__ == "__main__":
    main()
