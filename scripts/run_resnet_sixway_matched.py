"""Matched six-way ResNet-18 receiver ablation; no Stage-C retraining.
Run from repository root. Keeps historical artifacts immutable.
The six conditions are V4-style operator observations, NOT V5 public masking.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import run_resnet_ablation as base
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.data import MEAN, STD, stratified_indices
from training.train_stage_c_bounded import ProtectedModel


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split(root, targets, seed):
    path = root / "splits" / f"seed_{seed}.json"
    if path.exists():
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        train_idx = list(map(int, obj["train_indices"]))
        val_idx = list(map(int, obj["val_indices"]))
    else:
        train_idx, val_idx = stratified_indices(targets, seed)
    if len(set(train_idx)) != len(train_idx) or len(set(val_idx)) != len(val_idx):
        raise RuntimeError("Duplicate split indices")
    if set(train_idx) & set(val_idx) or sorted(train_idx + val_idx) != list(range(50000)):
        raise RuntimeError("Invalid CIFAR-10 train/validation partition")
    return train_idx, val_idx, str(path) if path.exists() else "stratified_indices"


def extract(model, loader, name, split, noise_seed, device):
    generator = torch.Generator(device="cpu").manual_seed(
        noise_seed + {"train": 0, "val": 100003, "test": 200006}[split]
    )
    matrix = base.make_matrix(name, model.operator.A.detach().cpu())
    observations, labels = [], []
    with torch.inference_mode():
        for x, y in loader:
            h = torch.tanh(model.adapter(model.encoder(x.to(device))) / 2.0)
            observations.append(base.channel(h, matrix, name, model.operator, generator))
            labels.append(y)
    return torch.cat(observations), torch.cat(labels)


def accuracy_and_loss(head, features, labels, device, batch_size):
    head.eval()
    correct, total_loss = 0, 0.0
    with torch.inference_mode():
        for ids in torch.arange(len(labels)).split(batch_size):
            logits = head(features[ids].to(device))
            target = labels[ids].to(device)
            correct += int((logits.argmax(1) == target).sum().item())
            total_loss += float(F.cross_entropy(logits, target, reduction="sum").item())
    return correct, total_loss / len(labels)


def train_head(name, train_x, train_y, val_x, val_y, args, seed, device, directory, hidden):
    # Same seed and initialization rule for every condition; dimension changes are intrinsic.
    seed_all(seed)
    head = Receiver(in_features=train_x.shape[1], hidden=hidden).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    history, best_loss, best_epoch, best_state = [], float("inf"), None, None
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed + epoch - 1))
        loss_sum = 0.0
        for ids in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_x[ids].to(device))
            loss = F.cross_entropy(logits, train_y[ids].to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(ids)
        val_correct, val_loss = accuracy_and_loss(head, val_x, val_y, device, args.batch_size)
        history.append({
            "epoch": epoch, "train_loss": loss_sum / len(train_y),
            "val_loss": val_loss, "val_accuracy": val_correct / len(val_y)
        })
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        print(f"seed={seed} {name} epoch={epoch}/{args.epochs} val_loss={val_loss:.6f} val_acc={val_correct/len(val_y):.4%}", flush=True)
    if best_state is None:
        raise RuntimeError("No validation checkpoint selected")
    save_json(directory / "history.json", history)
    torch.save({
        "receiver": best_state, "seed": seed, "configuration": name,
        "best_validation_epoch": best_epoch, "source_checkpoint_sha256": base.EXPECTED_SHA,
        "selection_metric": "minimum_validation_cross_entropy",
    }, directory / "best_receiver.pt")
    head.load_state_dict(best_state)
    return head, best_epoch, best_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261017, 20261018, 20261019])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--noise-seed", type=int, default=20261025)
    parser.add_argument("--smoke", action="store_true",
                        help="One-epoch pipeline smoke test; no official test-set evaluation")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not args.seeds:
        parser.error("Invalid training arguments")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    checkpoint = Path(args.checkpoint).resolve()
    root = Path(args.data_root).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if base.sha(checkpoint) != base.EXPECTED_SHA:
        raise RuntimeError("Frozen Stage-C checkpoint SHA256 mismatch")
    # Only after preflight checks may this new directory be created.
    output.mkdir(parents=True)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    if cfg.get("stage") != "C" or int(cfg.get("matrix_seed", -1)) != 71017:
        raise RuntimeError("Unexpected Stage-C metadata")
    if float(cfg.get("adapter_bound", -1)) != 1 or float(cfg.get("adapter_tanh_temperature", -1)) != 2:
        raise RuntimeError("Expected bounded adapter T=2")
    hidden = int(cfg.get("receiver_hidden", 512))
    model = ProtectedModel(
        encoder_from_classifier(make_resnet18()), RepresentationAdapter(),
        MLPOOperator(), Receiver(hidden=hidden)
    )
    model.load_state_dict(ck["model"], strict=True)
    model.adapter_bound, model.adapter_tanh_temperature = 1.0, 2.0
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not torch.equal(model.operator.A.cpu(), MLPOOperator().A.cpu()):
        raise RuntimeError("Projection matrix differs from frozen reference")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_ds = datasets.CIFAR10(str(root), train=True, download=False, transform=transform)
    test_ds = datasets.CIFAR10(str(root), train=False, download=False, transform=transform)
    if len(train_ds) != 50000 or len(test_ds) != 10000:
        raise RuntimeError("CIFAR-10 dataset size mismatch")
    save_json(output / "protocol.json", {
        "config": vars(args), "checkpoint_sha256": base.EXPECTED_SHA,
        "checkpoint_path": str(checkpoint), "conditions": base.ROWS,
        "scope": "V4-style operator observation utility only; NOT V5 public-channel privacy",
        "training": "frozen encoder and adapter, independently trained receiver for every row",
        "selection": "validation cross-entropy only; test after selection",
        "smoke_test_has_no_test_evaluation": True
    })
    all_rows = []
    for seed in args.seeds[:1] if args.smoke else args.seeds:
        seed_all(seed)
        train_idx, val_idx, split_source = read_split(root, train_ds.targets, seed)
        def loader(ds, indices):
            return DataLoader(Subset(ds, indices), batch_size=args.batch_size,
                              shuffle=False, num_workers=0)
        # The smoke path uses a small disjoint subset of the original training/validation split.
        if args.smoke:
            train_idx, val_idx = train_idx[:512], val_idx[:256]
        loaders = {
            "train": loader(train_ds, train_idx),
            "val": loader(train_ds, val_idx)
        }
        if not args.smoke:
            loaders["test"] = loader(test_ds, range(10000))
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir()
        save_json(seed_dir / "split.json", {
            "source": split_source, "train_count": len(train_idx),
            "val_count": len(val_idx), "official_test_count": 0 if args.smoke else 10000
        })
        for name in base.ROWS:
            run_dir = seed_dir / name
            run_dir.mkdir()
            train_x, train_y = extract(model, loaders["train"], name, "train", args.noise_seed + (seed - args.seeds[0]), device)
            val_x, val_y = extract(model, loaders["val"], name, "val", args.noise_seed + (seed - args.seeds[0]), device)
            diagnostics = {
                "train_observation_mean": float(train_x.float().mean()),
                "train_observation_std": float(train_x.float().std(unbiased=False)),
                "train_observation_min": float(train_x.min()),
                "train_observation_max": float(train_x.max()),
                "observation_dimension": train_x.shape[1],
            }
            head, best_epoch, best_val_loss = train_head(
                name, train_x, train_y, val_x, val_y, args,
                seed, device, run_dir, hidden
            ) if not args.smoke else train_head(
                name, train_x, train_y, val_x, val_y,
                argparse.Namespace(**{**vars(args), "epochs": 1}),
                seed, device, run_dir, hidden
            )
            row = {
                "seed": seed, "configuration": name,
                "best_epoch": best_epoch, "best_validation_loss": best_val_loss,
                "validation_accuracy": accuracy_and_loss(head, val_x, val_y, device, args.batch_size)[0] / len(val_y),
                "test_accuracy": None, "test_correct": None,
                "test_count": 0, **diagnostics
            }
            if not args.smoke:
                test_x, test_y = extract(model, loaders["test"], name, "test", args.noise_seed + (seed - args.seeds[0]), device)
                correct, _ = accuracy_and_loss(head, test_x, test_y, device, args.batch_size)
                row.update(test_accuracy=correct / len(test_y), test_correct=correct, test_count=len(test_y))
                del test_x, test_y
            save_json(run_dir / "result.json", row)
            all_rows.append(row)
            save_json(output / "results.json", {"status": "IN_PROGRESS", "rows": all_rows})
            del train_x, train_y, val_x, val_y, head
            if device.type == "cuda":
                torch.cuda.empty_cache()
    with (output / "ablation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    if base.sha(checkpoint) != base.EXPECTED_SHA:
        raise RuntimeError("Frozen checkpoint changed during execution")
    save_json(output / "results.json", {
        "status": "SMOKE_COMPLETE" if args.smoke else "UTILITY_COMPLETE",
        "rows": all_rows, "checkpoint_sha256": base.EXPECTED_SHA
    })
    print(f"COMPLETE: {output}", flush=True)


if __name__ == "__main__":
    main()
