"""Validation-only Full MLPO receiver optimization; separate locked test evaluation.

No Stage C encoder/adapter modifications. V4-style modular observations, NOT V5 public masking.
Run from repository root: python scripts/run_full_mlpo_recovery.py ...
"""
import argparse
import csv
import hashlib
import json
import math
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
from training.data import MEAN, STD
from training.train_stage_c_bounded import ProtectedModel

CANDIDATES = {
    "adamw_baseline": {"lr": 0.001, "weight_decay": 0.01, "schedule": "constant", "label_smoothing": 0.0},
    "adamw_cosine": {"lr": 0.0005, "weight_decay": 0.01, "schedule": "cosine", "label_smoothing": 0.0},
    "adamw_cosine_smooth": {"lr": 0.0005, "weight_decay": 0.02, "schedule": "cosine", "label_smoothing": 0.05},
}
EXPECTED_SHA = base.EXPECTED_SHA


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(root, targets, source_seed, explicit_path=None):
    split_path = Path(explicit_path).resolve() if explicit_path else root / "splits" / f"seed_{source_seed}.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Required original Stage C split not found: {split_path}. "
            "Do not substitute a different random split."
        )
    split_bytes = split_path.read_bytes()
    obj = json.loads(split_bytes.decode("utf-8-sig"))
    train_idx = list(map(int, obj["train_indices"]))
    val_idx = list(map(int, obj["val_indices"]))
    if (len(set(train_idx)) != len(train_idx) or
        len(set(val_idx)) != len(val_idx) or
        set(train_idx) & set(val_idx) or
        sorted(train_idx + val_idx) != list(range(len(targets)))):
        raise RuntimeError("Original train/validation split is invalid")
    return train_idx, val_idx, {
        "path": str(split_path),
        "sha256": hashlib.sha256(split_bytes).hexdigest(),
        "train_count": len(train_idx),
        "validation_count": len(val_idx),
        "source_seed": source_seed,
    }


def load_model(checkpoint, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    if (cfg.get("stage") != "C" or
        int(cfg.get("matrix_seed", -1)) != 71017 or
        float(cfg.get("adapter_bound", -1)) != 1.0 or
        float(cfg.get("adapter_tanh_temperature", -1)) != 2.0):
        raise RuntimeError("Unexpected Stage C T=2 metadata")
    hidden = int(cfg.get("receiver_hidden", 512))
    model = ProtectedModel(
        encoder_from_classifier(make_resnet18()),
        RepresentationAdapter(), MLPOOperator(), Receiver(hidden=hidden)
    )
    model.load_state_dict(ck["model"], strict=True)
    model.adapter_bound = 1.0
    model.adapter_tanh_temperature = 2.0
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if not torch.equal(model.operator.A.cpu(), MLPOOperator().A.cpu()):
        raise RuntimeError("Projection matrix mismatch")
    return model, hidden


def extract(model, loader, noise_seed, device):
    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    features, labels = [], []
    with torch.inference_mode():
        for images, y in loader:
            h = torch.tanh(model.adapter(model.encoder(images.to(device))) / 2.0)
            features.append(base.channel(h, model.operator.A.detach().cpu(), "full64", model.operator, gen))
            labels.append(y)
    return torch.cat(features), torch.cat(labels)


def evaluate(head, x, y, device, batch_size):
    head.eval()
    correct, total_loss = 0, 0.0
    with torch.inference_mode():
        for indices in torch.arange(len(y)).split(batch_size):
            logits = head(x[indices].to(device))
            target = y[indices].to(device)
            correct += int((logits.argmax(1) == target).sum())
            total_loss += float(F.cross_entropy(logits, target, reduction="sum"))
    return {"accuracy": correct / len(y), "loss": total_loss / len(y), "correct": correct, "count": len(y)}


def train_candidate(name, settings, seed, train_x, train_y, val_x, val_y, args, hidden, device, directory):
    seed_all(seed)
    head = Receiver(in_features=64, hidden=hidden).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=settings["lr"] * 0.02
    ) if settings["schedule"] == "cosine" else None)
    best_loss, best_epoch, best_state = float("inf"), None, None
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed + epoch - 1))
        total_loss = 0.0
        for ids in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = head(train_x[ids].to(device))
            loss = F.cross_entropy(logits, train_y[ids].to(device), label_smoothing=settings["label_smoothing"])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
        val = evaluate(head, val_x, val_y, device, args.batch_size)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_y),
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                        "lr": optimizer.param_groups[0]["lr"]})
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if scheduler:
            scheduler.step()
        print(f"{seed} {name} epoch={epoch}/{args.epochs} val_loss={val['loss']:.6f} val_acc={val['accuracy']:.4%}", flush=True)
    if best_state is None:
        raise RuntimeError("No validation checkpoint")
    write_json(directory / "history.json", history)
    torch.save({"receiver": best_state, "candidate": name, "settings": settings,
                "seed": seed, "best_epoch": best_epoch, "best_validation_loss": best_loss,
                "source_checkpoint_sha256": EXPECTED_SHA}, directory / "best_receiver.pt")
    head.load_state_dict(best_state)
    return best_epoch, evaluate(head, val_x, val_y, device, args.batch_size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--source-split-seed", type=int, default=20261017)
    p.add_argument("--split-file", default=None, help="Original Stage C split JSON; read-only")
    p.add_argument("--seeds", nargs="+", type=int, default=[20261017, 20261018, 20261019])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--noise-seed", type=int, default=20261025)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluate-test", action="store_true",
                   help="Explicitly evaluate the validation-selected candidate once per seed on official test")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        p.error("Invalid epochs, batch size, or seeds")
    if args.smoke and args.evaluate_test:
        p.error("Smoke test cannot evaluate official test")
    checkpoint, root, out = Path(args.checkpoint).resolve(), Path(args.data_root).resolve(), Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing overwrite: {out}")
    if base.sha(checkpoint) != EXPECTED_SHA:
        raise RuntimeError("Frozen checkpoint hash mismatch")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_ds = datasets.CIFAR10(str(root), train=True, download=False, transform=transform)
    if len(train_ds) != 50000:
        raise RuntimeError("Expected 50,000 training examples")
    train_ids, val_ids, split_info = load_split(root, train_ds.targets, args.source_split_seed, args.split_file)
    if args.smoke:
        train_ids, val_ids = train_ids[:512], val_ids[:256]
    model, hidden = load_model(checkpoint, device)
    def loader(dataset, indices):
        return DataLoader(Subset(dataset, indices), batch_size=args.batch_size,
                          shuffle=False, num_workers=0)
    train_loader, val_loader = loader(train_ds, train_ids), loader(train_ds, val_ids)
    # Test data are only loaded if explicitly requested, and never used for candidate selection.
    test_loader = None
    if args.evaluate_test:
        test_ds = datasets.CIFAR10(str(root), train=False, download=False, transform=transform)
        if len(test_ds) != 10000:
            raise RuntimeError("Official test set count mismatch")
        test_loader = loader(test_ds, range(10000))
    out.mkdir(parents=True)
    write_json(out / "protocol.json", {
        "args": vars(args), "checkpoint_sha256": EXPECTED_SHA,
        "original_split": split_info, "candidates": CANDIDATES,
        "selection": "lowest validation cross entropy; tie broken by candidate name",
        "scope": "Full MLPO V4-style operator utility only; not V5 public masking",
        "frozen": ["encoder", "adapter", "projection matrix", "modular reduction"],
        "test_selection": "prohibited",
    })
    results = []
    for seed in args.seeds[:1] if args.smoke else args.seeds:
        seed_dir = out / f"seed_{seed}"
        seed_dir.mkdir()
        train_x, train_y = extract(model, train_loader, args.noise_seed + seed - args.seeds[0], device)
        val_x, val_y = extract(model, val_loader, args.noise_seed + 100003 + seed - args.seeds[0], device)
        candidates = []
        for name, settings in CANDIDATES.items():
            directory = seed_dir / name
            directory.mkdir()
            best_epoch, val = train_candidate(name, settings, seed, train_x, train_y,
                                               val_x, val_y, args, hidden, device, directory)
            candidates.append({"candidate": name, "best_epoch": best_epoch,
                               "val_loss": val["loss"], "val_accuracy": val["accuracy"]})
        selected = min(candidates, key=lambda item: (item["val_loss"], item["candidate"]))
        row = {"seed": seed, "selected": selected, "candidates": candidates,
               "test_accuracy": None, "test_correct": None, "test_count": 0}
        write_json(seed_dir / "selection.json", row)
        if args.evaluate_test:
            test_x, test_y = extract(model, test_loader,
                                     args.noise_seed + 200006 + seed - args.seeds[0], device)
            checkpoint_obj = torch.load(seed_dir / selected["candidate"] / "best_receiver.pt",
                                        map_location="cpu", weights_only=False)
            head = Receiver(in_features=64, hidden=hidden).to(device)
            head.load_state_dict(checkpoint_obj["receiver"], strict=True)
            test_metrics = evaluate(head, test_x, test_y, device, args.batch_size)
            row.update(test_accuracy=test_metrics["accuracy"],
                       test_correct=test_metrics["correct"], test_count=test_metrics["count"])
            write_json(seed_dir / "selection.json", row)
            del test_x, test_y, head
        results.append(row)
        write_json(out / "results.json", {"status": "IN_PROGRESS", "rows": results})
        del train_x, train_y, val_x, val_y
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if base.sha(checkpoint) != EXPECTED_SHA:
        raise RuntimeError("Frozen checkpoint changed")
    write_json(out / "results.json", {"status": "SMOKE_COMPLETE" if args.smoke else
              ("TEST_COMPLETE" if args.evaluate_test else "VALIDATION_SELECTION_COMPLETE"),
              "rows": results, "checkpoint_sha256": EXPECTED_SHA})
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "selected_candidate", "best_epoch", "validation_accuracy",
                         "validation_loss", "test_accuracy"])
        for row in results:
            s = row["selected"]
            writer.writerow([row["seed"], s["candidate"], s["best_epoch"],
                             s["val_accuracy"], s["val_loss"], row["test_accuracy"]])
    print(f"COMPLETE: {out}", flush=True)


if __name__ == "__main__":
    main()
