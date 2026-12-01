"""Matched 120-epoch validation-only receiver ablations (five non-full conditions).

Uses the frozen Stage C model and ORIGINAL Stage C split, shared across receiver
seeds. No official CIFAR-10 test data is loaded. Does not modify prior artifacts.
V4-style operator observations; not V5 keyed public-channel masking.
"""
import argparse
import csv
import json
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import torch

import run_full_mlpo_recovery as full
import run_resnet_ablation as base
from training.data import MEAN, STD

VARIANTS = ("no_mod64", "identity64", "projection16", "projection32", "projection128")


def extract_variant(model, loader, variant, noise_seed, device):
    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    matrix = base.make_matrix(variant, model.operator.A.detach().cpu())
    xs, ys = [], []
    with torch.inference_mode():
        for images, labels in loader:
            h = torch.tanh(model.adapter(model.encoder(images.to(device))) / 2.0)
            xs.append(base.channel(h, matrix, variant, model.operator, gen))
            ys.append(labels)
    return torch.cat(xs), torch.cat(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--noise-seed", type=int, default=20261025)
    p.add_argument("--seeds", nargs="+", type=int, default=[20261017, 20261018, 20261019])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds):
        p.error("Invalid training parameters")
    ckpt = Path(args.checkpoint).resolve()
    root = Path(args.data_root).resolve()
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing overwrite: {out}")
    if base.sha(ckpt) != base.EXPECTED_SHA:
        raise RuntimeError("Frozen Stage C SHA256 mismatch")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device(args.device)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train_ds = datasets.CIFAR10(str(root), train=True, download=False, transform=transform)
    if len(train_ds) != 50000:
        raise RuntimeError("Unexpected CIFAR-10 train count")
    train_ids, val_ids, split_info = full.load_split(root, train_ds.targets, 20261017, args.split_file)
    if args.smoke:
        train_ids, val_ids = train_ids[:512], val_ids[:256]
    model, hidden = full.load_model(ckpt, device)
    def loader(ids):
        return DataLoader(Subset(train_ds, ids), batch_size=args.batch_size, shuffle=False, num_workers=0)
    train_loader, val_loader = loader(train_ids), loader(val_ids)
    out.mkdir(parents=True)
    full.write_json(out / "protocol.json", {
        "arguments": vars(args), "source_checkpoint_sha256": base.EXPECTED_SHA,
        "original_split": split_info, "variants": VARIANTS, "candidates": full.CANDIDATES,
        "selection": "minimum validation cross-entropy; tie broken by candidate name",
        "noise_policy": "same seed offsets and train/validation offsets as run_full_mlpo_recovery",
        "scope": "receiver-only V4-style ablation; no V5 public-channel privacy evaluation",
        "official_test": "not loaded or evaluated by this script",
    })
    rows = []
    for variant in VARIANTS:
        for seed in args.seeds[:1] if args.smoke else args.seeds:
            directory = out / variant / f"seed_{seed}"
            directory.mkdir(parents=True)
            offset = seed - args.seeds[0]
            xtr, ytr = extract_variant(model, train_loader, variant, args.noise_seed + offset, device)
            xv, yv = extract_variant(model, val_loader, variant, args.noise_seed + 100003 + offset, device)
            candidates = []
            for name, settings in full.CANDIDATES.items():
                cand_dir = directory / name
                cand_dir.mkdir()
                # Reuse the exact optimized Full MLPO training loop, varying only feature dimension.
                epoch, val = train_variant_candidate(name, settings, seed, xtr, ytr, xv, yv,
                                                     args, hidden, device, cand_dir, variant)
                candidates.append({"candidate": name, "best_epoch": epoch,
                                   "val_loss": val["loss"], "val_accuracy": val["accuracy"]})
            selected = min(candidates, key=lambda c: (c["val_loss"], c["candidate"]))
            row = {"variant": variant, "seed": seed, "selected": selected, "candidates": candidates}
            full.write_json(directory / "selection.json", row)
            rows.append(row)
            full.write_json(out / "results.json", {"status": "IN_PROGRESS", "rows": rows})
            del xtr, ytr, xv, yv
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if base.sha(ckpt) != base.EXPECTED_SHA:
        raise RuntimeError("Frozen checkpoint changed during experiment")
    full.write_json(out / "results.json", {
        "status": "SMOKE_COMPLETE" if args.smoke else "VALIDATION_SELECTION_COMPLETE",
        "rows": rows, "checkpoint_sha256": base.EXPECTED_SHA,
    })
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed", "candidate", "best_epoch", "validation_accuracy", "validation_loss"])
        for row in rows:
            s = row["selected"]
            w.writerow([row["variant"], row["seed"], s["candidate"], s["best_epoch"],
                        s["val_accuracy"], s["val_loss"]])
    print(f"VALIDATION_COMPLETE: {out}", flush=True)


def train_variant_candidate(name, settings, seed, train_x, train_y, val_x, val_y,
                            args, hidden, device, directory, variant):
    # Full MLPO's train_candidate currently fixes in_features=64. Match its other
    # behavior while allowing the ablation's intrinsic feature dimension.
    from models.receiver import Receiver
    import torch.nn.functional as F
    full.seed_all(seed)
    head = Receiver(in_features=train_x.shape[1], hidden=hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=settings["lr"] * 0.02)
        if settings["schedule"] == "cosine" else None)
    best_loss, best_epoch, best_state = float("inf"), None, None
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(train_y), generator=torch.Generator().manual_seed(seed + epoch - 1))
        total = 0.0
        for ids in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            logits = head(train_x[ids].to(device))
            loss = F.cross_entropy(logits, train_y[ids].to(device),
                                   label_smoothing=settings["label_smoothing"])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        val = full.evaluate(head, val_x, val_y, device, args.batch_size)
        history.append({"epoch": epoch, "train_loss": total / len(train_y),
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                        "lr": opt.param_groups[0]["lr"]})
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if scheduler:
            scheduler.step()
        print(f"{variant} {seed} {name} epoch={epoch}/{args.epochs} "
              f"val_loss={val['loss']:.6f} val_acc={val['accuracy']:.4%}", flush=True)
    full.write_json(directory / "history.json", history)
    torch.save({"receiver": best_state, "candidate": name, "settings": settings,
                "seed": seed, "variant": variant, "best_epoch": best_epoch,
                "best_validation_loss": best_loss, "source_checkpoint_sha256": base.EXPECTED_SHA},
               directory / "best_receiver.pt")
    head.load_state_dict(best_state)
    return best_epoch, full.evaluate(head, val_x, val_y, device, args.batch_size)


if __name__ == "__main__":
    main()
