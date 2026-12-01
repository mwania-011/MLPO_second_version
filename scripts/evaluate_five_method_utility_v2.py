"""Protocol-v2 diagnostic: independently fitted, matched-budget CIFAR-10 receivers.

Reads frozen observations exported by export_five_method_observations.py.
This evaluates RECEIVER-SIDE observations only. MLPO operator output is confidential,
not the public-channel release. No public-channel privacy claim is supported.

Receivers are trained on train features, selected on val features, and evaluated
on the disjoint eval features. No official test data is used for training/selection.
One feature realization per image is evaluated; noise robustness is NOT established.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

METHODS = ("unprotected", "gaussian", "learned_obfuscation",
           "quantization_only", "mlpo_v6")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_observations(path):
    keys = [f"{s}_{k}" for s in ("train", "val", "eval")
            for k in ("features", "images", "ids")]
    with np.load(path, allow_pickle=False) as z:
        if any(k not in z for k in keys):
            raise ValueError(f"{path}: incomplete observation arrays")
        data = {k: z[k].copy() for k in keys}
    for s in ("train", "val", "eval"):
        x, images, ids = (data[f"{s}_{k}"] for k in ("features", "images", "ids"))
        if x.ndim != 2 or x.shape[1] != 64 or images.shape != (len(x), 3, 32, 32):
            raise ValueError(f"{path}: invalid {s} shapes")
        if len(ids) != len(x) or not len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"{path}: invalid {s} IDs")
        if not np.isfinite(x).all() or not np.isfinite(images).all():
            raise ValueError(f"{path}: non-finite observations")
    ids = [set(map(int, data[f"{s}_ids"])) for s in ("train", "val", "eval")]
    if any(ids[i] & ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError(f"{path}: split overlap")
    return data


def labels_for_ids(ids, train_labels, test_labels):
    ids = np.asarray(ids, dtype=np.int64)
    if ((ids >= 0) & (ids < 50000)).all():
        return np.asarray(train_labels, dtype=np.int64)[ids]
    if ((ids >= 50000) & (ids < 60000)).all():
        return np.asarray(test_labels, dtype=np.int64)[ids - 50000]
    raise ValueError("IDs must be exclusively CIFAR training or offset official-test IDs")


class Receiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


def metrics(model, x, y, batch, device):
    model.eval()
    correct, loss_sum = 0, 0.0
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).float().to(device)
            yb = torch.from_numpy(y[i:i + batch]).long().to(device)
            logits = model(xb)
            correct += int((logits.argmax(1) == yb).sum().item())
            loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
    return {"accuracy_pct": 100.0 * correct / len(y),
            "cross_entropy": loss_sum / len(y), "n": len(y)}


def train_receiver(data, labels, seed, epochs, batch, lr, device, target):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = Receiver().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    train_x = torch.from_numpy(data["train_features"]).float()
    train_y = torch.from_numpy(labels["train"]).long()
    best, best_epoch, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed * 10000 + epoch)
        order = torch.randperm(len(train_x), generator=generator)
        for indices in order.split(batch):
            xb = train_x[indices].to(device)
            yb = train_y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        val = metrics(model, data["val_features"], labels["val"], batch, device)
        history.append({"epoch": epoch, "validation": val})
        if val["cross_entropy"] < best:
            best, best_epoch = val["cross_entropy"], epoch
            torch.save({"state_dict": model.state_dict(), "seed": seed,
                        "epoch": epoch}, target / "best_receiver.pt")
        print(f"{target.parent.name}/{seed} epoch={epoch} val_acc={val['accuracy_pct']:.3f}%",
              flush=True)
    checkpoint = torch.load(target / "best_receiver.pt", map_location=device,
                            weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return {"best_epoch": best_epoch, "validation_selection_cross_entropy": best,
            "evaluation": metrics(model, data["eval_features"], labels["eval"], batch, device),
            "checkpoint_sha256": sha256(target / "best_receiver.pt"),
            "history": history}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or not args.seeds:
        p.error("invalid training configuration")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("receiver seeds must be unique")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    out = Path(args.output_dir)
    if out.exists():
        p.error("refusing to overwrite existing output directory")
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if set(manifest) != set(METHODS):
        p.error("manifest must contain exactly the five expected methods")
    paths = {k: Path(v) if Path(v).is_absolute() else manifest_path.parent / v
             for k, v in manifest.items()}
    arrays = {method: read_observations(paths[method]) for method in METHODS}
    reference = arrays["unprotected"]
    for method, data in arrays.items():
        for split in ("train", "val", "eval"):
            for field in ("ids", "images"):
                key = f"{split}_{field}"
                if not np.array_equal(data[key], reference[key]):
                    raise ValueError(f"{method}: mismatched {key}")
    train_labels = CIFAR10(root=args.data_root, train=True, download=False).targets
    test_labels = CIFAR10(root=args.data_root, train=False, download=False).targets
    labels = {split: labels_for_ids(reference[f"{split}_ids"],
                                   train_labels, test_labels)
              for split in ("train", "val", "eval")}
    out.mkdir(parents=True)
    report = {
        "protocol": "independent_matched_receiver_v2",
        "threat_model": "confidential receiver-side observation; NOT public release",
        "limitations": [
            "Fixed 64D receiver architecture and optimizer across methods; not accuracy-matched",
            "Single observation realization per image; not a noise-robustness evaluation",
            "Frozen encoder/adapter; only receiver is independently fitted",
            "Learned obfuscator in source exporter remains exploratory",
            "Reconstruction privacy must be evaluated separately; no privacy claims here"
        ],
        "manifest": str(manifest_path),
        "source_sha256": {k: sha256(paths[k]) for k in METHODS},
        "seeds": args.seeds, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "results": {}
    }
    for method in METHODS:
        report["results"][method] = {}
        for seed in args.seeds:
            target = out / method / str(seed)
            target.mkdir(parents=True)
            result = train_receiver(arrays[method], labels, seed, args.epochs,
                                    args.batch_size, args.lr, device, target)
            (target / "metrics.json").write_text(json.dumps(result, indent=2),
                                                  encoding="utf-8")
            report["results"][method][str(seed)] = result
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                     encoding="utf-8")
    print("DONE", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
