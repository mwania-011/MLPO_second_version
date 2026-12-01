#!/usr/bin/env python
"""
CelebA Attack Resistance campaign for the existing three-attribute MLPO checkpoint.

Exports matched 64x64 CelebA observations, evaluates attribute inference on
CelebA attributes NOT used to train the target model, and runs white-box
gradient inversion. The gradient protected-channel condition is explicitly
a compromised-noise upper bound because the attacker is given the realized
noise vector for each observation.

Run from the MLPO-v5 repository with --v4-root pointing to MLPO-v4.
No target-model retraining and no CIFAR checkpoint modification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class CelebAAllAttributes(Dataset):
    """Official CelebA partitions with all 40 original binary annotations."""
    EXPECTED = {"train": 162770, "val": 19867, "test": 19962}
    SPLIT_CODE = {"train": 0, "val": 1, "test": 2}

    def __init__(self, root: Path, split: str):
        root = Path(root)
        if split not in self.SPLIT_CODE:
            raise ValueError(f"Unknown split: {split}")
        attr_path = root / "list_attr_celeba.txt"
        part_path = root / "list_eval_partition.txt"
        image_dir = root / "img_align_celeba"
        if not image_dir.is_dir():
            image_dir = root / "celeba" / "img_align_celeba"
        for p in (attr_path, part_path, image_dir):
            if not p.exists():
                raise FileNotFoundError(p)

        with attr_path.open("r", encoding="utf-8") as f:
            count = int(f.readline().strip())
            self.attribute_names = f.readline().split()
            if count != 202599 or len(self.attribute_names) != 40:
                raise ValueError(
                    f"Unexpected CelebA annotation header: count={count}, "
                    f"attributes={len(self.attribute_names)}"
                )
            labels = {}
            for line in f:
                row = line.split()
                if len(row) != 41:
                    raise ValueError("Malformed CelebA attribute row")
                labels[row[0]] = np.asarray(
                    [1 if int(v) == 1 else 0 for v in row[1:]],
                    dtype=np.uint8
                )
        if len(labels) != count:
            raise ValueError(f"Expected {count} attribute rows, found {len(labels)}")

        self.items = []
        with part_path.open("r", encoding="utf-8") as f:
            for line in f:
                name, code = line.split()
                if int(code) == self.SPLIT_CODE[split]:
                    if name not in labels:
                        raise ValueError(f"Missing annotations for {name}")
                    self.items.append((name, labels[name]))
        if len(self.items) != self.EXPECTED[split]:
            raise ValueError(
                f"Official {split} split mismatch: {len(self.items)} "
                f"!= {self.EXPECTED[split]}"
            )
        self.image_dir = image_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        name, labels = self.items[index]
        with Image.open(self.image_dir / name) as im:
            im = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8).copy()
        # Same [-1,1] normalization as the target training script.
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        return index, name, x, torch.from_numpy(labels.astype(np.float32))


class LinearAttributeAttacker(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.net = nn.Linear(d, k)

    def forward(self, x):
        return self.net(x.flatten(1))


class MLPAttributeAttacker(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, k)
        )

    def forward(self, x):
        return self.net(x.flatten(1))


def auc_rank(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    sorted_s = score[order]
    ranks = np.empty(len(y), dtype=np.float64)
    i = 0
    while i < len(y):
        j = i + 1
        while j < len(y) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = (i + j + 1) / 2.0
        i = j
    return float(
        (ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg)
    )


def attribute_metrics(y, prob, thresholds, names):
    output = []
    for j, name in enumerate(names):
        t = y[:, j].astype(bool)
        pred = prob[:, j] >= thresholds[j]
        tp = int(np.sum(pred & t))
        fn = int(np.sum(~pred & t))
        tn = int(np.sum(~pred & ~t))
        fp = int(np.sum(pred & ~t))
        tpr = tp / (tp + fn) if tp + fn else None
        tnr = tn / (tn + fp) if tn + fp else None
        output.append({
            "attribute": name,
            "prevalence": float(t.mean()),
            "auc": auc_rank(t.astype(np.int64), prob[:, j]),
            "balanced_accuracy": (
                float((tpr + tnr) / 2) if tpr is not None and tnr is not None else None
            ),
            "accuracy": float(np.mean(pred == t)),
            "threshold": float(thresholds[j]),
        })
    return output


def select_thresholds(y, prob):
    thresholds = []
    for j in range(y.shape[1]):
        truth = y[:, j].astype(bool)
        if not truth.any() or truth.all():
            thresholds.append(0.5)
            continue
        best_score = -1.0
        best_threshold = 0.5
        for threshold in np.linspace(0.05, 0.95, 19):
            pred = prob[:, j] >= threshold
            tpr = np.mean(pred[truth])
            tnr = np.mean(~pred[~truth])
            score = (tpr + tnr) / 2
            if score > best_score:
                best_score, best_threshold = score, float(threshold)
        thresholds.append(best_threshold)
    return thresholds


def fit_attribute_attacker(train_x, train_y, val_x, val_y, test_x, test_y,
                           names, kind, seed, epochs, batch, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = train_x.mean(0, keepdim=True)
    std = train_x.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    tr = (train_x - mean) / std
    va = (val_x - mean) / std
    te = (test_x - mean) / std
    model = (
        LinearAttributeAttacker(tr.shape[1], train_y.shape[1])
        if kind == "linear"
        else MLPAttributeAttacker(tr.shape[1], train_y.shape[1])
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = float("inf")
    best_state = None
    history = []
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        torch.utils.data.TensorDataset(tr, train_y),
        batch_size=batch, shuffle=True, generator=generator, num_workers=0
    )
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(bx), by)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            val_loss = float(F.binary_cross_entropy_with_logits(
                model(va.to(device)), val_y.to(device)
            ))
        history.append({
            "epoch": epoch,
            "train_bce": float(np.mean(losses)),
            "validation_bce": val_loss
        })
        if val_loss < best:
            best = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(va.to(device))).cpu().numpy()
        test_prob = torch.sigmoid(model(te.to(device))).cpu().numpy()
    thresholds = select_thresholds(val_y.cpu().numpy(), val_prob)
    metrics = attribute_metrics(
        test_y.cpu().numpy(), test_prob, thresholds, names
    )
    return {
        "attacker": kind,
        "seed": seed,
        "best_validation_bce": best,
        "history": history,
        "test_metrics": metrics,
        "mean_test_auc": float(np.mean([m["auc"] for m in metrics if m["auc"] is not None])),
        "mean_test_balanced_accuracy": float(np.mean([
            m["balanced_accuracy"] for m in metrics
            if m["balanced_accuracy"] is not None
        ])),
        "mean_test_accuracy": float(np.mean([m["accuracy"] for m in metrics])),
    }


def make_protected_observation(model, h, noise):
    """Exact MLPO forward value plus the documented backward-only surrogate."""
    op = model.operator
    t = torch.floor(op.gamma * h + 0.5).to(torch.int64)
    s = torch.remainder(t, op.q)
    As = torch.matmul(
        s.to(device="cpu", dtype=torch.int64),
        op.A.T.to(device="cpu", dtype=torch.int64)
    ).to(device=h.device)
    y = torch.remainder(As + noise.to(torch.int64), op.q)
    exact = (torch.remainder(y + 8, 17) - 8).to(h.dtype) / op.q
    surrogate = (h - h.detach()) @ op.M.T.to(device=h.device, dtype=h.dtype)
    return exact.detach() + op.beta * op.gamma * surrogate


def export_split(model, dataset, split, count, seed, batch_size, device):
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(dataset), size=min(count, len(dataset)), replace=False))
    subset = torch.utils.data.Subset(dataset, indices.tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    records = {
        "ids": [], "images": [], "attributes": [],
        "unprotected": [], "protected": [], "noise": []
    }
    model.eval()
    with torch.no_grad():
        for _, names, x, attrs in loader:
            x = x.to(device)
            h = model.hidden(x)
            # One reproducible noise stream per batch; save the actual sampled
            # noise so the gradient upper-bound attacker can reproduce it.
            batch_seed = int(seed + len(records["ids"]) * 1009 + 17)
            gen = torch.Generator(device="cpu").manual_seed(batch_seed)
            noise = model.operator.sample_noise(
                tuple(h.shape), h.device, generator=gen
            )
            protected = make_protected_observation(model, h, noise)
            records["ids"].extend(list(names))
            records["images"].append(
                ((x.detach().cpu() + 1.0) * 127.5)
                .round().clamp(0, 255).to(torch.uint8).numpy()
            )
            records["attributes"].append(attrs.numpy().astype(np.uint8))
            records["unprotected"].append(h.detach().cpu().numpy().astype(np.float32))
            # Store exact integer channel output as float32 in centered / q units.
            records["protected"].append(
                (protected.detach().cpu().numpy()).astype(np.float32)
            )
            records["noise"].append(noise.detach().cpu().numpy().astype(np.int8))
    out = {}
    for key in ("images", "attributes", "unprotected", "protected", "noise"):
        out[key] = np.concatenate(records[key], axis=0)
    out["ids"] = np.asarray(records["ids"], dtype=str)
    return out


def gradient_attack(model, split_data, private_names, device, steps, restarts,
                    limit, tv_weight, batch_size, output_dir):
    """
    White-box gradient inversion. For protected observations the attacker is
    additionally given the exact realized noise vector (compromised-noise
    upper bound), not merely the public noise distribution.
    """
    model.eval()
    n = min(limit, len(split_data["ids"]))
    results = {"unprotected": [], "protected_noise_known_upper_bound": []}
    rng = np.random.default_rng(71017)
    chosen = rng.choice(len(split_data["ids"]), size=n, replace=False)
    for channel in results:
        for start in range(0, n, batch_size):
            ix = chosen[start:start + batch_size]
            target = torch.tensor(
                split_data["unprotected" if channel == "unprotected" else "protected"][ix],
                dtype=torch.float32, device=device
            )
            target_images = torch.tensor(
                split_data["images"][ix], dtype=torch.float32, device=device
            ) / 255.0
            noise = torch.tensor(split_data["noise"][ix], dtype=torch.int64, device=device)
            best_batch = None
            best_fit = float("inf")
            for restart in range(restarts):
                torch.manual_seed(20261017 + start * 31 + restart)
                z = torch.randn(
                    (len(ix), 3, 64, 64), device=device, requires_grad=True
                )
                opt = torch.optim.Adam([z], lr=0.05)
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    candidate = torch.sigmoid(z)
                    normalized = (candidate - 0.5) / 0.5
                    h = model.hidden(normalized)
                    if channel == "unprotected":
                        pred = h
                    else:
                        pred = make_protected_observation(model, h, noise)
                    tv = (
                        (candidate[:, :, :, 1:] - candidate[:, :, :, :-1]).abs().mean()
                        + (candidate[:, :, 1:, :] - candidate[:, :, :-1, :]).abs().mean()
                    )
                    loss = F.mse_loss(pred, target) + tv_weight * tv
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    candidate = torch.sigmoid(z).clamp(0, 1)
                    if channel == "unprotected":
                        fit = F.mse_loss(model.hidden((candidate - .5) / .5), target).item()
                    else:
                        fit = F.mse_loss(
                            make_protected_observation(
                                model, model.hidden((candidate - .5) / .5), noise
                            ), target
                        ).item()
                    if fit < best_fit:
                        best_fit = fit
                        best_batch = candidate.detach().clone()
            with torch.no_grad():
                errors = ((best_batch - target_images) ** 2).flatten(1).mean(1)
                for j, original_index in enumerate(ix):
                    err = float(errors[j].item())
                    results[channel].append({
                        "id": str(split_data["ids"][original_index]),
                        "mse": err,
                        "psnr_db": float(-10.0 * np.log10(max(err, 1e-12))),
                        "observation_fit_mse_batch": best_fit,
                    })
            print(
                f"gradient {channel} batch={start // batch_size + 1} "
                f"images={len(ix)} fit={best_fit:.6g}",
                flush=True
            )
    for channel, rows in list(results.items()):
        vals = [r["mse"] for r in rows]
        results[channel + "_summary"] = {
            "n": len(vals),
            "mse_mean": float(np.mean(vals)),
            "mse_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "psnr_mean_db": float(np.mean([r["psnr_db"] for r in rows])),
            "attacker_knowledge": (
                "Full target encoder/adapter/operator weights and exact released observation"
                if channel == "unprotected" else
                "Full target encoder/adapter/operator weights plus the exact realized noise vector; "
                "compromised-noise upper bound, not the public-noise-only threat model"
            )
        }
    (output_dir / "gradient_inversion.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


def discover_checkpoint(v4_root: Path) -> Path:
    """Find the unique audited three-attribute CelebA checkpoint by metadata."""
    matches = []
    for candidate in v4_root.rglob("*.pt"):
        try:
            size = candidate.stat().st_size
            if not (10_000_000 <= size <= 150_000_000):
                continue
            obj = torch.load(candidate, map_location="cpu", weights_only=True)
            if not isinstance(obj, dict):
                continue
            protocol = str(obj.get("protocol", "")).lower()
            attrs = obj.get("attributes")
            if (
                isinstance(obj.get("model"), dict)
                and isinstance(attrs, (list, tuple))
                and len(attrs) == 3
                and "celeba" in protocol
                and "three-attribute" in protocol
            ):
                matches.append(candidate)
        except Exception:
            continue
    if len(matches) != 1:
        listing = "\\n".join(str(x) for x in matches) or "(no matching checkpoint found)"
        raise RuntimeError(
            "Expected exactly one CelebA three-attribute checkpoint under "
            f"{v4_root}; found {len(matches)}:\\n{listing}\\n"
            "Pass --checkpoint with the exact path if multiple candidates exist."
        )
    return matches[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v4-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--train-samples", type=int, default=20000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--test-samples", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--attacker-epochs", type=int, default=20)
    p.add_argument("--attacker-seeds", type=int, nargs="+", default=[20261018, 20261019, 20261020])
    p.add_argument("--gradient-limit", type=int, default=32)
    p.add_argument("--gradient-steps", type=int, default=200)
    p.add_argument("--gradient-restarts", type=int, default=2)
    p.add_argument("--gradient-batch-size", type=int, default=4)
    p.add_argument("--tv-weight", type=float, default=1e-4)
    a = p.parse_args()

    if a.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {a.output}")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    if min(a.train_samples, a.val_samples, a.test_samples,
           a.batch_size, a.attacker_epochs, a.gradient_limit,
           a.gradient_steps, a.gradient_restarts, a.gradient_batch_size) < 1:
        raise ValueError("All sample, batch, epoch, and gradient settings must be positive")

    if a.checkpoint is None:
        a.checkpoint = discover_checkpoint(a.v4_root.resolve())
        print("Auto-detected CelebA checkpoint:", a.checkpoint, flush=True)
    if not a.checkpoint.is_file():
        raise FileNotFoundError(a.checkpoint)

    import importlib.util

    v4_root = a.v4_root.resolve()
    sys.path.insert(0, str(v4_root))

    train_file = v4_root / "scripts" / "celeba_train_mlpo.py"
    preflight_file = v4_root / "scripts" / "preflight_celeba_attributes.py"

    spec_pre = importlib.util.spec_from_file_location(
        "celeba_preflight_v4", preflight_file
    )
    preflight_module = importlib.util.module_from_spec(spec_pre)
    spec_pre.loader.exec_module(preflight_module)

    # The original training module imports this name.
    import types
    scripts_package = sys.modules.get("scripts")
    if scripts_package is None:
        scripts_package = types.ModuleType("scripts")
        scripts_package.__path__ = [str(v4_root / "scripts")]
        sys.modules["scripts"] = scripts_package

    sys.modules["scripts.preflight_celeba_attributes"] = preflight_module

    spec = importlib.util.spec_from_file_location(
        "celeba_train_mlpo_v4", train_file
    )
    train_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_module)

    Model = train_module.Model
    ATTRS = preflight_module.ATTRS

    device = torch.device(a.device)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "attributes" not in ckpt:
        raise ValueError("Checkpoint does not match the audited CelebA target format")
    checkpoint_attributes = list(ckpt["attributes"])
    if set(checkpoint_attributes) != set(ATTRS):
        raise ValueError(
            f"Checkpoint task attributes {checkpoint_attributes} do not match "
            f"the training module ATTRS {list(ATTRS)}"
        )
    if len(checkpoint_attributes) != 3:
        raise ValueError("Expected the audited three-attribute CelebA target")
    model = Model().to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    datasets = {
        split: CelebAAllAttributes(a.data_root, split)
        for split in ("train", "val", "test")
    }
    all_names = datasets["train"].attribute_names
    task_names = set(checkpoint_attributes)
    private_names = [name for name in all_names if name not in task_names]
    if len(private_names) != 37:
        raise ValueError(f"Expected 37 held-out attributes, found {len(private_names)}")

    a.output.mkdir(parents=True)
    print("Checkpoint SHA256:", sha256(a.checkpoint))
    print("Task attributes:", checkpoint_attributes)
    print("Held-out private attributes:", len(private_names))
    print("Official split sizes:", {k: len(v) for k, v in datasets.items()})

    counts = {
        "train": a.train_samples,
        "val": a.val_samples,
        "test": a.test_samples
    }
    split_data = {}
    for offset, split in enumerate(("train", "val", "test")):
        print(f"Exporting matched {split} observations...", flush=True)
        split_data[split] = export_split(
            model, datasets[split], split, counts[split],
            seed=71017 + offset * 1000003,
            batch_size=a.batch_size, device=device
        )
        private_idx = [all_names.index(name) for name in private_names]
        split_data[split]["private_attributes"] = (
            split_data[split]["attributes"][:, private_idx].astype(np.uint8)
        )
        print(
            split, "exported:", len(split_data[split]["ids"]),
            "unique IDs:", len(set(split_data[split]["ids"].tolist())),
            flush=True
        )

    # Persist two matched channels in the schema consumed by v7_attacks.py.
    for channel in ("unprotected", "protected"):
        payload = {}
        for split in ("train", "val", "test"):
            d = split_data[split]
            payload[f"{split}_obs"] = d[channel].astype(np.float32)
            payload[f"{split}_ids"] = d["ids"]
            payload[f"{split}_attributes"] = d["private_attributes"]
        npz_path = a.output / f"celeba_{channel}.npz"
        np.savez_compressed(npz_path, **payload)
        print("Saved", npz_path, "SHA256", sha256(npz_path))

    # Fit attacker-only attribute models directly on matched representations.
    attr_reports = {}
    for channel in ("unprotected", "protected"):
        attr_reports[channel] = {}
        for kind in ("linear", "mlp"):
            runs = []
            for seed in a.attacker_seeds:
                tx = torch.tensor(split_data["train"][channel], dtype=torch.float32)
                ty = torch.tensor(split_data["train"]["private_attributes"], dtype=torch.float32)
                vx = torch.tensor(split_data["val"][channel], dtype=torch.float32)
                vy = torch.tensor(split_data["val"]["private_attributes"], dtype=torch.float32)
                ex = torch.tensor(split_data["test"][channel], dtype=torch.float32)
                ey = torch.tensor(split_data["test"]["private_attributes"], dtype=torch.float32)
                run = fit_attribute_attacker(
                    tx, ty, vx, vy, ex, ey, private_names, kind, seed,
                    a.attacker_epochs, a.batch_size, device
                )
                runs.append(run)
                print(
                    f"attribute {channel}/{kind} seed={seed} "
                    f"AUC={run['mean_test_auc']:.4f} "
                    f"BA={run['mean_test_balanced_accuracy']:.4f}",
                    flush=True
                )
            attr_reports[channel][kind] = {
                "runs": runs,
                "mean_auc_across_attacker_initializations": float(
                    np.mean([r["mean_test_auc"] for r in runs])
                ),
                "mean_balanced_accuracy_across_attacker_initializations": float(
                    np.mean([r["mean_test_balanced_accuracy"] for r in runs])
                )
            }

    report = {
        "schema": "mlpo-celeba-attack-resistance-v1",
        "dataset": "CelebA",
        "checkpoint": str(a.checkpoint.resolve()),
        "checkpoint_sha256": sha256(a.checkpoint),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_validation_bce": float(ckpt.get("val_bce", float("nan"))),
        "target_task_attributes": checkpoint_attributes,
        "private_attributes": private_names,
        "private_attribute_policy": "Exclude the three attributes used to train the target head; evaluate only the remaining 37 official human annotations.",
        "official_split_sizes": {k: len(v) for k, v in datasets.items()},
        "sample_counts": {k: len(split_data[k]["ids"]) for k in split_data},
        "split_sampling": "Deterministic random samples within official, mutually disjoint CelebA train/validation/test partitions.",
        "observation_definition": "Unprotected = tanh(adapter(encoder(x))/2); protected = exact MLPO integer forward output with q=17, gamma=4, sigma=1, bound=2, beta=1, matrix_seed=71017.",
        "attacker_initializations": list(a.attacker_seeds),
        "attribute_inference": attr_reports,
        "limitations": [
            "The target model is trained for three CelebA attributes; these task attributes are excluded from private-attribute evaluation.",
            "Attacker seeds are repeated fits, not independent target-model training seeds.",
            "The gradient protected-channel attack is a compromised-noise upper bound because it receives the realized noise vector.",
            "The gradient attack uses full target weights (white-box); it does not establish resistance to every inversion method.",
            "CelebA is licensed for non-commercial research use; do not redistribute images or derived image data."
        ]
    }
    (a.output / "attribute_inference_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("Running white-box gradient inversion...", flush=True)
    gradient_attack(
        model, split_data["test"], private_names, device,
        a.gradient_steps, a.gradient_restarts, a.gradient_limit,
        a.tv_weight, a.gradient_batch_size, a.output
    )
    print("CAMPAIGN COMPLETE:", a.output.resolve(), flush=True)


if __name__ == "__main__":
    main()


