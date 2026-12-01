"""Semantic leakage audit for frozen MLPO-v4 checkpoints (Windows/CUDA compatible).

Runs linear/MLP label probes with independent train/val/test splits, paired/unpaired
controls and distinct mask access models. No checkpoint or dataset is modified.
Run from repository root: python -m scripts.semantic_privacy_audit --help
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from training.data import MEAN, STD, stratified_indices
from training.train_stage_b import ProtectedModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_frozen(path, device):
    # This project uses serialized training dictionaries; load only trusted local checkpoints.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = ck["model"]
    hidden = int(state["receiver.net.0.weight"].shape[0])
    enc = encoder_from_classifier(make_resnet18())
    model = ProtectedModel(enc, RepresentationAdapter(),
                           MLPOOperator(), Receiver(hidden=hidden))
    model.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, ck


def export_split(model, data, indices, device, batch, workers, temperature, seed):
    from training.data import TransformSubset
    clean = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ds = TransformSubset(data, indices, clean)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    output = []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = model.operator.q
    with torch.inference_mode():
        for x, _ in loader:
            x = x.to(device)
            r = model.adapter(model.encoder(x))
            # b=1; temperature is explicit because historical exports used T=1 and T=2.
            h = torch.tanh(r / temperature)
            s = torch.remainder(torch.floor(model.operator.gamma * h + 0.5).long(), q)
            A = model.operator.A.cpu()
            As = s.cpu() @ A.T
            e = model.operator.sample_noise(tuple(s.shape), torch.device("cpu"), gen)
            y = torch.remainder(As + e, q)
            output.append(y.to(torch.uint8))
    return torch.cat(output), torch.tensor([int(data.targets[i]) for i in indices])


def release(base, condition, seed, q=17, session_size=1):
    """Generate public observations; masks never exposed unless condition is known_mask.

    condition=unmasked, keyed_fresh (one independent mask/image), keyed_session
    (mask shared across groups, simulated multi-state reuse), or known_mask.
    Reusing masks across distinct states is outside the paper's prescribed protocol;
    keyed_session is a deliberate stress test, not a compliant release scheme.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, d = base.shape
    if condition == "unmasked":
        observed = base.long()
    else:
        groups = (n + session_size - 1) // session_size
        mask = torch.randint(0, q, (groups, d), generator=gen).repeat_interleave(
            session_size, dim=0)[:n]
        observed = torch.remainder(base.long() + mask, q)
        if condition == "known_mask":
            observed = torch.remainder(observed - mask, q)
    return (((observed + q // 2) % q) - q // 2).float() / q


class Probe(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "linear":
            self.net = nn.Linear(64, 10)
        else:
            self.net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(),
                                     nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


def accuracy(logits, labels):
    return float((logits.argmax(1) == labels).float().mean().item())


def train_probe(features, labels, val_features, val_labels, kind, seed,
                epochs, batch_size, lr, device):
    set_seed(seed)
    net = Probe(kind).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    x, y = features.to(device), labels.to(device)
    vx, vy = val_features.to(device), val_labels.to(device)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed + epoch))
        for batch_ids in perm.split(batch_size):
            pred = net(x[batch_ids.to(device)])
            loss = nn.functional.cross_entropy(pred, y[batch_ids.to(device)])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            vloss = float(nn.functional.cross_entropy(net(vx), vy))
        if vloss < best_loss:
            best_loss, best_epoch = vloss, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, best_epoch


def bootstrap_delta(correct_a, correct_b, seed, reps=2000):
    a, b = correct_a.float().numpy(), correct_b.float().numpy()
    rng = np.random.default_rng(seed)
    diffs = np.empty(reps)
    for j in range(reps):
        ids = rng.integers(0, len(a), len(a))
        diffs[j] = (a[ids] - b[ids]).mean()
    return [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Frozen Stage B/C best.pt")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output", default="./results_privacy/semantic_audit.json")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--attacker-seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--temperature", type=float, default=1.0, choices=[1.0, 2.0])
    args = p.parse_args()
    if args.attacker_seeds < 1 or args.epochs < 1:
        p.error("attacker-seeds and epochs must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable")
    set_seed(args.seed)
    model, ck = load_frozen(args.checkpoint, device)
    root = Path(args.data_root)
    train_data = datasets.CIFAR10(str(root), train=True, download=True)
    test_data = datasets.CIFAR10(str(root), train=False, download=True)
    # Use the frozen checkpoint's original validation split if available; never
    # inadvertently train attackers on historical classifier validation examples.
    cfg = ck.get("config", {})
    split = Path(cfg.get("output_dir", "./results")) / ("seed_%s" % cfg.get("seed", args.seed)) / "splits" / ("seed_%s.json" % cfg.get("seed", args.seed))
    if split.exists():
        saved = json.loads(split.read_text())
        allowed = np.asarray(saved["train_indices"], dtype=int)
        holdout = np.asarray(saved["val_indices"], dtype=int)
        if len(set(allowed) & set(holdout)):
            raise RuntimeError("Overlapping classifier training and validation indices")
    else:
        raise FileNotFoundError("Original split manifest required: " + str(split) +
                                " (restore it; do not regenerate a different split).")
    # Classifier train subset -> attacker train/selection, disjoint classifier validation
    # remains unused. Official CIFAR-10 test is opened only after probe selection.
    rng = np.random.default_rng(args.seed + 911)
    perm = rng.permutation(allowed)
    n_val = max(1, len(perm) // 9)
    attacker_train, attacker_val = perm[n_val:], perm[:n_val]
    if len(set(attacker_train) & set(attacker_val)):
        raise RuntimeError("Attacker split overlap")
    conditions = ["unmasked", "keyed_fresh", "known_mask", "keyed_session"]
    print("Exporting frozen train/validation observations (no optimizer updates to MLPO)", flush=True)
    raw_tr, lab_tr = export_split(model, train_data, attacker_train, device,
                                  args.batch_size, args.num_workers, args.temperature, args.seed + 11)
    raw_val, lab_val = export_split(model, train_data, attacker_val, device,
                                    args.batch_size, args.num_workers, args.temperature, args.seed + 12)
    models = {}
    rows = []
    for cond in conditions:
        for k, kind in enumerate(("linear", "mlp")):
            for j in range(args.attacker_seeds):
                seed = args.seed + 1000 * j + 17 * k
                # Different masks per split. keyed_session deliberately reuses masks
                # across 32 distinct states to audit prohibited mask reuse.
                group = 32 if cond == "keyed_session" else 1
                xt = release(raw_tr, cond, seed + 101, session_size=group)
                xv = release(raw_val, cond, seed + 202, session_size=group)
                net, epoch = train_probe(xt, lab_tr, xv, lab_val, kind, seed,
                                         args.epochs, args.batch_size, args.lr, device)
                models[(cond, kind, j)] = net
                rows.append({"condition": cond, "architecture": kind, "seed": seed,
                             "selected_epoch": epoch})
                print(cond, kind, j + 1, "selected epoch", epoch, flush=True)
    print("Opening independent official CIFAR-10 test partition after all model selections", flush=True)
    raw_test, lab_test = export_split(model, test_data, list(range(len(test_data))), device,
                                      args.batch_size, args.num_workers, args.temperature, args.seed + 13)
    y = lab_test.to(device)
    controls = {}
    for cond in conditions:
        for kind in ("linear", "mlp"):
            for j in range(args.attacker_seeds):
                seed = args.seed + 1000 * j + 17 * (kind == "mlp")
                group = 32 if cond == "keyed_session" else 1
                xtest = release(raw_test, cond, seed + 303, session_size=group).to(device)
                net = models[(cond, kind, j)]
                with torch.inference_mode():
                    preds = net(xtest).argmax(1)
                correct = (preds == y).cpu()
                controls[(cond, kind, j)] = correct
                row = next(r for r in rows if r["condition"] == cond and
                           r["architecture"] == kind and r["seed"] == seed)
                row["test_accuracy"] = float(correct.float().mean())
                if cond == "keyed_fresh":
                    base = controls[("unmasked", kind, j)]
                    row["unmasked_minus_keyed_accuracy"] = float(base.float().mean() - correct.float().mean())
                    row["paired_bootstrap_95ci"] = bootstrap_delta(base, correct, seed)
    summary = {}
    for cond in conditions:
        for kind in ("linear", "mlp"):
            values = [r["test_accuracy"] for r in rows if r["condition"] == cond and r["architecture"] == kind]
            summary[cond + "_" + kind] = {"mean_test_accuracy": float(np.mean(values)),
                                         "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    report = {"checkpoint_sha256": fingerprint(args.checkpoint),
              "checkpoint": str(Path(args.checkpoint).resolve()),
              "config": vars(args), "dataset": "CIFAR-10",
              "protocol": "fresh masks per image for keyed_fresh; known_mask is an upper-bound compromise diagnostic; keyed_session deliberately violates cross-state mask reuse restriction",
              "attacker_training_images": len(attacker_train),
              "attacker_selection_images": len(attacker_val),
              "classifier_validation_images_excluded": len(holdout),
              "independent_official_test_images": len(test_data),
              "chance_accuracy": 0.1,
              "results": rows, "summary": summary}
    out = Path(args.output)
    if out.exists():
        raise FileExistsError("Refusing to overwrite prior experiment: " + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
