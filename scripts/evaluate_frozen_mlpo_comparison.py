"""Read-only evaluation of preserved MLPO checkpoint: noiseless ablation and protected channel.

This is a validation diagnostic, NOT a five-method test table or a training run.
No official test loader is iterated. Checkpoint SHA is checked before and after.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, adapter_representation
from scripts.verified_recovery.verified_core import loaders

EXPECTED_SHA = "ca06372b68f4d69b95417491a5ab793a78686eff7c5b1ff9376de97e8c471a9f"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="results_pretrained_mlpo_recovery_v1/cifar10/seed_20261017/best.pt")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", default="results_mlpo_frozen_diagnostics_v1/seed_20261017.json")
    p.add_argument("--expected-sha256", default=EXPECTED_SHA)
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--noise-seed", type=int, default=20361017)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--releases", type=int, default=10)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    if args.releases < 1 or args.batch_size < 1:
        p.error("releases and batch-size must be positive")
    checkpoint_path = Path(args.checkpoint)
    if sha256(checkpoint_path) != args.expected_sha256:
        raise RuntimeError("Frozen checkpoint SHA-256 mismatch")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing diagnostic: {output}")
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_authentic_mlpo(matrix_seed=71017, adapter_bound=1.0, temperature=2.0)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    # This deliberately uses the verified recovery split, the one used in the 94.38% diagnostic.
    # It does NOT claim to reproduce the historical pilot's validation split.
    _, validation, _, metadata = loaders("cifar10", args.data_root, args.seed,
                                         args.batch_size, workers=0, download=False)
    op = model.operator
    generators = [torch.Generator(device=device.type).manual_seed(args.noise_seed + i)
                  for i in range(args.releases)]
    correct = [0] * args.releases
    zero_correct = 0
    changed_from_zero = 0
    changed_across_releases = 0
    n = 0
    unique_states = set()
    state_labels = {}
    saturation_count = 0
    coordinate_count = 0
    with torch.inference_mode():
        for x, y in validation:
            x, y = x.to(device), y.to(device)
            h = adapter_representation(model, x)
            saturation_count += (h.abs() > .95).sum().item()
            coordinate_count += h.numel()
            states = torch.remainder(torch.floor(op.gamma * h + .5).to(torch.int64), op.q)
            for state, label in zip(states.cpu().tolist(), y.cpu().tolist()):
                key = tuple(state)
                unique_states.add(key)
                if key not in state_labels:
                    state_labels[key] = {}
                state_labels[key][int(label)] = state_labels[key].get(int(label), 0) + 1
            projected = (states.cpu() @ op.A.detach().cpu().T).to(device)
            z0 = op.center(torch.remainder(projected, op.q)).to(h.dtype) / op.q
            p0 = model.receiver(z0).argmax(1)
            zero_correct += (p0 == y).sum().item()
            preds = []
            for i, generator in enumerate(generators):
                z = op(h, generator=generator)
                pred = model.receiver(z).argmax(1)
                correct[i] += (pred == y).sum().item()
                preds.append(pred)
            pred_stack = torch.stack(preds)
            changed_from_zero += (preds[0] != p0).sum().item()
            changed_across_releases += (pred_stack != pred_stack[0:1]).any(0).sum().item()
            n += y.numel()
    if n != len(validation.dataset):
        raise RuntimeError("Incomplete validation")
    majority_correct = sum(max(c.values()) for c in state_labels.values())
    results = {
        "status": "MEASURED_VALIDATION_DIAGNOSTIC_ONLY",
        "dataset": "cifar10",
        "seed": args.seed,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_sha256": args.expected_sha256,
        "split_index_sha256": metadata.get("split_index_sha256"),
        "validation_examples": n,
        "noise_seed_first": args.noise_seed,
        "releases": args.releases,
        "zero_noise_accuracy_pct": 100 * zero_correct / n,
        "protected_noisy_accuracy_pct_by_release": [100 * c / n for c in correct],
        "protected_noisy_mean_accuracy_pct": 100 * sum(correct) / (n * args.releases),
        "zero_vs_first_noisy_prediction_disagreement_pct": 100 * changed_from_zero / n,
        "any_prediction_disagreement_across_releases_pct": 100 * changed_across_releases / n,
        "adapter_near_bound_pct": 100 * saturation_count / coordinate_count,
        "unique_quantized_states": len(unique_states),
        "mixed_label_states": sum(len(c) > 1 for c in state_labels.values()),
        "state_only_in_sample_majority_label_ceiling_pct": 100 * majority_correct / n,
        "official_test_evaluated": False,
        "training_performed": False,
        "note": "Zero-noise is an ablation, not protected MLPO. Validation partition is the verified recovery split.",
    }
    if sha256(checkpoint_path) != args.expected_sha256:
        raise RuntimeError("Checkpoint modified during evaluation")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects any existing diagnostic report.
    with output.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
