"""Evaluate the selected deterministic (no channel noise) MLPO candidate.

Uses the same verified-recovery validation split and exact modular observation
computation as the previously measured 94.38% zero-noise ablation.
This does not establish privacy or official-test performance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import torch
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, adapter_representation
from scripts.verified_recovery.verified_core import loaders

DEFAULT_SHA = "ca06372b68f4d69b95417491a5ab793a78686eff7c5b1ff9376de97e8c471a9f"

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def deterministic_observation(model, h):
    """Exact noiseless modular release, not a continuous or unprotected bypass."""
    op = model.operator
    state = torch.remainder(torch.floor(op.gamma * h + 0.5).to(torch.int64), op.q)
    # CPU int64 matmul avoids backend-specific integer GEMM behavior.
    projected = (state.cpu() @ op.A.detach().cpu().T).to(h.device)
    observation = op.center(torch.remainder(projected, op.q)).to(h.dtype) / op.q
    return observation, state

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="results_pretrained_mlpo_recovery_v1/cifar10/seed_20261017/best.pt")
    p.add_argument("--expected-sha256", default=DEFAULT_SHA)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", default="results_mlpo_no_noise_v1/cifar10/seed_20261017/validation.json")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch-size must be positive")
    path = Path(args.checkpoint)
    before = digest(path)
    if before != args.expected_sha256:
        raise RuntimeError("Frozen checkpoint hash mismatch; refusing evaluation")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_authentic_mlpo(matrix_seed=71017, adapter_bound=1.0, temperature=2.0)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    _, val, _, metadata = loaders("cifar10", args.data_root, args.seed, args.batch_size,
                                  workers=0, download=False)
    n = correct = saturated = coordinates = 0
    state_counts = Counter()
    state_label_counts = defaultdict(Counter)
    observation_to_state = {}
    with torch.inference_mode():
        for x, y in val:
            x, y = x.to(device), y.to(device)
            h = adapter_representation(model, x)
            z, states = deterministic_observation(model, h)
            pred = model.receiver(z).argmax(1)
            correct += (pred == y).sum().item()
            n += y.numel()
            saturated += (h.abs() > .95).sum().item()
            coordinates += h.numel()
            for state, obs, label in zip(states.cpu().tolist(), z.cpu().tolist(), y.cpu().tolist()):
                key = tuple(state)
                state_counts[key] += 1
                state_label_counts[key][int(label)] += 1
                obs_key = tuple(round(float(v), 7) for v in obs)
                if obs_key in observation_to_state and observation_to_state[obs_key] != key:
                    raise RuntimeError("Distinct quantized states share an observation; inspect modular projection")
                observation_to_state[obs_key] = key
    if n != len(val.dataset):
        raise RuntimeError("Incomplete validation evaluation")
    if digest(path) != before:
        raise RuntimeError("Frozen checkpoint modified during evaluation")
    report = {
        "status": "MEASURED_VALIDATION_NO_NOISE_CANDIDATE",
        "candidate": "deterministic_mlpo_no_channel_noise",
        "dataset": "cifar10",
        "seed": args.seed,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_sha256": before,
        "split_index_sha256": metadata.get("split_index_sha256"),
        "validation_examples": n,
        "accuracy_pct": 100 * correct / n,
        "correct_predictions": correct,
        "adapter_near_bound_pct": 100 * saturated / coordinates,
        "unique_quantized_states": len(state_counts),
        "unique_released_observations": len(observation_to_state),
        "images_in_colliding_states": sum(count for count in state_counts.values() if count > 1),
        "mixed_label_states": sum(len(labels) > 1 for labels in state_label_counts.values()),
        "in_sample_state_majority_label_ceiling_pct": 100 * sum(max(labels.values()) for labels in state_label_counts.values()) / n,
        "channel_noise_enabled": False,
        "quantization_enabled": True,
        "modular_projection_enabled": True,
        "official_test_evaluated": False,
        "training_performed": False,
        "reconstruction_privacy_measured": False,
        "state_identification_attack_measured": False,
        "note": "Noiseless candidate uses original noisy-trained weights. Accuracy is validation only. State majority ceiling is in-sample, not attack generalization.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
