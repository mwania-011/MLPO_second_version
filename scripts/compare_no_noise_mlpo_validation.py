"""Read-only, validation-only matched five-method classification comparison.

Supply explicitly trained baseline checkpoints; missing methods are reported as
missing, never evaluated with random weights. MLPO uses the selected deterministic
(no-channel-noise) path. No official-test evaluation or training occurs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from scripts.verified_recovery.verified_core import loaders
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, adapter_representation
from scripts.evaluate_no_noise_mlpo import deterministic_observation
from scripts.run_matched_five_methods import MatchedModel

METHODS = ("unprotected", "gaussian_perturbation", "learned_feature_obfuscation",
           "quantization_only", "mlpo_no_noise")
MLPO_SHA = "ca06372b68f4d69b95417491a5ab793a78686eff7c5b1ff9376de97e8c471a9f"

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def evaluate(model, method, val, device, noise_seed):
    model.eval()
    gen = torch.Generator(device=device.type).manual_seed(noise_seed)
    total = correct = 0
    loss_sum = 0.
    with torch.inference_mode():
        for x, y in val:
            x, y = x.to(device), y.to(device)
            if method == "mlpo_no_noise":
                h = adapter_representation(model, x)
                z, _ = deterministic_observation(model, h)
                logits = model.receiver(z)
            else:
                logits, _ = model(x, generator=gen)
            correct += (logits.argmax(1) == y).sum().item()
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            total += y.numel()
    if total != len(val.dataset):
        raise RuntimeError("Incomplete validation")
    return {"accuracy_pct": 100 * correct / total,
            "correct": correct, "images": total, "cross_entropy": loss_sum / total}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--mlpo-checkpoint", required=True)
    p.add_argument("--unprotected-checkpoint")
    p.add_argument("--gaussian-checkpoint")
    p.add_argument("--obfuscation-checkpoint")
    p.add_argument("--quantization-checkpoint")
    p.add_argument("--output", default="results_matched_no_noise_v1/cifar10/seed_20261017/validation_comparison.json")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch-size must be positive")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    _, val, _, metadata = loaders("cifar10", args.data_root, args.seed,
                                  args.batch_size, workers=0, download=False)
    paths = {
        "unprotected": args.unprotected_checkpoint,
        "gaussian_perturbation": args.gaussian_checkpoint,
        "learned_feature_obfuscation": args.obfuscation_checkpoint,
        "quantization_only": args.quantization_checkpoint,
        "mlpo_no_noise": args.mlpo_checkpoint,
    }
    rows = []
    for method in METHODS:
        raw = paths[method]
        if not raw:
            rows.append({"method": method, "status": "MISSING_CHECKPOINT"})
            continue
        path = Path(raw)
        if not path.is_file():
            rows.append({"method": method, "status": "CHECKPOINT_NOT_FOUND",
                         "path": str(path)})
            continue
        before = sha(path)
        if method == "mlpo_no_noise" and before != MLPO_SHA:
            raise RuntimeError("MLPO checkpoint integrity failure")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError(f"{method}: checkpoint must contain state_dict")
        if method == "mlpo_no_noise":
            model = build_authentic_mlpo(matrix_seed=71017, adapter_bound=1.0,
                                         temperature=2.0)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
        else:
            # Existing matched campaign checkpoints use net.* state_dict keys.
            model = MatchedModel(method)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            if checkpoint.get("method") not in (None, method):
                raise ValueError(f"{method}: checkpoint method metadata mismatch")
            if checkpoint.get("dataset") not in (None, "cifar10"):
                raise ValueError(f"{method}: checkpoint dataset metadata mismatch")
            if checkpoint.get("seed") not in (None, args.seed):
                raise ValueError(f"{method}: checkpoint seed metadata mismatch")
            if (checkpoint.get("split_index_sha256") is not None
                    and checkpoint["split_index_sha256"] != metadata["split_index_sha256"]):
                raise ValueError(f"{method}: checkpoint split metadata mismatch")
        model.to(device)
        metrics = evaluate(model, method, val, device, args.seed + 100000)
        if sha(path) != before:
            raise RuntimeError(f"{method}: checkpoint modified")
        rows.append({"method": method, "status": "MEASURED_VALIDATION",
                     "checkpoint_sha256": before, "checkpoint_path": str(path),
                     "checkpoint_epoch": checkpoint.get("epoch"), **metrics})
        print(json.dumps(rows[-1]), flush=True)
        del model
    report = {
        "status": "PARTIAL_MATCHED_VALIDATION_COMPARISON",
        "dataset": "cifar10",
        "seed": args.seed,
        "validation_split_index_sha256": metadata["split_index_sha256"],
        "validation_images": len(val.dataset),
        "official_test_evaluated": False,
        "training_performed": False,
        "reconstruction_metrics_measured": False,
        "overhead_metrics_measured": False,
        "mlpo_channel_noise_enabled": False,
        "warning": "Comparison is only complete when every baseline has a verified, independently trained checkpoint. MLPO checkpoint was trained with noise and evaluated without noise.",
        "methods": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"report_path": str(output), "methods": rows}, indent=2))

if __name__ == "__main__":
    main()
