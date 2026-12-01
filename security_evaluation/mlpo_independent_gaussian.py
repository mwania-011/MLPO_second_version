"""Validation-only independent 64-D Gaussian comparator utility audit.

Reuses the frozen Stage-C encoder/adapter/projection and the existing clipped
Gaussian feature mechanism. No optimizer, attacker, mask or official-test read.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from mlpo_v5.verify_receiver_equivalence import _load_frozen_model
from mlpo_v5.checkpoint_utility_t2 import verify_config
from mlpo_v5.keyed_release import center_modular
from scripts.calibrate_phase2_gaussian import validation_indices
from security_evaluation.mlpo_gaussian_boundary import release_gaussian_public
from security_evaluation.observation_export_r2 import adapter_transform
from security_evaluation.mlpo_final_evidence import CHECKPOINT_SHA, SPLIT_SHA, digest, write_new
from training.data import MEAN, STD


def clean_projection(hidden, operator):
    """Clean projected quantized states on the exact modulo-q receiver scale."""
    if hidden.ndim != 2 or hidden.shape[1] != 64:
        raise ValueError("expected [N,64] bounded adapter features")
    q = int(operator.q)
    state = torch.remainder(torch.floor(float(operator.gamma) * hidden.detach().cpu() + 0.5).to(torch.int64), q)
    matrix = operator.A.detach().cpu().to(torch.int64)
    if tuple(matrix.shape) != (64, 64):
        raise ValueError("unexpected frozen projection matrix shape")
    residue = torch.remainder(state @ matrix.T, q)
    return center_modular(residue, q).to(torch.float32) / float(q)


def calibrate(*, checkpoint: Path, split: Path, data_root: Path, output: Path,
              clip_norm: float, epsilons: list[float], delta: float,
              target_accuracy_percent: float = 86.68, tolerance_pp: float = 0.5,
              seed: int = 20261027, device: str = "cuda", batch_size: int = 128):
    """Perform inference only on validation images; refuse overwrites and test data."""
    checkpoint, split, data_root, output = map(Path, (checkpoint, split, data_root, output))
    if output.exists():
        raise FileExistsError(output)
    if digest(checkpoint) != CHECKPOINT_SHA or digest(split) != SPLIT_SHA:
        raise ValueError("frozen checkpoint/split hash mismatch")
    if batch_size < 1 or not (math.isfinite(clip_norm) and clip_norm > 0):
        raise ValueError("invalid batch size or clipping norm")
    if not (0 < delta < 1 and math.isfinite(delta)):
        raise ValueError("invalid delta")
    if not epsilons or len(set(epsilons)) != len(epsilons) or any(
        not math.isfinite(e) or not 0 < e <= 1 for e in epsilons
    ):
        raise ValueError("epsilons must be unique finite values in (0,1]")
    if not (0 <= target_accuracy_percent <= 100 and 0 < tolerance_pp <= 100):
        raise ValueError("invalid utility comparison")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    split_content = json.loads(split.read_text(encoding="utf-8"))
    val = validation_indices(split_content)
    if len(val) != 5000:
        raise ValueError("exactly 5000 validation examples required")
    model, cfg, _ = _load_frozen_model(checkpoint, dev)
    verify_config(cfg, model)
    model.eval()
    # train=True explicitly restricts loading to original training partition.
    ds = datasets.CIFAR10(str(data_root), train=True, download=False,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)]))
    if len(ds) != 50000:
        raise ValueError("expected 50000 original CIFAR-10 training examples")
    loader = DataLoader(Subset(ds, val), batch_size=batch_size, shuffle=False, num_workers=0)
    correct_clean = 0
    correct = [0] * len(epsilons)
    sample_count = 0
    with torch.inference_mode():
        for images, labels in loader:
            raw = model.adapter(model.encoder(images.to(dev)))
            hidden = adapter_transform(raw, bound=float(cfg["adapter_bound"]),
                                       temperature=float(cfg["adapter_tanh_temperature"]))
            features = clean_projection(hidden, model.operator)
            logits_clean = model.receiver(features.to(dev))
            correct_clean += int((logits_clean.argmax(dim=1).cpu() == labels).sum())
            # Per candidate, deterministic independent CPU draws. Batch size is
            # recorded because noise ordering may change with batching.
            for i, epsilon in enumerate(epsilons):
                gen = torch.Generator(device="cpu").manual_seed(seed + 1009*i + sample_count)
                released, _ = release_gaussian_public(features, clip_norm=clip_norm,
                    epsilon=epsilon, delta=delta, generator=gen)
                logits = model.receiver(released.to(dev))
                correct[i] += int((logits.argmax(dim=1).cpu() == labels).sum())
            sample_count += len(labels)
    if sample_count != 5000 or digest(checkpoint) != CHECKPOINT_SHA or digest(split) != SPLIT_SHA:
        raise RuntimeError("incomplete validation or modified frozen inputs")
    clean_acc = 100 * correct_clean / sample_count
    rows = []
    for epsilon, ncorrect in zip(epsilons, correct):
        sigma = 2 * clip_norm * math.sqrt(2 * math.log(1.25/delta)) / epsilon
        acc = 100 * ncorrect / sample_count
        rows.append({"epsilon":epsilon, "noise_std":sigma,
            "correct":ncorrect, "validation_accuracy_percent":acc,
            "gap_pp":abs(acc-target_accuracy_percent),
            "matched":abs(acc-target_accuracy_percent) <= tolerance_pp})
    eligible = [r for r in rows if r["matched"]]
    selected = min(eligible, key=lambda r:(r["epsilon"], abs(r["gap_pp"]))) if eligible else None
    report = {"schema":"mlpo-independent-gaussian-validation-v1",
        "status":"MATCHED_VALIDATION_ONLY" if selected else "UNMATCHED",
        "comparison":"independent_clipped_gaussian_clean_64d_projection",
        "source":"center_modular(A*quantize(adapter(encoder(x))),q)/q; no MLPO noise or secret mask",
        "receiver":"frozen_stage_c_64d_no_retraining",
        "checkpoint_sha256":CHECKPOINT_SHA, "split_sha256":SPLIT_SHA,
        "n_validation":sample_count, "official_test_used":False,
        "training_performed":False, "attacker_training_performed":False,
        "formal_mlpo_dp_claim":False,
        "clipping_norm":clip_norm,"delta":delta,"epsilons":epsilons,
        "candidate_seed_policy":"seed + 1009*candidate_index + batch_start",
        "seed":seed,"batch_size":batch_size,
        "target_accuracy_percent":target_accuracy_percent,"tolerance_pp":tolerance_pp,
        "zero_gaussian_noise_projection_accuracy_percent":clean_acc,
        "candidates":rows,"selected":selected,
        "interpretation":"Frozen receiver is trained on discretely noised authorized MLPO inputs. Gaussian clean-projection results are out-of-distribution utility measurements; feature-level DP assumptions do not prove MLPO DP.",
        "reconstruction_comparator_status":"NOT_MEASURED_NO_NEW_ATTACKER_TRAINING"}
    write_new(output, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clip-norm", type=float, default=2.0)
    p.add_argument("--epsilons", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--target-accuracy-percent", type=float, default=86.68)
    p.add_argument("--tolerance-pp", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=20261027)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    a = p.parse_args()
    print(json.dumps(calibrate(checkpoint=a.checkpoint, split=a.split,
        data_root=a.data_root, output=a.output, clip_norm=a.clip_norm,
        epsilons=a.epsilons, delta=a.delta,
        target_accuracy_percent=a.target_accuracy_percent,
        tolerance_pp=a.tolerance_pp, seed=a.seed, device=a.device,
        batch_size=a.batch_size), indent=2))


if __name__ == "__main__":
    main()
