"""Read-only official-test evaluation of previously selected MLPO receiver checkpoints.

Never trains, selects, or modifies checkpoints. Writes only to a fresh output directory.
Scope: V4-style modular observation utility, not MLPO-v5 keyed public release.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import run_full_mlpo_recovery as recovery
from models.receiver import Receiver
from training.data import MEAN, STD


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="Completed validation-only recovery directory")
    p.add_argument("--checkpoint", required=True, help="Immutable Stage C checkpoint")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True, help="New, nonexistent evaluation directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch-size must be positive")

    run = Path(args.run).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    root = Path(args.data_root).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing overwrite: {output}")
    if not run.is_dir():
        raise FileNotFoundError(run)
    if output == run or run in output.parents or output in run.parents:
        raise RuntimeError("Evaluation output must be separate from the training run")
    if recovery.base.sha(checkpoint) != recovery.EXPECTED_SHA:
        raise RuntimeError("Stage C checkpoint SHA-256 mismatch")

    protocol_path = run / "protocol.json"
    results_path = run / "results.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    original_results = json.loads(results_path.read_text(encoding="utf-8"))
    if original_results.get("status") != "VALIDATION_SELECTION_COMPLETE":
        raise RuntimeError("Run must have completed validation-only selection")
    if protocol.get("checkpoint_sha256") != recovery.EXPECTED_SHA:
        raise RuntimeError("Protocol checkpoint hash mismatch")
    if protocol.get("scope") != "Full MLPO V4-style operator utility only; not V5 public masking":
        raise RuntimeError("Unexpected experiment scope")
    original_args = protocol["args"]
    if original_args.get("smoke") or original_args.get("evaluate_test"):
        raise RuntimeError("Expected a full validation-only run")
    if int(original_args["source_split_seed"]) != 20261017:
        raise RuntimeError("Unexpected source split seed")
    seeds = list(map(int, original_args["seeds"]))
    if len(seeds) != 3 or len(set(seeds)) != 3 or set(seeds) != {20261017, 20261018, 20261019}:
        raise RuntimeError("Expected the three original receiver seeds")
    if len(original_results.get("rows", [])) != 3:
        raise RuntimeError("Incomplete receiver selections")

    split_info = protocol["original_split"]
    split_path = Path(split_info["path"]).resolve()
    if not split_path.is_file() or sha256(split_path) != split_info["sha256"]:
        raise RuntimeError("Original Stage C split fingerprint mismatch")
    if (split_info["train_count"], split_info["validation_count"]) != (45000, 5000):
        raise RuntimeError("Unexpected original split sizes")

    # Validate every selected artifact BEFORE reading the official test dataset.
    verified = []
    rows_by_seed = {int(row["seed"]): row for row in original_results["rows"]}
    if set(rows_by_seed) != set(seeds):
        raise RuntimeError("Seed mismatch in results")
    for seed in seeds:
        row = rows_by_seed[seed]
        selection_path = run / f"seed_{seed}" / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection != row or selection.get("test_count") != 0 or selection.get("test_accuracy") is not None:
            raise RuntimeError(f"Selection record mismatch or already tested: {seed}")
        chosen = selection["selected"]
        candidate = chosen["candidate"]
        if candidate not in recovery.CANDIDATES:
            raise RuntimeError(f"Unknown candidate: {candidate}")
        candidates = selection["candidates"]
        if len(candidates) != len(recovery.CANDIDATES):
            raise RuntimeError(f"Incomplete candidates: {seed}")
        if chosen != min(candidates, key=lambda x: (x["val_loss"], x["candidate"])):
            raise RuntimeError(f"Selection is not minimum validation loss: {seed}")
        receiver_path = run / f"seed_{seed}" / candidate / "best_receiver.pt"
        receiver_sha = sha256(receiver_path)
        state = torch.load(receiver_path, map_location="cpu", weights_only=False)
        if (state["candidate"] != candidate or int(state["seed"]) != seed or
            int(state["best_epoch"]) != int(chosen["best_epoch"]) or
            abs(float(state["best_validation_loss"]) - float(chosen["val_loss"])) > 1e-9 or
            state["source_checkpoint_sha256"] != recovery.EXPECTED_SHA or
            state["settings"] != recovery.CANDIDATES[candidate]):
            raise RuntimeError(f"Selected receiver metadata mismatch: {seed}")
        verified.append((seed, chosen, receiver_path, receiver_sha, state["receiver"]))

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    model, hidden = recovery.load_model(checkpoint, device)
    test_ds = datasets.CIFAR10(
        str(root), train=False, download=False,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    )
    if len(test_ds) != 10000:
        raise RuntimeError("Expected exactly 10,000 official CIFAR-10 test samples")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    output.mkdir(parents=True, exist_ok=False)
    evaluated = []
    for seed, chosen, receiver_path, receiver_sha, state_dict in verified:
        # Match the original runner's exact per-seed test noise convention.
        noise_seed = int(original_args["noise_seed"]) + 200006 + seed - seeds[0]
        test_x, test_y = recovery.extract(model, test_loader, noise_seed, device)
        head = Receiver(in_features=64, hidden=hidden).to(device)
        head.load_state_dict(state_dict, strict=True)
        metrics = recovery.evaluate(head, test_x, test_y, device, args.batch_size)
        if metrics["count"] != 10000:
            raise RuntimeError("Incomplete official test evaluation")
        result = {
            "seed": seed, "candidate": chosen["candidate"],
            "best_epoch": chosen["best_epoch"],
            "validation_accuracy": chosen["val_accuracy"],
            "validation_loss": chosen["val_loss"],
            "test_accuracy": metrics["accuracy"], "test_loss": metrics["loss"],
            "test_correct": metrics["correct"], "test_count": metrics["count"],
            "test_noise_seed": noise_seed,
            "receiver_path": str(receiver_path), "receiver_sha256": receiver_sha,
        }
        evaluated.append(result)
        print(f"seed={seed} test_acc={metrics['accuracy']:.4%} correct={metrics['correct']}/10000", flush=True)
        del test_x, test_y, head

    if recovery.base.sha(checkpoint) != recovery.EXPECTED_SHA:
        raise RuntimeError("Frozen Stage C checkpoint changed")
    for _, _, path, original_hash, _ in verified:
        if sha256(path) != original_hash:
            raise RuntimeError(f"Receiver checkpoint changed: {path}")
    if sha256(split_path) != split_info["sha256"]:
        raise RuntimeError("Original split changed during evaluation")

    recovery.write_json(output / "results.json", {
        "status": "TEST_COMPLETE", "scope": protocol["scope"],
        "source_run": str(run), "source_protocol_sha256": sha256(protocol_path),
        "source_results_sha256": sha256(results_path),
        "stage_c_checkpoint_sha256": recovery.EXPECTED_SHA,
        "split_sha256": split_info["sha256"],
        "selection_rule": protocol["selection"],
        "test_policy": "Single official test evaluation per preselected receiver; no training or reselection",
        "rows": evaluated,
    })
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "seed", "candidate", "best_epoch", "validation_accuracy",
            "validation_loss", "test_accuracy", "test_loss", "test_correct",
            "test_count", "test_noise_seed", "receiver_sha256"
        ])
        writer.writeheader()
        for row in evaluated:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    print(f"TEST_COMPLETE: {output}", flush=True)


if __name__ == "__main__":
    main()
