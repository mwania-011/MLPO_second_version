"""Read-only official CIFAR-10 evaluation of validation-selected matched ablations.

Run only after run_matched_120epoch_ablations.py reports VALIDATION_SELECTION_COMPLETE.
Never trains or updates a receiver. Writes a separate fresh output directory.
"""
import argparse
import csv
import json
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch

import run_full_mlpo_recovery as full
import run_matched_120epoch_ablations as matched
import run_resnet_ablation as base
from models.receiver import Receiver
from training.data import MEAN, STD


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    run = Path(args.run).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing overwrite: {output}")
    if args.batch_size < 1:
        p.error("batch-size must be positive")
    if base.sha(checkpoint) != base.EXPECTED_SHA:
        raise RuntimeError("Frozen checkpoint SHA256 mismatch")
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    result = json.loads((run / "results.json").read_text(encoding="utf-8"))
    if result["status"] != "VALIDATION_SELECTION_COMPLETE":
        raise RuntimeError("Training campaign is not complete; refusing official test")
    if protocol["source_checkpoint_sha256"] != base.EXPECTED_SHA:
        raise RuntimeError("Training source SHA mismatch")
    expected = {(v, s) for v in matched.VARIANTS for s in protocol["arguments"]["seeds"]}
    rows = result["rows"]
    if len(rows) != len(expected) or {(r["variant"], r["seed"]) for r in rows} != expected:
        raise RuntimeError("Incomplete or duplicate variant/seed selection")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    model, hidden = full.load_model(checkpoint, device)
    ds = datasets.CIFAR10(str(Path(args.data_root).resolve()), train=False, download=False,
                          transform=transforms.Compose([transforms.ToTensor(),
                                                        transforms.Normalize(MEAN, STD)]))
    if len(ds) != 10000:
        raise RuntimeError("Official CIFAR-10 test set must have 10000 examples")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    output.mkdir(parents=True)
    test_rows = []
    seeds = protocol["arguments"]["seeds"]
    noise_seed = protocol["arguments"]["noise_seed"]
    for row in rows:
        variant, seed = row["variant"], row["seed"]
        selected = row["selected"]
        path = run / variant / f"seed_{seed}" / selected["candidate"] / "best_receiver.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (state["source_checkpoint_sha256"] != base.EXPECTED_SHA or
            state["variant"] != variant or state["seed"] != seed or
            state["candidate"] != selected["candidate"] or
            state["best_epoch"] != selected["best_epoch"]):
            raise RuntimeError(f"Selected checkpoint provenance mismatch: {path}")
        offset = seed - seeds[0]
        x, y = matched.extract_variant(model, loader, variant,
                                       noise_seed + 200006 + offset, device)
        head = Receiver(in_features=x.shape[1], hidden=hidden).to(device)
        head.load_state_dict(state["receiver"], strict=True)
        metrics = full.evaluate(head, x, y, device, args.batch_size)
        test_row = {"variant": variant, "seed": seed,
                    "candidate": selected["candidate"], "best_epoch": selected["best_epoch"],
                    "validation_accuracy": selected["val_accuracy"],
                    "test_accuracy": metrics["accuracy"], "test_correct": metrics["correct"],
                    "test_count": metrics["count"]}
        test_rows.append(test_row)
        full.write_json(output / "results.json", {"status": "IN_PROGRESS", "rows": test_rows})
        print(f"{variant} seed={seed} test_acc={100*metrics['accuracy']:.4f}% "
              f"correct={metrics['correct']}/{metrics['count']}", flush=True)
        del x, y, head
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if base.sha(checkpoint) != base.EXPECTED_SHA:
        raise RuntimeError("Frozen checkpoint changed")
    full.write_json(output / "results.json", {
        "status": "TEST_COMPLETE", "rows": test_rows,
        "source_checkpoint_sha256": base.EXPECTED_SHA,
        "training_run": str(run),
        "scope": "Official CIFAR-10 test utility only; reconstruction privacy not evaluated",
    })
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0]))
        w.writeheader()
        w.writerows(test_rows)
    print(f"TEST_COMPLETE: {output}", flush=True)


if __name__ == "__main__":
    main()
