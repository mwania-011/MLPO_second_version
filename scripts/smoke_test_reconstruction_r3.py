"""Isolated synthetic CUDA smoke test for R3 recovery; never loads R2 or official data."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from security_evaluation.reconstruction_r3_recovery import atomic_json, train_resumable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default=None,
                   help="fresh directory under results_r3; default uses a timestamp")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; smoke test will not fall back to CPU")
    root = (ROOT / "results_r3").resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.output_dir:
        out = Path(args.output_dir)
        out = out.resolve() if out.is_absolute() else (ROOT / out).resolve()
    else:
        out = root / time.strftime("smoke_recovery_%Y%m%d_%H%M%S")
    if out == root or root not in out.parents:
        raise RuntimeError(f"smoke output must be a child of {root}")
    if out.exists():
        raise FileExistsError(f"refusing existing smoke-test directory: {out}")
    out.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(20261026)
    # Small synthetic tensors only; no frozen bundle, CIFAR files, labels, or test partition.
    train_x = torch.randn(32, 64)
    train_y = torch.rand(32, 3, 32, 32)
    val_x = torch.randn(8, 64)
    val_y = torch.rand(8, 3, 32, 32)
    report = {"mode": "SYNTHETIC_CUDA_SMOKE_ONLY", "confirmatory": False,
              "official_test_evaluation": False, "frozen_bundle_loaded": False,
              "max_epochs": 2, "batch_size": 128, "device": torch.cuda.get_device_name(0),
              "architectures": {}}
    for arch in ("residual_mlp", "conv", "observation_unet"):
        torch.cuda.reset_peak_memory_stats()
        checkpoint = out / arch / "epoch_checkpoint.pt"
        identity = {
            "code_revision": "patch2-compatible-v1", "recovery_version": "mlpo-r3-recovery-v1",
            "config_sha256": "synthetic-smoke-config-v1",
            "bundle_sha256": "SYNTHETIC_ONLY", "stage_a_sha256": "NOT_USED", "stage_c_sha256": "NOT_USED",
            "condition": "synthetic_smoke", "architecture": arch, "seed": 20261026,
            "epoch_budget": 2, "batch_size": 128, "optimizer": "Adam", "learning_rate": 0.001,
        }
        try:
            train_resumable(arch, train_x, train_y, val_x, val_y, device="cuda",
                            seed=20261026, epochs=2, batch_size=128, learning_rate=0.001,
                            checkpoint_path=checkpoint, identity=identity, resume=False,
                            interrupt_after_epoch=1)
            raise AssertionError("synthetic interruption was not triggered")
        except RuntimeError as exc:
            if "synthetic interruption after completed epoch 1" not in str(exc):
                raise
        if not checkpoint.is_file():
            raise AssertionError(f"{arch}: epoch checkpoint missing after interruption")
        model, meta = train_resumable(
            arch, train_x, train_y, val_x, val_y, device="cuda", seed=20261026,
            epochs=2, batch_size=128, learning_rate=0.001, checkpoint_path=checkpoint,
            identity=identity, resume=True)
        if meta["completed_epoch"] != 2 or len(meta["history"]) != 2:
            raise AssertionError(f"{arch}: expected continuation through epoch 2")
        if not all(torch.isfinite(torch.tensor(row[k])) for row in meta["history"] for k in ("train_mse", "val_mse")):
            raise AssertionError(f"{arch}: nonfinite losses")
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise AssertionError(f"{arch}: nonfinite final model")
        report["architectures"][arch] = {
            "completed_epoch": meta["completed_epoch"], "selected_epoch": meta["selected_epoch"],
            "selected_val_mse": meta["selected_val_mse"], "history": meta["history"],
            "checkpoint_size_bytes": meta["checkpoint_size_bytes"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        del model
        torch.cuda.empty_cache()
        report["architectures"][arch]["allocated_after_cleanup_bytes"] = torch.cuda.memory_allocated()
        if report["architectures"][arch]["allocated_after_cleanup_bytes"] > 64 * 1024 * 1024:
            raise AssertionError(f"{arch}: unexpected GPU allocation remains after cleanup")
    report["status"] = "PASS"
    atomic_json(out / "smoke_report.json", report)
    print(json.dumps({"status": "PASS", "output_dir": str(out), "report": str(out / "smoke_report.json"),
                      "confirmatory": False, "official_test_evaluation": False,
                      "architectures": list(report["architectures"])}, indent=2))


if __name__ == "__main__":
    main()
