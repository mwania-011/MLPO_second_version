"""Fault-tolerant, epoch-boundary recovery for MLPO R3.

Checkpoints are trusted only when their identity, frozen-input hashes, fixed training
budget, and compatibility version match exactly. R3 outputs must remain under results_r3.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

RECOVERY_VERSION = "mlpo-r3-recovery-v1"
ALLOWED_STATES = {
    "PENDING": {"RUNNING", "FAILED"},
    "RUNNING": {"INTERRUPTED", "TRAINED", "FAILED"},
    "INTERRUPTED": {"RUNNING", "FAILED"},
    "TRAINED": {"SELECTED", "COMPLETED", "FAILED"},
    "SELECTED": {"EVALUATED", "FAILED"},
    "EVALUATED": {"COMPLETED", "FAILED"},
    "COMPLETED": set(),
    "FAILED": {"RUNNING"},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_bytes(path: Path, payload: bytes) -> None:
    """Write beside destination, fsync, then atomic replace; old file survives failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            dfd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_json(path: Path, value: Any) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def capture_rng_state(loader_generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": loader_generator.get_state(),
    }


def restore_rng_state(state: dict, loader_generator: torch.Generator) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda", "loader_generator"}
    if set(state) != required:
        raise ValueError("checkpoint RNG state fields are incomplete or unexpected")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count differs from the saved RNG state")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    loader_generator.set_state(state["loader_generator"].cpu())


def validate_resume_identity(saved: dict, expected: dict) -> None:
    if saved.get("recovery_version") != RECOVERY_VERSION:
        raise RuntimeError("incompatible checkpoint recovery version")
    if saved.get("identity_hash") != canonical_hash(expected):
        fields = sorted(set(saved.get("identity", {})) | set(expected))
        mismatches = [k for k in fields if saved.get("identity", {}).get(k) != expected.get(k)]
        raise RuntimeError("resume identity mismatch: " + ", ".join(mismatches or ["identity hash"]))


def save_epoch_checkpoint(path: Path, *, model, optimizer, completed_epoch: int,
                          best_val_mse: float, best_epoch: int, best_model_state: dict,
                          history: list, rng_state: dict, identity: dict) -> None:
    if completed_epoch < 1 or best_epoch < 1 or not np.isfinite(best_val_mse):
        raise ValueError("checkpoint epoch and validation score must be valid")
    state = {
        "recovery_version": RECOVERY_VERSION, "identity": identity,
        "identity_hash": canonical_hash(identity), "completed_epoch": int(completed_epoch),
        "best_val_mse": float(best_val_mse), "best_epoch": int(best_epoch),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "best_model_state": {k: v.detach().cpu() for k, v in best_model_state.items()},
        "history": history, "rng_state": rng_state, "saved_at": utc_now(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        torch.save(state, tmp)
        with tmp.open("rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_epoch_checkpoint(path: Path, *, expected_identity: dict, map_location="cpu") -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"resume checkpoint missing: {path}")
    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"corrupted or unreadable resume checkpoint: {path}") from exc
    if not isinstance(state, dict):
        raise RuntimeError("resume checkpoint must be a mapping")
    validate_resume_identity(state, expected_identity)
    required = {"completed_epoch", "best_val_mse", "best_epoch", "model_state",
                "optimizer_state", "best_model_state", "history", "rng_state"}
    if not required.issubset(state):
        raise RuntimeError("resume checkpoint is missing required recovery state")
    if not isinstance(state["history"], list) or len(state["history"]) != state["completed_epoch"]:
        raise RuntimeError("checkpoint history does not match its completed epoch")
    if not np.isfinite(float(state["best_val_mse"])) or not 1 <= int(state["best_epoch"]) <= int(state["completed_epoch"]):
        raise RuntimeError("checkpoint validation-selection state is invalid")
    return state


def validate_resume_directory(output_dir: Path) -> dict:
    """Return an existing incomplete manifest; reject missing or finalized runs."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "run_manifest.json"
    if not output_dir.is_dir() or not manifest_path.is_file():
        raise RuntimeError("--resume requires an existing run directory with run_manifest.json")
    result_path = output_dir / "results.json"
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            result = {}
        if result.get("status") == "PASS":
            raise RuntimeError("refusing to resume a finalized successful R3 run")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") in {"COMPLETED", "PASS"}:
        raise RuntimeError("refusing to resume a finalized successful R3 run")
    if not isinstance(manifest.get("runs"), dict):
        raise RuntimeError("run manifest has no attacker-state mapping")
    return manifest


def transition_manifest(manifest: dict, key: str, new_state: str, **fields) -> dict:
    if new_state not in ALLOWED_STATES:
        raise ValueError(f"unknown manifest state {new_state}")
    runs = manifest.setdefault("runs", {})
    item = runs.setdefault(key, {"state": "PENDING", "timestamps": {}})
    old = item["state"]
    if old != new_state and new_state not in ALLOWED_STATES[old]:
        raise RuntimeError(f"invalid manifest transition {old} -> {new_state} for {key}")
    item["state"] = new_state
    item["timestamps"].setdefault("created", utc_now())
    item["timestamps"][new_state.lower()] = utc_now()
    item.update(fields)
    manifest["updated_at"] = utc_now()
    return manifest


def train_resumable(kind: str, train_x: torch.Tensor, train_y: torch.Tensor,
                    val_x: torch.Tensor, val_y: torch.Tensor, *, device: str,
                    seed: int, epochs: int, batch_size: int, learning_rate: float,
                    checkpoint_path: Path, identity: dict, resume: bool = False,
                    interrupt_after_epoch: int | None = None) -> tuple[torch.nn.Module, dict]:
    """Train with durable epoch-boundary checkpoints and exact loader/RNG restoration."""
    from security_evaluation.reconstruction_r3 import build_decoder, seed_everything

    if not 1 <= epochs <= 40 or batch_size != 128 or learning_rate != 0.001:
        raise ValueError("R3 fixed budget requires epochs<=40, batch_size=128, learning_rate=0.001")
    if resume and not checkpoint_path.is_file():
        raise FileNotFoundError(f"--resume requires an existing checkpoint: {checkpoint_path}")
    seed_everything(seed)
    model = build_decoder(kind, int(train_x.shape[1])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(train_x.float(), train_y.float()),
                        batch_size=batch_size, shuffle=True, drop_last=False,
                        num_workers=0, generator=loader_generator)
    best_val, best_epoch, best_state, history, start_epoch = float("inf"), 0, None, [], 0
    if resume:
        state = load_epoch_checkpoint(checkpoint_path, expected_identity=identity)
        if int(state["completed_epoch"]) > epochs:
            raise RuntimeError("checkpoint epoch exceeds the configured epoch budget")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        best_val, best_epoch = float(state["best_val_mse"]), int(state["best_epoch"])
        best_state = {k: v.detach().cpu().clone() for k, v in state["best_model_state"].items()}
        history, start_epoch = list(state["history"]), int(state["completed_epoch"])
        restore_rng_state(state["rng_state"], loader_generator)
    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().item()))
        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(val_x), batch_size):
                xb = val_x[start:start+batch_size].to(device).float()
                yb = val_y[start:start+batch_size].to(device).float()
                loss_sum = F.mse_loss(model(xb), yb, reduction="sum")
                val_sum += float(loss_sum.item())
                val_n += yb.numel()
        val_mse = val_sum / val_n
        history.append({"epoch": epoch, "train_mse": float(np.mean(batch_losses)), "val_mse": val_mse})
        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        save_epoch_checkpoint(checkpoint_path, model=model, optimizer=optimizer, completed_epoch=epoch,
                              best_val_mse=best_val, best_epoch=best_epoch, best_model_state=best_state,
                              history=history, rng_state=capture_rng_state(loader_generator), identity=identity)
        if interrupt_after_epoch == epoch:
            raise RuntimeError(f"synthetic interruption after completed epoch {epoch}")
    model.load_state_dict(best_state, strict=True)
    return model, {"seed": int(seed), "selected_epoch": int(best_epoch),
                   "selected_val_mse": float(best_val), "epochs_requested": int(epochs),
                   "history": history, "completed_epoch": int(epochs),
                   "checkpoint_path": str(checkpoint_path), "checkpoint_size_bytes": int(checkpoint_path.stat().st_size)}
