"""Synthetic CPU-only tests for Phase 2B fail-closed public observations."""
import copy
import numpy as np
import pytest
import torch
from security_evaluation.phase2b import tasks, validate_public_pair, validation_per_image_mse, atomic_checkpoint
from security_evaluation.phase2_protocol import validate_plan
import json
from pathlib import Path

PLAN = json.loads(Path("configs/phase2_confirmatory.json").read_text(encoding="utf-8"))

def fake_bundle():
    train_images = torch.zeros(1, 3, 32, 32).expand(45000, -1, -1, -1)
    val_images = torch.zeros(1, 3, 32, 32).expand(5000, -1, -1, -1)
    train_obs = torch.zeros(1, 64).expand(45000, -1)
    val_obs = torch.zeros(1, 64).expand(5000, -1)
    def channel():
        return {
            "train_ids": np.arange(45000),
            "val_ids": np.arange(45000, 50000),
            "train_images": train_images,
            "val_images": val_images,
            "train_obs": train_obs,
            "val_obs": val_obs,
        }
    return {"schema": "mlpo-reconstruction-r2-observation-bundle-v1",
            "channels": {"v4_public": channel(), "v5_public": channel()}}

def test_approved_task_enumeration_does_not_change_frozen_plan():
    plan = copy.deepcopy(PLAN)
    plan["status"] = "APPROVED_GPU_TRAINING"
    assert len(tasks(plan)) == 12
    assert PLAN["status"] == "NOT_APPROVED_NO_GPU_TRAINING"
    with pytest.raises(ValueError):
        validate_plan(plan)

def test_synthetic_pair_passes():
    assert validate_public_pair(fake_bundle(), PLAN)

def test_reordered_ids_fail_closed():
    bundle = fake_bundle()
    bundle["channels"]["v5_public"]["val_ids"] = np.arange(49999, 44999, -1)
    with pytest.raises(ValueError, match="ID alignment"):
        validate_public_pair(bundle, PLAN)

def test_changed_targets_fail_closed():
    bundle = fake_bundle()
    bundle["channels"]["v5_public"]["val_images"] = bundle["channels"]["v5_public"]["val_images"].clone()
    bundle["channels"]["v5_public"]["val_images"][0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="target alignment"):
        validate_public_pair(bundle, PLAN)

def test_nonfinite_public_observations_fail_closed():
    bundle = fake_bundle()
    bundle["channels"]["v5_public"]["train_obs"] = bundle["channels"]["v5_public"]["train_obs"].clone()
    bundle["channels"]["v5_public"]["train_obs"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="invalid public"):
        validate_public_pair(bundle, PLAN)

def test_overlapping_splits_fail_closed():
    bundle = fake_bundle()
    for channel in bundle["channels"].values():
        channel["val_ids"][0] = 0
    with pytest.raises(ValueError, match="overlap"):
        validate_public_pair(bundle, PLAN)

def test_test_keys_never_needed():
    bundle = fake_bundle()
    assert validate_public_pair(bundle, PLAN)

def test_per_image_validation_mse_cpu():
    class ConstantDecoder(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(len(x), 3, 32, 32, device=x.device)
    x = torch.zeros(3, 64)
    y = torch.stack([torch.zeros(3, 32, 32),
                     torch.ones(3, 32, 32),
                     torch.full((3, 32, 32), 0.5)])
    errors = validation_per_image_mse(ConstantDecoder(), x, y, device="cpu", batch_size=2)
    assert errors == pytest.approx([0.0, 1.0, 0.25])

def test_checkpoint_no_overwrite(tmp_path):
    path = tmp_path / "selected.pt"
    atomic_checkpoint(path, {"weights": torch.ones(2)})
    with pytest.raises(FileExistsError):
        atomic_checkpoint(path, {"weights": torch.zeros(2)})
    assert torch.equal(torch.load(path, weights_only=True)["weights"], torch.ones(2))
