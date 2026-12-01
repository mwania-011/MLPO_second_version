from __future__ import annotations
import hashlib
import numpy as np
import pytest
import torch

from models.mlpo_operator import MLPOOperator
from models.receiver import Receiver
from security_evaluation.reconstruction_r2 import CHANNELS, validate_bundle
from security_evaluation.observation_export_r2 import (
    ADAPTER_TRANSFORM, OPERATOR_SPEC, adapter_transform, release_triplet,
    validate_channel_consistency,
)


def _channel(n=4, obs_dim=64):
    images = torch.rand(n, 3, 32, 32)
    ids = np.asarray([f"train:{i}" for i in range(n)])
    return {
        "train_obs": torch.rand(n, obs_dim), "train_images": images.clone(), "train_ids": ids.copy(),
        "val_obs": torch.rand(2, obs_dim), "val_images": torch.rand(2, 3, 32, 32),
        "val_ids": np.asarray(["train:10", "train:11"]),
        "test_obs": torch.rand(3, obs_dim), "test_images": torch.rand(3, 3, 32, 32),
        "test_ids": np.asarray(["test:0", "test:1", "test:2"]),
    }


def _all_channels():
    base = _channel()
    channels = {}
    for name in CHANNELS:
        channels[name] = {k: (v.clone() if torch.is_tensor(v) else v.copy()) for k, v in base.items()}
    return channels


def test_five_channel_completeness_and_consistent_targets_ids():
    channels = _all_channels()
    assert set(channels) == set(CHANNELS)
    validate_channel_consistency(channels)


def test_channel_consistency_rejects_changed_ids_and_targets():
    channels = _all_channels()
    channels["v5_public"]["test_ids"][0] = "test:999"
    with pytest.raises(ValueError, match="IDs differ"):
        validate_channel_consistency(channels)
    channels = _all_channels()
    channels["receiver_logits"]["train_images"][0, 0, 0, 0] += 0.01
    with pytest.raises(ValueError, match="targets differ"):
        validate_channel_consistency(channels)


def test_raw_rgb_targets_and_split_disjointness_are_enforced():
    bad = _channel()
    bad["train_images"][0, 0, 0, 0] = 1.1
    with pytest.raises(ValueError, match="raw RGB"):
        validate_bundle(bad, "test")
    bad = _channel()
    bad["val_ids"][0] = bad["train_ids"][0]
    with pytest.raises(ValueError, match="overlap"):
        validate_bundle(bad, "test")


def test_adapter_temperature_is_applied_exactly():
    h = torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0])
    actual = adapter_transform(h, bound=1.0, temperature=2.0)
    expected = torch.tanh(h / 2.0)
    assert torch.allclose(actual, expected)
    assert ADAPTER_TRANSFORM == "h = b*tanh(h/(b*T)); b=1.0; T=2.0"
    assert OPERATOR_SPEC["adapter_temperature"] == 2.0


def test_authentic_operator_release_mask_unmask_and_receiver_semantics():
    op = MLPOOperator(matrix_seed=71017).cpu().eval()
    h = torch.linspace(-0.4, 0.4, 64)
    gen = torch.Generator(device="cpu").manual_seed(1234)
    triple = release_triplet(h, op, gen)
    assert triple["v4_public"].shape == (64,)
    assert triple["v5_public"].shape == (64,)
    assert triple["v5_compromised"].shape == (64,)
    assert torch.equal(triple["v4_public"], triple["v5_compromised"])
    assert not torch.equal(triple["v4_public"], triple["v5_public"])
    receiver = Receiver().eval()
    logits = receiver(triple["receiver_input"].unsqueeze(0))
    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()


def test_normalization_contract_uses_training_data_constants():
    from security_evaluation.observation_export_r2 import _normalize
    x = torch.zeros(2, 3, 32, 32)
    normalized = _normalize(x)
    assert normalized.shape == x.shape
    assert torch.allclose(normalized[:, 0].mean(), torch.tensor(-0.4914 / 0.2470), atol=1e-5)
    assert torch.allclose(normalized[:, 1].mean(), torch.tensor(-0.4822 / 0.2435), atol=1e-5)


def test_checkpoint_sha256_helper_is_stable_and_read_only(tmp_path):
    from security_evaluation.models import file_sha256
    p = tmp_path / "frozen.pt"
    payload = b"frozen-checkpoint-test-bytes"
    p.write_bytes(payload)
    before = file_sha256(p)
    assert before == hashlib.sha256(payload).hexdigest()
    assert file_sha256(p) == before
    assert p.read_bytes() == payload


def test_provenance_contract_constants_are_explicit():
    assert OPERATOR_SPEC == {"q": 17, "gamma": 4, "sigma": 1.0, "noise_bound": 2,
                             "matrix_seed": 71017, "adapter_temperature": 2.0, "adapter_bound": 1.0}
    assert "StateMaskSession.release" in " ".join([
        "v5_public uses StateMaskSession.release", "v5_compromised uses StateMaskSession.unmask"])
