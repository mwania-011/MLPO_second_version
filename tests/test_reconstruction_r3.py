import sys
import json
import random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
from torch import nn
from security_evaluation.reconstruction_r3 import (
    ResidualMLPDecoder, ConvDecoder, ObservationUNetDecoder, build_decoder,
    validate_channel_bundle, validate_r3_bundle, EXPECTED_OPERATOR, R3_CHANNELS,
    paired_bootstrap_summary, select_seed_by_validation, metric_summary,
)


@pytest.mark.parametrize("kind", ["residual_mlp", "conv", "observation_unet"])
def test_decoder_synthetic_forward_backward(kind):
    model = build_decoder(kind, 16)
    x = torch.randn(2, 16, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 3, 32, 32)
    assert torch.isfinite(y).all()
    loss = y.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def toy_channel(ntrain=4, nval=2, ntest=10000):
    def ids(prefix, n, start=0):
        return np.asarray([f"{prefix}:{i+start}" for i in range(n)])
    return {
        "train_obs": torch.randn(ntrain, 8), "val_obs": torch.randn(nval, 8),
        "test_obs": torch.randn(ntest, 8),
        "train_images": torch.rand(ntrain, 3, 32, 32),
        "val_images": torch.rand(nval, 3, 32, 32),
        "test_images": torch.rand(ntest, 3, 32, 32),
        "train_ids": ids("cifar10_train", ntrain, 0),
        "val_ids": ids("cifar10_train", nval, ntrain),
        "test_ids": ids("cifar10_test", ntest),
    }


def test_channel_rejects_train_test_leakage():
    c = toy_channel()
    c["test_ids"][0] = c["train_ids"][0]
    with pytest.raises(ValueError, match="duplicate|leakage|overlap"):
        validate_channel_bundle(c, "toy")


def test_channel_rejects_nonfinite_observation():
    c = toy_channel()
    c["train_obs"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        validate_channel_bundle(c, "toy")


def test_channel_rejects_wrong_test_partition_size():
    c = toy_channel(ntest=5)
    with pytest.raises(ValueError, match="10000"):
        validate_channel_bundle(c, "toy")


def test_bundle_rejects_wrong_operator():
    b = {"schema": "mlpo-reconstruction-r2-observation-bundle-v1",
         "channels": {}, "provenance": {"operator": {"q": 99}}}
    with pytest.raises(ValueError):
        validate_r3_bundle(b)


def test_output_architecture_names_are_strict():
    with pytest.raises(ValueError):
        build_decoder("mlp", 8)


@pytest.mark.parametrize("kind", ["residual_mlp", "conv", "observation_unet"])
@pytest.mark.parametrize("batch", [1, 2, 8])
def test_all_decoders_r3_input_dimension_and_optimizer_step(kind, batch):
    model = build_decoder(kind, 64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(batch, 64, requires_grad=True)
    target = torch.rand(batch, 3, 32, 32)
    y = model(x)
    assert y.shape == (batch, 3, 32, 32)
    assert torch.isfinite(y).all()
    assert y.min().item() >= 0 and y.max().item() <= 1
    loss = torch.nn.functional.mse_loss(y, target)
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True); loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    before = next(model.parameters()).detach().clone()
    opt.step()
    assert not torch.equal(before, next(model.parameters()).detach())


def test_unet_intermediate_channel_dimensions_are_correct():
    model = ObservationUNetDecoder(64, base=8, cond_dim=16)
    seen = {}
    handles = []
    for name in ("enc0", "enc1", "mid", "dec1", "dec2", "dec3"):
        block = getattr(model, name)
        handles.append(block.register_forward_pre_hook(
            lambda module, args, n=name: seen.__setitem__(n, tuple(args[0].shape))))
    y = model(torch.randn(2, 64))
    for handle in handles:
        handle.remove()
    assert seen == {
        "enc0": (2, 64, 4, 4), "enc1": (2, 64, 2, 2),
        "mid": (2, 32, 1, 1), "dec1": (2, 64, 2, 2),
        "dec2": (2, 112, 4, 4), "dec3": (2, 104, 8, 8),
    }
    assert y.shape == (2, 3, 32, 32)


def test_seed_selection_uses_validation_only_and_lowest_seed_for_ties():
    candidates = [
        {"seed": 20261019, "selected_val_mse": 0.2},
        {"seed": 20261017, "selected_val_mse": 0.1, "test_mse": -100000},
        {"seed": 20261018, "selected_val_mse": 0.1, "test_mse": 100000},
    ]
    winner = select_seed_by_validation(candidates)
    candidates[1]["test_mse"] = float("inf")
    candidates[2]["test_mse"] = float("-inf")
    assert select_seed_by_validation(candidates) == winner == 1


def test_seed_selection_rejects_nonfinite_validation_scores():
    with pytest.raises(ValueError, match="finite"):
        select_seed_by_validation([{"seed": 1, "selected_val_mse": float("nan")}])


def test_paired_bootstrap_zero_and_constant_differences():
    ids = np.asarray([f"cifar10_test:{i}" for i in range(20)])
    same = np.linspace(0, 1, 20)
    zero = paired_bootstrap_summary(ids, ids.copy(), same, same.copy(), seed=7, metric_name="mse")
    assert zero["mean_difference"] == 0
    assert zero["ci95_lower"] == zero["ci95_upper"] == 0
    shifted = paired_bootstrap_summary(ids, ids.copy(), same, same + 2, seed=7, metric_name="lpips_alex")
    assert shifted["mean_difference"] == pytest.approx(2)
    assert shifted["ci95_lower"] == pytest.approx(2)
    assert shifted["ci95_upper"] == pytest.approx(2)
    assert shifted["interpretation_direction"] == "higher_is_harder"


def test_paired_bootstrap_reproducible_and_direction_labels():
    ids = np.asarray([f"cifar10_test:{i}" for i in range(100)])
    a = np.linspace(.1, .9, 100); b = a + np.linspace(-.02, .03, 100)
    one = paired_bootstrap_summary(ids, ids.copy(), a, b, seed=20261017, metric_name="psnr_db")
    two = paired_bootstrap_summary(ids, ids.copy(), a, b, seed=20261017, metric_name="psnr_db")
    assert one == two
    assert one["bootstrap_replicates"] == 5000 and one["n_images"] == 100
    assert one["ci95_lower"] <= one["mean_difference"] <= one["ci95_upper"]
    assert one["interpretation_direction"] == "lower_is_harder"


@pytest.mark.parametrize("ids4,ids5,a,b", [
    (["a","b"], ["b","a"], [1,2], [1,2]),
    (["a","a"], ["a","a"], [1,2], [1,2]),
    (["a","b"], ["a","b"], [1], [1,2]),
    (["a","b"], ["a","b"], [1,float("nan")], [1,2]),
    (["a","b"], ["a","b"], [1,float("inf")], [1,2]),
])
def test_paired_bootstrap_rejects_bad_ids_or_values(ids4, ids5, a, b):
    with pytest.raises(ValueError):
        paired_bootstrap_summary(ids4, ids5, a, b, seed=1, metric_name="mse")


def test_metric_summary_returns_lpips_per_image_array():
    class FakeLPIPS(torch.nn.Module):
        def forward(self, a, b):
            return (a - b).abs().mean(dim=(1,2,3), keepdim=True)
    ref = torch.zeros(3, 3, 32, 32)
    pred = torch.ones_like(ref) * 0.25
    summary, arrays = metric_summary(ref, pred, device="cpu", lpips_model=FakeLPIPS())
    assert set(arrays) == {"mse", "psnr_db", "ssim", "lpips_alex"}
    assert len(arrays["lpips_alex"]) == 3
    assert summary["lpips_alex"]["n_images"] == 3


def test_train_one_has_no_test_partition_argument():
    import inspect
    from security_evaluation.reconstruction_r3 import train_one
    assert "test_x" not in inspect.signature(train_one).parameters
    assert "test_y" not in inspect.signature(train_one).parameters


def test_train_one_restores_validation_best_epoch(monkeypatch):
    import security_evaluation.reconstruction_r3 as r3

    class TinyDecoder(torch.nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(0.0))
        def forward(self, x):
            return torch.sigmoid(self.logit).expand(x.shape[0], 3, 32, 32)

    monkeypatch.setattr(r3, "build_decoder", lambda kind, input_dim: TinyDecoder(input_dim))
    train_x = torch.zeros(2, 64)
    train_y = torch.zeros(2, 3, 32, 32)
    val_x = torch.zeros(2, 64)
    val_y = torch.ones(2, 3, 32, 32)
    model, meta = r3.train_one("residual_mlp", train_x, train_y, val_x, val_y,
                               device="cpu", seed=20261017, epochs=3, batch_size=128)
    assert meta["selected_epoch"] == 1
    assert model.logit.item() == pytest.approx(-0.001, abs=2e-4)


def test_fixed_r3_experimental_settings_are_preserved():
    import json
    config_path = Path(__file__).resolve().parents[1] / "configs" / "reconstruction_r3.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg["channels"] == ["v4_public", "v5_public", "v5_compromised"]
    assert cfg["architectures"] == ["residual_mlp", "conv", "observation_unet"]
    assert cfg["attacker_seeds"] == [20261017, 20261018, 20261019, 20261020, 20261021]
    assert cfg["max_epochs"] == 40 and cfg["batch_size"] == 128
    assert cfg["optimizer"] == "Adam" and cfg["learning_rate"] == 0.001
    assert cfg["operator_specification"] == {
        "q": 17, "gamma": 4, "sigma": 1.0, "noise_bound": 2,
        "matrix_seed": 71017, "adapter_temperature": 2.0, "adapter_bound": 1.0,
    }
    assert cfg["bootstrap_replicates"] == 5000 and cfg["bootstrap_seed"] == 20261017


import security_evaluation.reconstruction_r3 as r3
import security_evaluation.reconstruction_r3_recovery as recovery
from security_evaluation.reconstruction_r3_recovery import (
    atomic_json, capture_rng_state, load_epoch_checkpoint, restore_rng_state,
    save_epoch_checkpoint, train_resumable, transition_manifest,
)

class TinyDecoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 3 * 32 * 32)
    def forward(self, x):
        return torch.sigmoid(self.linear(x)).reshape(-1, 3, 32, 32)


@pytest.fixture
def tiny_training(monkeypatch):
    monkeypatch.setattr(r3, "build_decoder", lambda kind, input_dim: TinyDecoder(input_dim))
    # More than one minibatch ensures DataLoader order and generator state matter.
    g = torch.Generator().manual_seed(91)
    return (torch.randn(130, 4, generator=g), torch.rand(130, 3, 32, 32, generator=g),
            torch.randn(6, 4, generator=g), torch.rand(6, 3, 32, 32, generator=g))


def ident(**overrides):
    d = {"code_revision": "test-revision", "config_sha256": "config-a",
         "bundle_sha256": "bundle-a", "stage_a_sha256": "stage-a",
         "stage_c_sha256": "stage-c", "condition": "v4_public",
         "architecture": "residual_mlp", "seed": 20261017,
         "epoch_budget": 3, "batch_size": 128, "optimizer": "Adam",
         "learning_rate": 0.001, "recovery_version": recovery.RECOVERY_VERSION}
    d.update(overrides)
    return d


def train(path, data, identity=None, resume=False, interrupt=None, seed=20261017, epochs=3):
    tx, ty, vx, vy = data
    return train_resumable("residual_mlp", tx, ty, vx, vy, device="cpu", seed=seed,
                           epochs=epochs, batch_size=128, learning_rate=0.001,
                           checkpoint_path=path, identity=identity or ident(seed=seed),
                           resume=resume, interrupt_after_epoch=interrupt)


def tensor_tree_equal(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(tensor_tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(tensor_tree_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def test_normal_uninterrupted_synthetic_training(tmp_path, tiny_training):
    model, meta = train(tmp_path / "full.pt", tiny_training)
    assert meta["completed_epoch"] == 3
    assert [x["epoch"] for x in meta["history"]] == [1, 2, 3]
    assert all(np.isfinite(x["train_mse"]) and np.isfinite(x["val_mse"]) for x in meta["history"])
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_interruption_after_completed_epoch_leaves_recoverable_checkpoint(tmp_path, tiny_training):
    path = tmp_path / "resume.pt"
    with pytest.raises(RuntimeError, match="synthetic interruption after completed epoch 1"):
        train(path, tiny_training, interrupt=1)
    state = load_epoch_checkpoint(path, expected_identity=ident())
    assert state["completed_epoch"] == 1
    assert len(state["history"]) == 1
    assert state["optimizer_state"] and state["rng_state"]


def test_resume_starts_at_next_unfinished_epoch(tmp_path, tiny_training):
    path = tmp_path / "resume.pt"
    with pytest.raises(RuntimeError, match="completed epoch 1"):
        train(path, tiny_training, interrupt=1)
    _, meta = train(path, tiny_training, resume=True)
    assert [x["epoch"] for x in meta["history"]] == [1, 2, 3]


def test_resumed_final_weights_equal_uninterrupted_weights(tmp_path, tiny_training):
    full_path, resumed_path = tmp_path / "full.pt", tmp_path / "resume.pt"
    train(full_path, tiny_training)
    with pytest.raises(RuntimeError):
        train(resumed_path, tiny_training, interrupt=1)
    train(resumed_path, tiny_training, resume=True)
    a = load_epoch_checkpoint(full_path, expected_identity=ident())
    b = load_epoch_checkpoint(resumed_path, expected_identity=ident())
    assert tensor_tree_equal(a["best_model_state"], b["best_model_state"])
    assert tensor_tree_equal(a["model_state"], b["model_state"])


def test_resumed_validation_history_exactly_matches_uninterrupted(tmp_path, tiny_training):
    full, resumed = tmp_path / "full.pt", tmp_path / "resume.pt"
    _, a = train(full, tiny_training)
    with pytest.raises(RuntimeError):
        train(resumed, tiny_training, interrupt=1)
    _, b = train(resumed, tiny_training, resume=True)
    assert a["history"] == b["history"]


def test_optimizer_state_is_restored_exactly(tmp_path, tiny_training):
    full, resumed = tmp_path / "full.pt", tmp_path / "resume.pt"
    train(full, tiny_training)
    with pytest.raises(RuntimeError):
        train(resumed, tiny_training, interrupt=1)
    train(resumed, tiny_training, resume=True)
    a = load_epoch_checkpoint(full, expected_identity=ident())
    b = load_epoch_checkpoint(resumed, expected_identity=ident())
    assert tensor_tree_equal(a["optimizer_state"], b["optimizer_state"])


def test_python_numpy_torch_and_loader_rng_states_restore(tmp_path):
    g = torch.Generator().manual_seed(8)
    random.seed(8); np.random.seed(8); torch.manual_seed(8)
    state = capture_rng_state(g)
    expected = (random.random(), np.random.rand(), torch.rand(4), torch.randperm(20, generator=g))
    random.seed(101); np.random.seed(101); torch.manual_seed(101); g.manual_seed(101)
    restore_rng_state(state, g)
    actual = (random.random(), np.random.rand(), torch.rand(4), torch.randperm(20, generator=g))
    assert expected[0:2] == actual[0:2]
    assert torch.equal(expected[2], actual[2]) and torch.equal(expected[3], actual[3])


def test_dataloader_shuffle_order_restored_through_resume(tmp_path, tiny_training):
    full, resumed = tmp_path / "full.pt", tmp_path / "resume.pt"
    _, a = train(full, tiny_training)
    with pytest.raises(RuntimeError):
        train(resumed, tiny_training, interrupt=1)
    _, b = train(resumed, tiny_training, resume=True)
    assert a["history"] == b["history"]


def test_atomic_checkpoint_write_failure_preserves_previous_checkpoint(tmp_path, tiny_training, monkeypatch):
    path = tmp_path / "atomic.pt"
    train(path, tiny_training, epochs=1)
    before = path.read_bytes()
    tx, ty, vx, vy = tiny_training
    model = TinyDecoder(4)
    optimizer = torch.optim.Adam(model.parameters())
    best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    monkeypatch.setattr(recovery.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("injected replace failure")))
    with pytest.raises(OSError, match="injected"):
        save_epoch_checkpoint(path, model=model, optimizer=optimizer, completed_epoch=1,
                              best_val_mse=0.5, best_epoch=1, best_model_state=best,
                              history=[{"epoch": 1, "train_mse": 1.0, "val_mse": 0.5}],
                              rng_state=capture_rng_state(torch.Generator().manual_seed(1)), identity=ident(epoch_budget=1))
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_corrupted_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "bad.pt"; path.write_bytes(b"not a torch checkpoint")
    with pytest.raises(RuntimeError, match="corrupted"):
        load_epoch_checkpoint(path, expected_identity=ident())


def test_configuration_mismatch_is_rejected_on_resume(tmp_path, tiny_training):
    path = tmp_path / "run.pt"
    with pytest.raises(RuntimeError):
        train(path, tiny_training, interrupt=1)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        train(path, tiny_training, resume=True, identity=ident(config_sha256="different"))


def test_frozen_input_hash_mismatch_is_rejected_on_resume(tmp_path, tiny_training):
    path = tmp_path / "run.pt"
    with pytest.raises(RuntimeError):
        train(path, tiny_training, interrupt=1)
    with pytest.raises(RuntimeError, match="identity mismatch"):
        train(path, tiny_training, resume=True, identity=ident(bundle_sha256="tampered-bundle"))


def test_completed_run_cannot_transition_back_to_running():
    manifest = {"runs": {"r": {"state": "COMPLETED", "timestamps": {}}}}
    with pytest.raises(RuntimeError, match="invalid manifest transition"):
        transition_manifest(manifest, "r", "RUNNING")


def test_resume_does_not_duplicate_epoch_or_metric_history(tmp_path, tiny_training):
    path = tmp_path / "run.pt"
    with pytest.raises(RuntimeError):
        train(path, tiny_training, interrupt=2)
    _, meta = train(path, tiny_training, resume=True)
    assert len(meta["history"]) == 3
    assert [r["epoch"] for r in meta["history"]] == [1, 2, 3]


def test_attacker_seed_identity_isolated_across_runs(tmp_path, tiny_training):
    a_path, b_path = tmp_path / "seed_a.pt", tmp_path / "seed_b.pt"
    _, a = train(a_path, tiny_training, seed=20261017, epochs=1)
    _, b = train(b_path, tiny_training, seed=20261018, epochs=1)
    assert a["seed"] == 20261017 and b["seed"] == 20261018
    with pytest.raises(RuntimeError, match="identity mismatch"):
        load_epoch_checkpoint(a_path, expected_identity=ident(seed=20261018, epoch_budget=1))


def test_validation_only_selection_is_preserved_after_resume(tmp_path, tiny_training):
    path = tmp_path / "run.pt"
    with pytest.raises(RuntimeError):
        train(path, tiny_training, interrupt=1)
    _, meta = train(path, tiny_training, resume=True)
    vals = [row["val_mse"] for row in meta["history"]]
    assert meta["selected_epoch"] == int(np.argmin(vals)) + 1
    assert meta["selected_val_mse"] == min(vals)


def test_runner_records_selection_before_first_test_tensor_access():
    runner = (ROOT / "scripts" / "run_reconstruction_r3.py").read_text(encoding="utf-8")
    assert runner.index("atomic_json(selection_path, selection_doc)") < runner.index('test_images = torch.as_tensor(ch0["test_images"])')
    assert "train_resumable(" in runner
    assert "train_one(" not in runner


def test_recovery_checkpoint_contains_provenance_and_rng_fields(tmp_path, tiny_training):
    path = tmp_path / "run.pt"
    with pytest.raises(RuntimeError):
        train(path, tiny_training, interrupt=1)
    state = load_epoch_checkpoint(path, expected_identity=ident())
    assert state["identity"]["bundle_sha256"] == "bundle-a"
    assert state["identity"]["stage_a_sha256"] == "stage-a"
    assert state["identity"]["stage_c_sha256"] == "stage-c"
    assert set(state["rng_state"]) == {"python", "numpy", "torch_cpu", "torch_cuda", "loader_generator"}


def test_completed_run_resume_directory_is_rejected(tmp_path):
    output = tmp_path / "completed"
    output.mkdir()
    (output / "run_manifest.json").write_text(
        json.dumps({"status": "COMPLETED", "runs": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="finalized successful"):
        recovery.validate_resume_directory(output)


def test_successful_results_protect_run_even_if_manifest_update_was_interrupted(tmp_path):
    output = tmp_path / "half_finalized"
    output.mkdir()
    (output / "run_manifest.json").write_text(
        json.dumps({"status": "INCOMPLETE", "runs": {}}), encoding="utf-8")
    (output / "results.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="finalized successful"):
        recovery.validate_resume_directory(output)


def test_runner_and_smoke_sources_compile_without_execution():
    for relative in ("scripts/run_reconstruction_r3.py", "scripts/smoke_test_reconstruction_r3.py"):
        source_path = ROOT / relative
        compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec")


def test_resume_after_last_epoch_before_metadata_recovers_without_retraining(tmp_path, tiny_training):
    path = tmp_path / "last_epoch.pt"
    identity = ident(epoch_budget=1)
    with pytest.raises(RuntimeError, match="completed epoch 1"):
        train(path, tiny_training, identity=identity, interrupt=1, epochs=1)
    _, meta = train(path, tiny_training, identity=identity, resume=True, epochs=1)
    assert meta["completed_epoch"] == 1
    assert len(meta["history"]) == 1
