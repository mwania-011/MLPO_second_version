"""Guard the Stage C stability ablation against accidental protocol drift."""
import json
from pathlib import Path

import torch
from torch import nn

from training.train_stage_c_bounded import ProtectedModel, configure_encoder_epoch, module_gradient_norms, clip_module_gradients, clip_global_gradients, validation_release_diagnostics, single_release_validation, snapshot_module_parameters, module_parameter_update_stats, representation_diagnostics, audit_initialization_bundle, audit_encoder_artifact, load_experiment_config

ROOT = Path(__file__).resolve().parents[1]


def test_stage_c_stability_config_changes_only_declared_hyperparameters():
    baseline = json.loads((ROOT / "configs/stage_c_bounded.json").read_text())
    proposed = json.loads((ROOT / "configs/stage_c_stability_v2.json").read_text())
    allowed = {"output_dir", "adapter_lr", "receiver_lr", "gradient_clip_norm"}
    assert {key for key in baseline if baseline[key] != proposed[key]} == allowed
    assert set(baseline) == set(proposed)
    assert proposed["encoder_freeze_epochs"] == 5
    assert 0 < proposed["encoder_freeze_epochs"] < proposed["epochs"]
    assert proposed["encoder_lr"] == 1e-5
    assert proposed["adapter_lr"] == 3e-5
    assert proposed["receiver_lr"] == 1e-4
    assert proposed["gradient_clip_norm"] == 0.5
    assert proposed["adapter_bound"] == baseline["adapter_bound"] == 1.0


class PassThroughOperator(nn.Module):
    def forward(self, h, generator=None):
        return h


def test_frozen_encoder_batchnorm_statistics_do_not_change():
    encoder = nn.Sequential(nn.BatchNorm1d(3))
    model = ProtectedModel(encoder, nn.Identity(), PassThroughOperator(), nn.Identity())
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.encoder.eval()
    before = encoder[0].running_mean.detach().clone()
    model(torch.full((4, 3), 8.0))
    torch.testing.assert_close(encoder[0].running_mean, before)


def test_encoder_unfreezes_without_updating_batchnorm_statistics():
    encoder = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
    model = ProtectedModel(encoder, nn.Identity(), PassThroughOperator(), nn.Identity())
    model.train()
    assert not configure_encoder_epoch(model, 'C', epoch=4, freeze_epochs=5)
    assert not any(p.requires_grad for p in encoder.parameters())
    assert not encoder[1].training
    model.train()
    assert configure_encoder_epoch(model, 'C', epoch=5, freeze_epochs=5)
    assert all(p.requires_grad for p in encoder.parameters())
    assert encoder[0].training
    assert not encoder[1].training
    before = encoder[1].running_mean.clone()
    model(torch.full((4, 3), 8.0)).sum().backward()
    torch.testing.assert_close(encoder[1].running_mean, before)
    assert encoder[0].weight.grad is not None
    assert encoder[1].weight.grad is not None


def test_encoder_batchnorm_updates_can_be_explicitly_enabled():
    encoder = nn.Sequential(nn.BatchNorm1d(3))
    model = ProtectedModel(encoder, nn.Identity(), PassThroughOperator(), nn.Identity())
    model.train()
    assert configure_encoder_epoch(model, 'C', epoch=5, freeze_epochs=5, encoder_bn_eval=False)
    assert encoder[0].training
    before = encoder[0].running_mean.clone()
    model(torch.full((4, 3), 8.0))
    assert not torch.equal(encoder[0].running_mean, before)


def test_stage_b_encoder_stays_in_eval_mode():
    encoder = nn.Sequential(nn.BatchNorm1d(3))
    model = ProtectedModel(encoder, nn.Identity(), PassThroughOperator(), nn.Identity())
    model.train()
    assert not configure_encoder_epoch(model, 'B1', epoch=0)
    assert not encoder.training


def test_module_gradient_norms_are_preclip_and_isolated():
    encoder = nn.Linear(2, 2, bias=False)
    adapter = nn.Linear(2, 2, bias=False)
    receiver = nn.Linear(2, 1, bias=False)
    model = ProtectedModel(encoder, adapter, PassThroughOperator(), receiver)
    for name, module in [('encoder', encoder), ('adapter', adapter), ('receiver', receiver)]:
        for parameter in module.parameters():
            parameter.grad = torch.full_like(parameter, {'encoder': 3., 'adapter': 4., 'receiver': 5.}[name])
    norms = module_gradient_norms(model)
    assert norms['encoder'] == 6.
    assert norms['adapter'] == 8.
    assert abs(norms['receiver'] - (50 ** .5)) < 1e-5
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    assert module_gradient_norms(model)['encoder'] < norms['encoder']


def test_module_gradient_norms_handle_frozen_and_missing_gradients():
    model = ProtectedModel(nn.Linear(2, 2), nn.Linear(2, 2),
                           PassThroughOperator(), nn.Linear(2, 1))
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model(torch.ones(3, 2)).sum().backward()
    norms = module_gradient_norms(model)
    assert norms['encoder'] == 0.
    assert norms['adapter'] > 0.
    assert norms['receiver'] > 0.


def test_per_module_clipping_does_not_suppress_smaller_gradients():
    model = ProtectedModel(
        nn.Linear(2, 2, bias=False),
        nn.Linear(2, 2, bias=False),
        PassThroughOperator(),
        nn.Linear(2, 1, bias=False),
    )
    model.encoder.weight.grad = torch.full_like(model.encoder.weight, 50.)
    model.adapter.weight.grad = torch.full_like(model.adapter.weight, 0.1)
    model.receiver.weight.grad = torch.full_like(model.receiver.weight, 0.2)
    adapter_before = model.adapter.weight.grad.clone()
    receiver_before = model.receiver.weight.grad.clone()
    preclip = module_gradient_norms(model)
    returned = clip_module_gradients(model, 1.0)
    assert returned == preclip
    assert module_gradient_norms(model)['encoder'] <= 1.00001
    torch.testing.assert_close(model.adapter.weight.grad, adapter_before)
    torch.testing.assert_close(model.receiver.weight.grad, receiver_before)


def test_per_module_clipping_caps_each_large_module_independently():
    model = ProtectedModel(
        nn.Linear(2, 2, bias=False),
        nn.Linear(2, 2, bias=False),
        PassThroughOperator(),
        nn.Linear(2, 1, bias=False),
    )
    for module in (model.encoder, model.adapter, model.receiver):
        module.weight.grad = torch.full_like(module.weight, 10.)
    before = module_gradient_norms(model)
    clip_module_gradients(model, 1.0)
    after = module_gradient_norms(model)
    assert all(before[name] > 1 for name in before)
    assert all(0.999 < after[name] <= 1.00001 for name in after)


def test_per_module_clipping_handles_frozen_encoder():
    model = ProtectedModel(
        nn.Linear(2, 2), nn.Linear(2, 2),
        PassThroughOperator(), nn.Linear(2, 1),
    )
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model(torch.ones(3, 2)).sum().backward()
    norms = clip_module_gradients(model, 1.0)
    assert norms['encoder'] == 0.
    assert norms['adapter'] > 0.
    assert norms['receiver'] > 0.
    assert all(value <= 1.00001 for value in module_gradient_norms(model).values())


def test_global_clipping_scales_all_modules_together():
    model = ProtectedModel(nn.Linear(2, 2, bias=False),
                           nn.Linear(2, 2, bias=False),
                           PassThroughOperator(), nn.Linear(2, 1, bias=False))
    model.encoder.weight.grad = torch.full_like(model.encoder.weight, 50.)
    model.adapter.weight.grad = torch.full_like(model.adapter.weight, 0.1)
    model.receiver.weight.grad = torch.full_like(model.receiver.weight, 0.2)
    before = module_gradient_norms(model)
    returned = clip_global_gradients(model, 1.0)
    after = module_gradient_norms(model)
    assert returned > 1.
    assert all(after[name] < before[name] for name in before)
    assert abs(sum(v*v for v in after.values())**0.5 - 1.) < 1e-5


def test_multirelease_validation_is_seeded_and_does_not_change_parameters():
    from torch.utils.data import DataLoader, TensorDataset

    class NoisyOperator(nn.Module):
        def forward(self, h, generator=None):
            noise = torch.randn(h.shape, generator=generator, device='cpu').to(h.device)
            return h + noise

    model = ProtectedModel(nn.Linear(2, 2), nn.Linear(2, 2),
                           NoisyOperator(), nn.Linear(2, 2))
    loader = DataLoader(TensorDataset(torch.randn(12, 2), torch.arange(12) % 2),
                        batch_size=4, shuffle=False)
    model.eval()
    before = [p.detach().clone() for p in model.parameters()]
    a = validation_release_diagnostics(model, loader, torch.device('cpu'),
                                       nn.CrossEntropyLoss(), 3, 123)
    b = validation_release_diagnostics(model, loader, torch.device('cpu'),
                                       nn.CrossEntropyLoss(), 3, 123)
    assert a == b
    assert len(a['release_accuracies']) == 3
    assert 'modal_predictions' not in a
    for old, new in zip(before, model.parameters()):
        torch.testing.assert_close(old, new)


def test_multirelease_validation_rejects_invalid_release_count():
    import pytest
    for invalid in (1, -1, 2.5, True):
        with pytest.raises(ValueError):
            validation_release_diagnostics(None, None, None, None, invalid, 1)


def test_multirelease_diagnostics_preserve_global_rng_states():
    import random
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset

    class GlobalRNGOperator(nn.Module):
        def forward(self, h, generator=None):
            # Deliberately exercise both explicit release RNG and global RNG.
            random.random()
            np.random.random()
            return h + torch.randn_like(h) * 0.01 + torch.randn(
                h.shape, generator=generator, device='cpu'
            ).to(h.device) * 0.01

    model = ProtectedModel(nn.Identity(), nn.Identity(),
                           GlobalRNGOperator(), nn.Identity())
    loader = DataLoader(TensorDataset(torch.ones(8, 2),
                                     torch.zeros(8, dtype=torch.long)),
                        batch_size=4, shuffle=False)
    random.seed(71)
    np.random.seed(72)
    torch.manual_seed(73)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    validation_release_diagnostics(model, loader, torch.device('cpu'),
                                   nn.CrossEntropyLoss(), 3, 99)
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_before)


def test_multirelease_diagnostics_do_not_shift_next_training_random_draw():
    from torch.utils.data import DataLoader, TensorDataset

    class NoisyOperator(nn.Module):
        def forward(self, h, generator=None):
            return h + torch.randn(h.shape, generator=generator) * 0.01

    model = ProtectedModel(nn.Identity(), nn.Identity(),
                           NoisyOperator(), nn.Identity())
    loader = DataLoader(TensorDataset(torch.ones(8, 2),
                                     torch.zeros(8, dtype=torch.long)),
                        batch_size=4, shuffle=False)
    torch.manual_seed(500)
    expected = torch.rand(4)
    torch.manual_seed(500)
    validation_release_diagnostics(model, loader, torch.device('cpu'),
                                   nn.CrossEntropyLoss(), 5, 123)
    torch.testing.assert_close(torch.rand(4), expected)



def test_single_release_validation_preserves_training_rng_streams():
    import random
    import numpy as np
    from torch.utils.data import DataLoader, TensorDataset

    class GlobalRandomOperator(nn.Module):
        def forward(self, h, generator=None):
            # Exercise the RNG sources used by model code and data pipelines.
            random.random()
            np.random.random()
            return h + torch.rand_like(h) * 0.01

    model = ProtectedModel(
        nn.Identity(), nn.Identity(), GlobalRandomOperator(), nn.Identity()
    )
    loader = DataLoader(
        TensorDataset(torch.ones(8, 2), torch.zeros(8, dtype=torch.long)),
        batch_size=4, shuffle=False
    )
    model.eval()
    random.seed(810)
    np.random.seed(811)
    torch.manual_seed(812)
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    expected_next_torch = torch.rand(4)
    torch.set_rng_state(torch_before)

    metrics = single_release_validation(
        model, loader, torch.device("cpu"), nn.CrossEntropyLoss()
    )

    assert 0.0 <= metrics["val_accuracy"] <= 1.0
    assert metrics["val_loss"] >= 0.0
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_before)
    torch.testing.assert_close(torch.rand(4), expected_next_torch)



def test_parameter_update_instrumentation_does_not_change_optimizer_outcome_or_rng():
    import copy
    import random
    import numpy as np
    from torch.optim import AdamW

    torch.manual_seed(90210)
    base = ProtectedModel(
        nn.Linear(3, 4), nn.Linear(4, 2),
        PassThroughOperator(), nn.Linear(2, 2)
    )
    plain = copy.deepcopy(base)
    measured = copy.deepcopy(base)
    plain_opt = AdamW(plain.parameters(), lr=3e-4, weight_decay=5e-4)
    measured_opt = AdamW(measured.parameters(), lr=3e-4, weight_decay=5e-4)
    x = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 10
    y = torch.tensor([0, 1, 0, 1, 1, 0])
    criterion = nn.CrossEntropyLoss()

    random.seed(91)
    np.random.seed(92)
    torch.manual_seed(93)
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()

    plain_opt.zero_grad(set_to_none=True)
    criterion(plain(x), y).backward()
    plain_opt.step()

    measured_opt.zero_grad(set_to_none=True)
    criterion(measured(x), y).backward()
    before = snapshot_module_parameters(measured)
    measured_opt.step()
    stats = module_parameter_update_stats(measured, before)

    assert set(stats) == {"encoder", "adapter", "receiver"}
    assert all(v["update_l2"] >= 0 for v in stats.values())
    assert all(v["update_to_parameter_ratio"] >= 0 for v in stats.values())
    for left, right in zip(plain.parameters(), measured.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_before)


def test_representation_diagnostics_preserve_model_state_modes_and_rng():
    import random
    import numpy as np

    class ExplicitNoiseOperator(nn.Module):
        def forward(self, h, generator=None):
            noise = torch.randn(h.shape, generator=generator, device="cpu").to(h.device)
            return h + noise * 0.01

    encoder = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
    model = ProtectedModel(
        encoder, nn.Linear(4, 2), ExplicitNoiseOperator(), nn.Linear(2, 2)
    )
    model.adapter_bound = 1.0
    model.train()
    model.encoder[1].eval()  # Preserve mixed training/evaluation modes.
    inputs = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 20
    params_before = [p.detach().clone() for p in model.parameters()]
    buffers_before = [b.detach().clone() for b in model.buffers()]
    modes_before = [m.training for m in model.modules()]

    random.seed(301)
    np.random.seed(302)
    torch.manual_seed(303)
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()

    first_stats, reference = representation_diagnostics(model, inputs, seed=404)
    second_stats, _ = representation_diagnostics(
        model, inputs, seed=404, reference=reference
    )

    assert 0.0 <= first_stats["adapter_tanh_saturation_fraction_abs_ge_0_95"] <= 1.0
    assert first_stats["protected_representation"]["finite_fraction"] == 1.0
    assert second_stats["encoder_feature_drift_from_initial"]["relative_l2"] == 0.0
    assert second_stats["protected_representation_drift_from_initial"]["relative_l2"] == 0.0
    assert [m.training for m in model.modules()] == modes_before
    for before, after in zip(params_before, model.parameters()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    for before, after in zip(buffers_before, model.buffers()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_before)


def test_initialization_audit_reports_exact_loaded_bundle_hashes(tmp_path):
    adapter = nn.Linear(3, 2)
    receiver = nn.Linear(2, 2)
    bundle = {
        "adapter": {k: v.detach().clone() for k, v in adapter.state_dict().items()},
        "receiver": {k: v.detach().clone() for k, v in receiver.state_dict().items()},
        "seed": 20261017,
        "matrix_seed": 71017,
    }
    path = tmp_path / "stage_b1_initialization.pt"
    torch.save(bundle, path)
    audit = audit_initialization_bundle(
        path, bundle, adapter, receiver, seed=20261017, matrix_seed=71017
    )
    assert audit["adapter_source_matches_loaded"] is True
    assert audit["receiver_source_matches_loaded"] is True
    assert audit["seed_matches"] is True
    assert audit["matrix_seed_matches"] is True
    assert audit["bundle_has_initialization_only_schema"] is True
    assert len(audit["file_sha256"]) == 64



def test_encoder_artifact_audit_checks_source_against_loaded_weights(tmp_path):
    encoder = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    source = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
    path = tmp_path / "stage_a.pt"
    torch.save({"encoder_state": source, "seed": 20261017, "epoch": 15}, path)
    audit = audit_encoder_artifact(path, encoder)
    assert audit["source_matches_loaded_encoder"] is True
    assert audit["source_encoder_tensor_sha256"] == audit["loaded_encoder_tensor_sha256"]
    assert audit["checkpoint_seed"] == 20261017
    assert len(audit["file_sha256"]) == 64


def test_representation_diagnostics_preserve_cuda_rng_when_available():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    class ExplicitNoiseOperator(nn.Module):
        def forward(self, h, generator=None):
            noise = torch.randn(h.shape, generator=generator, device="cpu").to(h.device)
            return h + noise * 0.01

    device = torch.device("cuda")
    model = ProtectedModel(
        nn.Linear(3, 4).to(device), nn.Linear(4, 2).to(device),
        ExplicitNoiseOperator(), nn.Linear(2, 2).to(device)
    )
    model.adapter_bound = 1.0
    model.eval()
    inputs = torch.ones(8, 3, device=device)
    torch.cuda.manual_seed(707)
    before = torch.cuda.get_rng_state(device).clone()
    representation_diagnostics(model, inputs, seed=808)
    torch.testing.assert_close(torch.cuda.get_rng_state(device), before)


def test_adapter_temperature_preserves_protected_bound_and_has_expected_gradient():
    class IdentityEncoder(nn.Module):
        def forward(self, x):
            return x

    class PassOperator(nn.Module):
        def forward(self, x, generator=None):
            return x

    class IdentityReceiver(nn.Module):
        def forward(self, x):
            return x

    raw = torch.tensor([[0.0, 2.0, 8.0, -8.0]], dtype=torch.float64, requires_grad=True)
    model = ProtectedModel(IdentityEncoder(), nn.Identity(), PassOperator(), IdentityReceiver())
    model.adapter_bound = 1.0
    model.adapter_tanh_temperature = 2.0
    # Use the actual forward path; adapter is identity so raw is the adapter pre-activation.
    out = model(raw)
    expected = torch.tanh(raw / 2.0)
    torch.testing.assert_close(out, expected)
    assert float(out.abs().max()) < 1.0
    out.sum().backward()
    expected_grad = (1.0 - torch.tanh(raw.detach() / 2.0).square()) / 2.0
    torch.testing.assert_close(raw.grad, expected_grad)
    # At raw=2, temperature 2 yields a larger local gradient than the baseline T=1.
    baseline_grad = 1.0 - torch.tanh(torch.tensor(2.0, dtype=torch.float64)).square()
    assert raw.grad[0, 1] > baseline_grad


def test_adapter_temperature_one_is_exact_legacy_bounding():
    raw = torch.tensor([[-3.0, -0.5, 0.0, 0.5, 3.0]], requires_grad=True)
    model = ProtectedModel(nn.Identity(), nn.Identity(), PassThroughOperator(), nn.Identity())
    model.adapter_bound = 1.7
    model.adapter_tanh_temperature = 1.0
    actual = model(raw)
    expected = 1.7 * torch.tanh(raw / 1.7)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert bool((actual.abs() < 1.7).all())


def test_adapter_temperature_validation_rejects_nonpositive_and_nonfinite():
    import pytest
    model = ProtectedModel(nn.Identity(), nn.Identity(), PassThroughOperator(), nn.Identity())
    model.adapter_bound = 1.0
    x = torch.ones(2, 3)
    for value in (0.0, -1.0, float('inf'), float('nan')):
        model.adapter_tanh_temperature = value
        with pytest.raises(ValueError, match='adapter_tanh_temperature'):
            model(x)


def test_drift_diagnostics_report_denominator_and_pre_operator_scope():
    class PassOperatorWithNoise(nn.Module):
        def forward(self, x, generator=None):
            return x

    model = ProtectedModel(nn.Identity(), nn.Identity(), PassOperatorWithNoise(), nn.Identity())
    model.adapter_bound = 1.0
    model.adapter_tanh_temperature = 1.0
    x = torch.tensor([[1.0, -1.0]])
    stats, reference = representation_diagnostics(model, x, seed=77)
    # Compare against a deliberately tiny initial reference to exercise denominator sensitivity.
    reference['protected_representation'] = torch.full_like(reference['protected_representation'], 1e-8)
    updated, _ = representation_diagnostics(model, x, seed=77, reference=reference)
    drift = updated['protected_representation_drift_from_initial']
    assert drift['relative_l2'] > 1.0
    assert drift['initial_l2_denominator'] < 1e-6
    assert drift['relative_l2_denominator_sensitive'] is True
    assert 'before stochastic MLPO release' in drift['comparison_scope']


def test_adapter_temperature_diagnostics_match_forward_and_preserve_rng():
    import random
    import numpy as np

    model = ProtectedModel(nn.Identity(), nn.Identity(), PassThroughOperator(), nn.Identity())
    model.adapter_bound = 1.0
    model.adapter_tanh_temperature = 2.0
    x = torch.tensor([[0.0, 2.0, 8.0]])
    random.seed(4041)
    np.random.seed(4042)
    torch.manual_seed(4043)
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    stats, _ = representation_diagnostics(model, x, seed=4044)
    expected = model(x)
    assert stats['adapter_tanh_temperature'] == 2.0
    assert stats['adapter_tanh_saturation_fraction_abs_ge_0_95'] == float(
        (torch.tanh(x / 2.0).abs() >= 0.95).float().mean().item()
    )
    assert stats['adapter_tanh_local_derivative']['mean'] > 0.0
    torch.testing.assert_close(expected, torch.tanh(x / 2.0))
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_before)


def test_temperature_overlay_changes_only_temperature_and_output_directory(tmp_path):
    baseline = {
        "stage": "C",
        "seed": 20261017,
        "output_dir": "./results_corrected_baseline",
        "lr": 0.0003,
        "adapter_lr": 0.00003,
        "receiver_lr": 0.0001,
        "weight_decay": 0.0005,
        "encoder_freeze_epochs": 5,
        "gradient_clip_norm": 0.5,
        "adapter_bound": 1.0,
        "initialization_bundle": "./results/seed_20261017/stage_b1_initialization.pt",
    }
    base_path = tmp_path / "baseline.json"
    overlay_path = tmp_path / "overlay.json"
    base_path.write_text(json.dumps(baseline), encoding="utf-8")
    overlay_path.write_text(json.dumps({
        "base_config": "baseline.json",
        "output_dir": "./results_adapter_tanh_T2",
        "adapter_tanh_temperature": 2.0,
    }), encoding="utf-8")
    result = load_experiment_config(overlay_path)
    expected = dict(baseline)
    expected["output_dir"] = "./results_adapter_tanh_T2"
    expected["adapter_tanh_temperature"] = 2.0
    assert result == expected


def test_temperature_setting_does_not_modify_initialization_parameters_or_rng():
    import copy
    import random
    import numpy as np

    torch.manual_seed(61024)
    adapter = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    receiver = nn.Linear(3, 2)
    adapter_before = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    receiver_before = {k: v.detach().clone() for k, v in receiver.state_dict().items()}
    model = ProtectedModel(nn.Identity(), adapter, PassThroughOperator(), receiver)
    model.adapter_bound = 1.0
    model.adapter_tanh_temperature = 2.0
    random.seed(61025)
    np.random.seed(61026)
    torch.manual_seed(61027)
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    _ = model(torch.randn(5, 4))
    # The test input draw above is intentional; the intervention itself is deterministic.
    rng_after_input = torch.get_rng_state().clone()
    _ = model(torch.ones(5, 4))
    torch.testing.assert_close(torch.get_rng_state(), rng_after_input)
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]
    for key, value in adapter.state_dict().items():
        torch.testing.assert_close(value, adapter_before[key], rtol=0, atol=0)
    for key, value in receiver.state_dict().items():
        torch.testing.assert_close(value, receiver_before[key], rtol=0, atol=0)
    # Keep the expected global Torch state after model execution distinct from the input draw.
    assert torch_before.numel() == rng_after_input.numel()
