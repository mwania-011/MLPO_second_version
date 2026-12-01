import pytest
import torch

from security_evaluation.reconstruction_r4_diagnostics import (
    FullResolutionFiLMDecoder, build_r4_decoder, fit_validation_attacker,
    pixel_mean_mse, shuffled_observation_control,
)


def test_full_resolution_film_decoder_forward_backward():
    model = FullResolutionFiLMDecoder(8, base=8, cond_dim=16, blocks=2)
    x = torch.randn(3, 8, requires_grad=True)
    y = model(x)
    assert y.shape == (3, 3, 32, 32)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_validation_attacker_uses_finite_losses_and_validation_selection(monkeypatch):
    from security_evaluation import reconstruction_r4_diagnostics as r4

    class TinyDecoder(torch.nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.linear = torch.nn.Linear(input_dim, 3 * 32 * 32)
        def forward(self, x):
            return torch.sigmoid(self.linear(x)).reshape(-1, 3, 32, 32)

    monkeypatch.setattr(r4, "build_r4_decoder", lambda kind, input_dim: TinyDecoder(input_dim))
    g = torch.Generator().manual_seed(11)
    tx, ty = torch.randn(8, 4, generator=g), torch.rand(8, 3, 32, 32, generator=g)
    vx, vy = torch.randn(4, 4, generator=g), torch.rand(4, 3, 32, 32, generator=g)
    meta, _ = fit_validation_attacker(tx, ty, vx, vy, architecture="tiny", seed=7,
                                      epochs=2, batch_size=4, device="cpu")
    assert meta["best_epoch"] in (1, 2)
    assert len(meta["history"]) == 2
    assert all(torch.isfinite(torch.tensor(r["train_mse"])) for r in meta["history"])
    assert all(torch.isfinite(torch.tensor(r["val_mse"])) for r in meta["history"])


def test_shuffled_observation_control_is_reproducible_and_permuted():
    x = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    a = shuffled_observation_control(x, seed=17)
    b = shuffled_observation_control(x, seed=17)
    assert torch.equal(a, b)
    assert sorted(a[:, 0].tolist()) == sorted(x[:, 0].tolist())
    assert not torch.equal(a, x)


def test_pixel_mean_baseline_uses_training_images_only():
    train = torch.zeros(4, 3, 32, 32)
    val = torch.ones(2, 3, 32, 32)
    assert pixel_mean_mse(train, val) == pytest.approx(1.0)


def test_diagnostic_rejects_invalid_architecture():
    with pytest.raises(ValueError, match="unsupported"):
        build_r4_decoder("unknown", 64)
