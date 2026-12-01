import pytest
import torch

from mlpo_v5.keyed_release import public_release_only, sample_v4_noise, session_from_hidden_state
from mlpo_v5.checkpoint_utility import v4_receiver_input
from scripts.audit_compromised_equivalence import compare_tensor


def test_actual_v5_public_release_and_authorized_recovery_match_v4_bitwise():
    from models.mlpo_operator import MLPOOperator

    operator = MLPOOperator(matrix_seed=71017).cpu().eval()
    hidden = torch.tensor(
        [-2.125, -1.875, -0.375, -0.125, 0.125, 0.375, 1.875, 2.125] + [0.0] * 56,
        dtype=torch.float32,
    )
    generator = torch.Generator(device="cpu").manual_seed(776655)
    noise = sample_v4_noise(operator, generator=generator)
    expected_v4 = v4_receiver_input(hidden, operator, noise)
    session = session_from_hidden_state(hidden, operator)
    try:
        public = public_release_only(session, noise)
        recovered = session.trusted_input(public, dtype=hidden.dtype)
        assert public.dtype == torch.int64
        assert bool(((public >= 0) & (public < 17)).all())
        assert torch.equal(recovered, expected_v4)
    finally:
        session.close()


def test_compromised_bundle_comparison_reports_bitwise_equality_and_mismatch():
    a = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    same = compare_tensor(a, a.clone(), "test")
    different = compare_tensor(a, a + 1e-3, "test")
    assert same["bitwise_equal"] is True
    assert same["mismatch_elements"] == 0
    assert different["bitwise_equal"] is False
    assert different["mismatch_elements"] == 4


def test_validation_attacker_can_return_validation_selected_model(monkeypatch):
    from security_evaluation import reconstruction_r4_diagnostics as r4

    class TinyDecoder(torch.nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.linear = torch.nn.Linear(input_dim, 3 * 32 * 32)
        def forward(self, x):
            return torch.sigmoid(self.linear(x)).reshape(-1, 3, 32, 32)

    monkeypatch.setattr(r4, "build_r4_decoder", lambda kind, input_dim: TinyDecoder(input_dim))
    generator = torch.Generator().manual_seed(91)
    tx = torch.randn(6, 4, generator=generator)
    ty = torch.rand(6, 3, 32, 32, generator=generator)
    vx = torch.randn(4, 4, generator=generator)
    vy = torch.rand(4, 3, 32, 32, generator=generator)
    meta, model = r4.fit_validation_attacker(
        tx, ty, vx, vy, architecture="tiny", seed=17, epochs=2,
        batch_size=3, device="cpu", return_model=True)
    assert isinstance(model, torch.nn.Module)
    assert meta["optimizer_diagnostics"]["optimizer"] == "Adam"
    assert meta["optimizer_diagnostics"]["optimizer_steps"] == 4
    assert meta["optimizer_diagnostics"]["finite_gradient_tensor_checks"] > 0
    assert len(meta["history"]) == 2
    assert all("gradient_norm_max_so_far" in row for row in meta["history"])
    model.eval()
    with torch.inference_mode():
        pred = model(vx)
    assert pred.shape == vy.shape
