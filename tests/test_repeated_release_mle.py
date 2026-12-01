"""Regression tests for the repeated-release likelihood and modular inverse."""
import inspect

import torch
import pytest

from models.mlpo_operator import MLPOOperator
from security_evaluation.attacks import modular_rank_and_inverse, repeated_release_mle


def _operator():
    return MLPOOperator(matrix_seed=71017)


def test_zero_noise_releases_recover_noiseless_projection():
    op = _operator()
    truth = torch.arange(64, dtype=torch.int64).reshape(1, 1, 64).remainder(op.q)
    obs = truth.repeat(3, 1, 1)
    estimate, scores = repeated_release_mle(obs, op)
    assert torch.equal(estimate, truth[0])
    assert torch.isfinite(scores.gather(-1, truth[0].unsqueeze(-1))).all()


def test_single_bounded_observation_has_exact_discrete_likelihood():
    op = _operator()
    y = torch.tensor([[[4]]], dtype=torch.int64)
    estimate, scores = repeated_release_mle(y, op)
    p = {int(v): float(prob) for v, prob in zip(op.noise_values, op.noise_probs)}
    assert scores[0, 0, 4].item() == pytest.approx(torch.log(torch.tensor(p[0], dtype=torch.float64)).item())
    for candidate in range(op.q):
        residual = int((int(y[0, 0, 0]) - candidate + op.q // 2) % op.q - op.q // 2)
        if residual not in p:
            assert scores[0, 0, candidate].item() == float("-inf")
        else:
            assert scores[0, 0, candidate].item() == pytest.approx(torch.log(torch.tensor(p[residual], dtype=torch.float64)).item())



def test_incompatible_releases_receive_negative_infinity_and_no_fake_estimate():
    op = _operator()
    # The modular separation is 8, greater than the maximum difference 2B=4.
    obs = torch.tensor([[[0]], [[8]]], dtype=torch.int64)
    estimate, scores = repeated_release_mle(obs, op)
    assert torch.isneginf(scores).all()
    assert estimate.item() == -1


def test_more_independent_releases_improve_controlled_synthetic_recovery():
    op = _operator()
    gen = torch.Generator(device="cpu").manual_seed(92173)
    n = 512
    truth = torch.randint(0, op.q, (1, n, 1), generator=gen)
    probs = op.noise_probs.cpu()
    noise_idx = torch.multinomial(probs, num_samples=100 * n, replacement=True, generator=gen)
    noise = op.noise_values.cpu()[noise_idx].reshape(100, n, 1)
    obs = torch.remainder(truth + noise, op.q)
    one, _ = repeated_release_mle(obs[:1], op)
    ten, _ = repeated_release_mle(obs[:10], op)
    acc_one = float((one == truth[0]).float().mean())
    acc_ten = float((ten == truth[0]).float().mean())
    assert acc_ten > acc_one, {"one_release_accuracy": acc_one, "ten_release_accuracy": acc_ten}


def test_modular_wraparound_is_scored_with_centered_residuals():
    op = _operator()
    # True projection 0, noise -2 wraps to residue 15. Centered residual for candidate 0 is -2.
    obs = torch.tensor([[[15]]], dtype=torch.int64)
    estimate, scores = repeated_release_mle(obs, op)
    assert scores[0, 0, 0].item() == pytest.approx(torch.log(op.noise_probs[0]).item())
    assert estimate.item() in {13, 14, 15, 16, 0}


def test_modular_inverse_uses_projection_orientation_and_detects_singular_matrix():
    op = _operator()
    # Verify inversion orientation on a guaranteed invertible matrix.
    a = torch.eye(4, dtype=torch.int64)
    info = modular_rank_and_inverse(a, op.q)
    assert info["rank"] == 4 and info["inverse"] is not None
    ident = torch.eye(4, dtype=torch.int64)
    assert torch.equal(torch.remainder(a @ info["inverse"], op.q), ident)
    assert torch.equal(torch.remainder(info["inverse"] @ a, op.q), ident)
    state = torch.tensor([2, 5, 7, 11], dtype=torch.int64)
    projection = torch.remainder(state @ a, op.q)
    assert torch.equal(torch.remainder(projection @ info["inverse"], op.q), state)

    # The actual configured projection matrix is checked without assuming it is invertible.
    configured = modular_rank_and_inverse(op.A.T.cpu(), op.q)
    if configured["inverse"] is not None:
        assert torch.equal(torch.remainder(op.A.T.cpu() @ configured["inverse"], op.q),
                           torch.eye(64, dtype=torch.int64))
    else:
        assert configured["rank"] < 64

    singular = modular_rank_and_inverse(torch.zeros((4, 4), dtype=torch.int64), op.q)
    assert singular["rank"] == 0 and singular["inverse"] is None

def test_estimator_interface_accepts_observations_not_ground_truth():
    params = set(inspect.signature(repeated_release_mle).parameters)
    assert params == {"observations", "operator"}
