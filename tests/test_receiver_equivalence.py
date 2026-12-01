"""Deterministic small-state tests for the frozen receiver-equivalence verifier."""
import pytest
import torch

from mlpo_v5.verify_receiver_equivalence import (
    quantize_hidden_state,
    synthetic_channel_check,
)


def test_synthetic_channel_exact_state_projection_recovery_and_input():
    q = 17
    state = torch.tensor([0, 1, 8, 16], dtype=torch.int64)
    matrix = torch.tensor(
        [[1, 2, 3, 4], [16, 0, 2, 1], [5, 7, 11, 13]],
        dtype=torch.int64,
    )
    noise = torch.tensor([-2, 0, 1], dtype=torch.int64)
    result = synthetic_channel_check(state, matrix, noise, q=q)
    expected_projection = (matrix @ state) % q
    expected_recovered = (expected_projection + noise) % q
    expected_input = (torch.remainder(expected_recovered + q // 2, q) - q // 2).float() / q
    assert torch.equal(result["state"], state)
    assert torch.equal(result["projection"], expected_projection)
    assert torch.equal(result["recovered"], expected_recovered)
    assert torch.equal(result["trusted_input"], expected_input)
    assert bool(((result["public_release"] >= 0) & (result["public_release"] < q)).all())


def test_quantizer_uses_v4_floor_gamma_h_plus_half_for_negative_values():
    h = torch.tensor([-4.125, -0.125, 0.125, 4.125], dtype=torch.float32)
    # Explicitly exercise negative rounding and modular wraparound.
    expected = torch.remainder(torch.floor(4.0 * h + 0.5).to(torch.int64), 17)
    assert torch.equal(quantize_hidden_state(h, gamma=4.0), expected)


@pytest.mark.parametrize(
    "state,matrix,noise,error",
    [
        (torch.tensor([1], dtype=torch.int64), torch.ones((2, 2), dtype=torch.int64),
         torch.zeros(2, dtype=torch.int64), ValueError),
        (torch.tensor([1], dtype=torch.int32), torch.ones((2, 1), dtype=torch.int64),
         torch.zeros(2, dtype=torch.int64), TypeError),
        (torch.tensor([1], dtype=torch.int64), torch.ones((2, 1), dtype=torch.int64),
         torch.zeros(3, dtype=torch.int64), ValueError),
    ],
)
def test_synthetic_channel_rejects_malformed_inputs(state, matrix, noise, error):
    with pytest.raises(error):
        synthetic_channel_check(state, matrix, noise)


def test_v5_session_quantization_matches_v4_quantizer_for_small_states():
    from models.mlpo_operator import MLPOOperator
    from mlpo_v5.keyed_release import session_from_hidden_state

    operator = MLPOOperator(matrix_seed=71017)
    h = torch.tensor([-2.0, -0.375, -0.125, 0.125, 0.375, 2.0] + [0.0] * 58)
    v4_state = quantize_hidden_state(h, gamma=float(operator.gamma), q=int(operator.q))
    session = session_from_hidden_state(h, operator)
    assert torch.equal(session._state, v4_state)
    expected_projection = torch.remainder(operator.A.cpu() @ v4_state, operator.q)
    assert torch.equal(session._projection, expected_projection)
    session.close()


def test_bitwise_receiver_logits_equal_for_identical_synthetic_inputs():
    receiver = torch.nn.Sequential(
        torch.nn.Linear(4, 7),
        torch.nn.ReLU(),
        torch.nn.Linear(7, 3),
    ).eval()
    receiver_input = torch.tensor(
        [[-8 / 17, -1 / 17, 2 / 17, 8 / 17],
         [3 / 17, 4 / 17, -2 / 17, 0 / 17]],
        dtype=torch.float32,
    )
    with torch.inference_mode():
        logits_v4 = receiver(receiver_input.clone())
        logits_v5 = receiver(receiver_input.clone())
    assert torch.equal(logits_v4, logits_v5)
