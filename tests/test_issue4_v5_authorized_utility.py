import torch

from models.mlpo_operator import MLPOOperator
from mlpo_v5.issue4_v5_authorized_utility import (
    v4_receiver_input,
    v5_authorized_receiver_input,
)


def test_issue4_v5_authorized_input_matches_v4_exact_channel_bitwise():
    operator = MLPOOperator(matrix_seed=71017)
    h = torch.linspace(-0.99, 0.99, 64, dtype=torch.float32)
    noise = torch.tensor(
        [operator.noise_values[i % len(operator.noise_values)].item() for i in range(64)],
        dtype=torch.int64,
    )

    v4 = v4_receiver_input(h, operator, noise)
    v5 = v5_authorized_receiver_input(h, operator, noise)

    assert v4.dtype == torch.float32
    assert v5.dtype == torch.float32
    assert v4.shape == (64,)
    assert torch.equal(v4, v5)


def test_issue4_v5_authorized_input_uses_actual_masked_public_release():
    operator = MLPOOperator(matrix_seed=71017)
    h = torch.linspace(-0.75, 0.75, 64, dtype=torch.float32)
    noise = torch.zeros(64, dtype=torch.int64)

    recovered = v5_authorized_receiver_input(h, operator, noise)
    expected = v4_receiver_input(h, operator, noise)

    assert torch.isfinite(recovered).all()
    assert torch.equal(recovered, expected)


def test_issue4_v5_authorized_input_rejects_wrong_noise_shape():
    operator = MLPOOperator(matrix_seed=71017)
    h = torch.zeros(64, dtype=torch.float32)
    noise = torch.zeros(63, dtype=torch.int64)

    try:
        v4_receiver_input(h, operator, noise)
    except ValueError as exc:
        assert "Noise must be int64" in str(exc)
    else:
        raise AssertionError("Expected invalid noise shape to be rejected")
