"""Regression tests for the bounded B1 forward path."""
import pytest
import torch
from torch import nn
from training.train_stage_b import ProtectedModel


class CaptureOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_h = None

    def forward(self, h, generator=None):
        self.last_h = h
        return h


def make_model():
    encoder = nn.Identity()
    adapter = nn.Identity()
    operator = CaptureOperator()
    receiver = nn.Identity()
    return ProtectedModel(encoder, adapter, operator, receiver), operator


def test_bounded_forward_limits_operator_input_and_preserves_gradient():
    model, operator = make_model()
    model.adapter_bound = 1.0
    h = torch.tensor([[20.0, -20.0, 0.5]], requires_grad=True)
    output = model(h)
    expected = torch.tanh(h)
    torch.testing.assert_close(output, expected)
    assert operator.last_h.abs().max().item() <= 1.0
    output.sum().backward()
    torch.testing.assert_close(h.grad, 1.0 - expected.detach().square())


def test_unbounded_forward_remains_backward_compatible():
    model, operator = make_model()
    h = torch.tensor([[2.0, -3.0]])
    torch.testing.assert_close(model(h), h)
    torch.testing.assert_close(operator.last_h, h)


@pytest.mark.parametrize("bad_bound", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_bound_rejected(bad_bound):
    model, _ = make_model()
    model.adapter_bound = bad_bound
    with pytest.raises(ValueError, match="adapter_bound"):
        model(torch.zeros(1, 3))
