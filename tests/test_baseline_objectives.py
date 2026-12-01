import torch
from baseline_objectives import distance_correlation, reverse_gradient, ReconstructionAdversary


def test_distance_correlation_gradients():
    x = torch.randn(8, 3, 4, 4)
    z = torch.randn(8, 64, requires_grad=True)
    loss = distance_correlation(x, z)
    assert torch.isfinite(loss)
    assert 0 <= loss.item() <= 1.01
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_gradient_reversal():
    z = torch.tensor([2.0], requires_grad=True)
    reverse_gradient(z, 0.3).sum().backward()
    assert torch.allclose(z.grad, torch.tensor([-0.3]))


def test_adversary_shape():
    net = ReconstructionAdversary(64)
    assert net(torch.randn(2, 64)).shape == (2, 3, 32, 32)
