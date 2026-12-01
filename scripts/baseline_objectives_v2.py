"""Research primitives for a new MLPO baseline runner.

These are NOT complete or validated reproductions of NoPeek or PAN.
They must be integrated with an audited training/evaluation protocol.
"""
import torch
from torch import nn
from torch.autograd import Function


def _centered_distance(x):
    if x.ndim < 2:
        raise ValueError('Expected batched tensors')
    x = x.reshape(x.shape[0], -1)
    if x.shape[0] < 2:
        raise ValueError('Distance correlation needs at least two samples')
    d = torch.cdist(x, x, p=2)
    return d - d.mean(dim=0, keepdim=True) - d.mean(dim=1, keepdim=True) + d.mean()


def distance_correlation(x, z, eps=1e-12):
    """Differentiable biased sample distance correlation; O(batch_size^2) memory.

    Intended as a NoPeek-style regularizer, not proof of paper equivalence.
    """
    if x.shape[0] != z.shape[0]:
        raise ValueError('Batch size mismatch')
    a, b = _centered_distance(x), _centered_distance(z)
    dcov2 = (a * b).mean().clamp_min(0)
    dvar_x = (a * a).mean().clamp_min(0)
    dvar_z = (b * b).mean().clamp_min(0)
    return torch.sqrt(dcov2 + eps) / (torch.sqrt(torch.sqrt(dvar_x * dvar_z) + eps) + eps)


class _ReverseGradient(Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


def reverse_gradient(features, scale=1.0):
    """Adversarial optimization primitive; NOT a complete PAN implementation."""
    return _ReverseGradient.apply(features, scale)


class ReconstructionAdversary(nn.Module):
    """Minimal reconstruction adversary for smoke tests, not a strong attacker."""
    def __init__(self, feature_dim, image_shape=(3, 32, 32), hidden=512):
        super().__init__()
        self.image_shape = tuple(image_shape)
        self.net = nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, int(torch.tensor(image_shape).prod().item())))

    def forward(self, features):
        return self.net(features).reshape(features.shape[0], *self.image_shape)
