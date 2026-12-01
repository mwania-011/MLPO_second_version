import torch
from scripts.frozen_attacker_test_v1 import windowed_ssim

def test_identity():
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(windowed_ssim(x, x), torch.ones(2), atol=1e-5)

def test_shape_and_range():
    a = torch.zeros(3, 3, 32, 32)
    b = torch.ones_like(a)
    s = windowed_ssim(a, b)
    assert s.shape == (3,)
    assert torch.isfinite(s).all()
    assert (s < 0.01).all()

def test_invalid_shape():
    try:
        windowed_ssim(torch.rand(2, 1, 32, 32), torch.rand(2, 1, 32, 32))
    except ValueError:
        return
    assert False, 'Expected ValueError'
