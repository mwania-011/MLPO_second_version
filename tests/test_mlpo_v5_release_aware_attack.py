import pytest
import torch
from scripts.mlpo_v5_release_aware_attack import ReleaseAwareDecoder,train_model

def test_release_aware_shape_and_backward():
    model=ReleaseAwareDecoder(12,hidden=32)
    x=torch.randn(2,5,12,requires_grad=True)
    y=model(x)
    assert y.shape==(2,3,32,32)
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

def test_release_permutation_invariance():
    model=ReleaseAwareDecoder(12,hidden=32).eval()
    x=torch.randn(2,7,12)
    with torch.no_grad():
        a=model(x);b=model(x[:,torch.tensor([6,4,2,0,1,3,5])])
    assert torch.allclose(a,b,atol=1e-5,rtol=1e-5)

def test_shape_rejected():
    model=ReleaseAwareDecoder(12,hidden=32)
    with pytest.raises(ValueError):model(torch.randn(2,12))
    with pytest.raises(ValueError):model(torch.randn(2,3,11))

def test_cuda_gate():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            train_model(torch.randn(4,2,12),torch.rand(4,3,32,32),
                        [0,1],[2,3],1,1,2,"cuda",hidden=32)
