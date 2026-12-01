"""Focused CPU checks for clean Gaussian source and immutable utility reports."""
import pytest
import torch
from security_evaluation.mlpo_independent_gaussian import clean_projection
from security_evaluation.mlpo_gaussian_boundary import release_gaussian_public

class Operator:
    q=17
    gamma=4
    A=torch.eye(64,dtype=torch.int64)

def test_clean_projection_exact_centered_modular_scale():
    h=torch.zeros(2,64)
    h[0,0]=1.0
    h[1,0]=-1.0
    result=clean_projection(h,Operator())
    assert result.shape==(2,64)
    assert result[0,0].item()==pytest.approx(4/17)
    assert result[1,0].item()==pytest.approx(-4/17)

def test_clean_projection_rejects_wrong_dim():
    with pytest.raises(ValueError):
        clean_projection(torch.zeros(2,512),Operator())

def test_gaussian_repeatable_seed_and_metadata():
    clean=torch.zeros(3,64)
    g1=torch.Generator(device="cpu").manual_seed(1234)
    g2=torch.Generator(device="cpu").manual_seed(1234)
    a,am=release_gaussian_public(clean,clip_norm=2.0,epsilon=1.0,delta=1e-5,generator=g1)
    b,bm=release_gaussian_public(clean,clip_norm=2.0,epsilon=1.0,delta=1e-5,generator=g2)
    assert torch.equal(a,b)
    assert am==bm
    assert am["official_test_accessed"] is False
    assert am["mlpo_formal_dp_claim"] is False

def test_gaussian_wrong_dim_rejected():
    with pytest.raises(ValueError):
        release_gaussian_public(torch.zeros(3,512),clip_norm=2,epsilon=1,delta=1e-5,
                                generator=torch.Generator(device="cpu"))
