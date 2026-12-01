"""Independent PMF, sampling, and configuration regression checks (CPU)."""
import math
import pytest
import torch
from models.mlpo_operator import MLPOOperator

@pytest.mark.parametrize('invalid', [{'q':19},{'gamma':3},{'sigma':0.5},{'bound':3},{'beta':0.5}])
def test_nonapproved_noise_and_operator_parameters_rejected(invalid):
    with pytest.raises(ValueError,match='fixed'):
        MLPOOperator(**invalid)

def test_exact_truncated_discrete_gaussian_pmf():
    op=MLPOOperator()
    vals=op.noise_values.double()
    weights=torch.exp(-vals.square()/2)
    expected=weights/weights.sum()
    assert op.noise_values.tolist()==[-2,-1,0,1,2]
    assert torch.allclose(op.noise_probs,expected,rtol=0,atol=1e-15)
    assert torch.isclose(op.noise_probs.sum(),torch.tensor(1.,dtype=torch.float64),atol=1e-15)

def test_empirical_distribution_matches_theoretical_with_statistical_margin():
    op=MLPOOperator()
    g=torch.Generator(device='cpu').manual_seed(20261028)
    n=100000
    sample=op.sample_noise((n,),'cpu',g)
    assert sample.dtype==torch.int64
    assert set(sample.unique().tolist())=={-2,-1,0,1,2}
    counts=torch.bincount(sample+2,minlength=5).double()
    freq=counts/n
    # Six standard errors plus finite-sample cushion, componentwise.
    for observed,p in zip(freq,op.noise_probs):
        stderr=math.sqrt(float(p*(1-p))/n)
        assert abs(float(observed-p)) <= 6*stderr+0.001

def test_fixed_seed_repeatability_and_shape():
    op=MLPOOperator()
    a=op.sample_noise((17,64),'cpu',torch.Generator().manual_seed(17))
    b=op.sample_noise((17,64),'cpu',torch.Generator().manual_seed(17))
    assert torch.equal(a,b) and a.shape==(17,64)

def test_exact_forward_uses_same_discrete_noise():
    op=MLPOOperator()
    h=torch.zeros(2,64,dtype=torch.float64)
    g=torch.Generator().manual_seed(42)
    g2=torch.Generator().manual_seed(42)
    e=op.sample_noise((2,64),'cpu',g)
    expected=op.center(torch.remainder(e,17)).double()/17
    assert torch.equal(op.exact_forward(h,generator=g2),expected)
