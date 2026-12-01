import torch
from models.mlpo_operator import MLPOOperator

def test_noise_support_and_probabilities():
    op=MLPOOperator(1); assert op.noise_values.tolist()==[-2,-1,0,1,2]
    assert abs(float(op.noise_probs.sum())-1)<1e-12
    expected=torch.exp(-torch.tensor([4.,1.,0.,1.,4.],dtype=torch.float64)/2); expected/=expected.sum()
    assert torch.allclose(op.noise_probs,expected)

def test_noise_seed_reproducibility():
    op=MLPOOperator(1); g1=torch.Generator().manual_seed(123); g2=torch.Generator().manual_seed(123)
    a=op.sample_noise((100,64),'cpu',g1); b=op.sample_noise((100,64),'cpu',g2); assert torch.equal(a,b)
    assert set(a.unique().tolist()).issubset({-2,-1,0,1,2})
