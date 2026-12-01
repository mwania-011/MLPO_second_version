import torch
from models.mlpo_operator import MLPOOperator

def test_forward_equals_exact_and_gradient():
    op=MLPOOperator(17); h=torch.randn(3,64,dtype=torch.float64,requires_grad=True)
    g1=torch.Generator().manual_seed(9); g2=torch.Generator().manual_seed(9)
    z=op(h,generator=g1); exact=op.exact_forward(h.detach(),generator=g2)
    assert torch.equal(z,exact)
    w=torch.randn_like(z); (z*w).sum().backward()
    expected=4.0*(w @ op.M.to(torch.float64))
    assert torch.allclose(h.grad,expected,atol=1e-10,rtol=1e-10)

def test_negative_rounding_convention():
    vals=torch.tensor([-0.375,-0.125,0.125,0.375])
    t=torch.floor(4*vals+0.5).to(torch.int64)
    assert t.tolist()==[-1,0,1,2]
