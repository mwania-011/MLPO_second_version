import torch
from models.mlpo_operator import MLPOOperator

def test_centered_range_and_values():
    op=MLPOOperator(1); x=torch.arange(-100,101,dtype=torch.int64); c=op.center(x)
    assert int(c.min())>=-8 and int(c.max())<=8
    assert torch.equal(c,torch.remainder(x+8,17)-8)

def test_forward_shape_and_residues():
    op=MLPOOperator(2); h=torch.randn(7,64); z=op.exact_forward(h,generator=torch.Generator().manual_seed(4))
    assert z.shape==(7,64); assert torch.all(z*17==torch.round(z*17)); assert float(z.min())>=-8/17-1e-6 and float(z.max())<=8/17+1e-6

def test_matrix_fixed_integer():
    op=MLPOOperator(42); old=op.A.clone(); op(torch.randn(2,64),generator=torch.Generator().manual_seed(9)); assert torch.equal(old,op.A); assert not op.A.requires_grad
