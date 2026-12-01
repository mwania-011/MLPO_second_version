import numpy as np
import pytest
import torch
from torch import nn
from scripts.mlpo_v5_observation_dependence_audit import audit_subset,errors

class Simple(nn.Module):
    def forward(self,x):
        return x[:,0,:3].reshape(-1,3,1,1).expand(-1,3,32,32)

def test_original_beats_shuffled_and_zero():
    n=20
    vals=torch.linspace(.1,.9,n)
    x=vals[:,None,None].expand(n,2,3).contiguous()
    y=vals[:,None,None,None].expand(n,3,32,32).contiguous()
    r=audit_subset(Simple(),x,y,list(range(n)),17,"cpu",5,200)
    assert r["count"]==n
    assert r["original_mse"]<1e-12
    assert r["shuffled_mse"]>r["original_mse"]
    assert r["zero_mse"]>r["original_mse"]
    assert r["shuffled_minus_original_bootstrap_95ci"][0]>0

def test_reproducible_shuffle_and_bootstrap():
    x=torch.arange(12*2*3,dtype=torch.float32).reshape(12,2,3)/100
    y=torch.rand(12,3,32,32,generator=torch.Generator().manual_seed(2))
    a=audit_subset(Simple(),x,y,list(range(12)),13,"cpu",4,100)
    b=audit_subset(Simple(),x,y,list(range(12)),13,"cpu",4,100)
    assert a==b

def test_requires_two_examples():
    with pytest.raises(ValueError):
        audit_subset(Simple(),torch.zeros(1,2,3),torch.zeros(1,3,32,32),[0],1,"cpu",1,100)
