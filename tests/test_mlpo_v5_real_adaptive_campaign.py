import torch
from scripts.mlpo_v5_real_adaptive_campaign import features,partitions

def test_features():
    x=torch.tensor([[[1.,3.],[3.,5.]]])
    out=features(x,2)
    assert out.shape==(1,6)
    assert torch.allclose(out[0,:2],torch.tensor([2.,4.]))
    assert torch.allclose(out[0,2:4],torch.tensor([1.,1.]))

def test_reject_bad_partition():
    ids=[f"cifar10_train:{i}" for i in range(50000)]
    states=torch.zeros((50000,1),dtype=torch.int64)
    try:partitions(ids,states,[0],[1])
    except ValueError:return
    raise AssertionError("invalid partition accepted")
