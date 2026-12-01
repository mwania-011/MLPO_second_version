import torch
import pytest
from scripts.mlpo_v5_balanced_repartition import balanced_state_split

def test_balances_by_images_not_unique_states():
    s=torch.tensor([[0]]*70+[[1]]*20+[[2]]*10)
    tr,va=balanced_state_split(s,target=30,seed=1)
    assert len(va)==30
    assert len(tr)==70
    assert set(s[tr].flatten().tolist()).isdisjoint(set(s[va].flatten().tolist()))

def test_never_splits_collision_group():
    s=torch.tensor([[0]]*8+[[1]]*7+[[2]]*6+[[3]]*5)
    tr,va=balanced_state_split(s,target=12,seed=11)
    assert len(va)<=12
    assert set(s[tr].flatten().tolist()).isdisjoint(set(s[va].flatten().tolist()))

def test_reproducible():
    s=torch.arange(30).reshape(-1,1).repeat_interleave(3,dim=0)
    assert balanced_state_split(s,30,seed=5)==balanced_state_split(s,30,seed=5)

def test_rejects_single_state():
    with pytest.raises(ValueError,match=">=2 groups"):
        balanced_state_split(torch.zeros((10,2),dtype=torch.long),5)
