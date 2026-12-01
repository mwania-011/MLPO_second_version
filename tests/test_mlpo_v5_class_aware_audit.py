import numpy as np
from scripts.mlpo_v5_class_aware_audit import state_group_histograms, optimize_partition

def test_histograms_real_group_logic():
    import torch
    states=torch.tensor([[0],[0],[1],[2],[2]],dtype=torch.int64)
    keys,groups,h=state_group_histograms(states,np.array([0,1,2,3,3]))
    assert sorted(h.sum(axis=1).tolist())==[1,2,2]
    assert int(h.sum())==5

def test_solver_exact_balanced_groups():
    h=np.repeat(np.eye(10,dtype=np.int64)*5,2,axis=0)
    chosen,report=optimize_partition(h,target=50,time_limit=20,allowed_deviation=0)
    assert chosen.sum()==10
    assert report['acceptable']
    assert report['optimality_proven']
