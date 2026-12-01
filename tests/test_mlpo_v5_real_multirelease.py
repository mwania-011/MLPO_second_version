import torch
from scripts.mlpo_v5_real_multirelease import state_audit,group_disjoint_split,releases_for_state

def test_state_group_split_no_overlap():
    states=torch.tensor([[0,1],[0,1],[1,2],[1,2],[3,4],[5,6]])
    a,b=group_disjoint_split(states,seed=3,val_fraction=.5)
    assert set(a).isdisjoint(b)
    assert set(tuple(x.tolist()) for x in states[a]).isdisjoint(
        tuple(x.tolist()) for x in states[b])

def test_collision_audit():
    t=torch.tensor([[1,2],[1,2],[3,4]])
    v=torch.tensor([[1,2],[5,6]])
    a=state_audit(t,v,torch.eye(2,dtype=torch.int64))
    assert a["train_unique_states"]==2
    assert a["validation_state_seen_in_train"]==1
    assert a["train_collision_images"]==1

def test_real_noise_and_session_releases():
    class Operator:
        q=17
        A=torch.eye(2,dtype=torch.int64)
        noise_values=torch.tensor([-1,0,1],dtype=torch.int64)
        noise_probs=torch.tensor([.2,.6,.2])
    p,k,r=releases_for_state(torch.tensor([1,2]),torch.eye(2,dtype=torch.int64),
                             Operator(),5,noise_generator=torch.Generator().manual_seed(7))
    assert p.shape==(5,2)
    assert k.shape==(5,2)
    assert r.shape==(5,2)
    assert bool((r>=0).all() and (r<17).all())
