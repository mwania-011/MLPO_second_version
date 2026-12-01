"""Independent synthetic tests for Experiment B2 scoring and controls."""
import torch
from mlpo_v5.real_model_repeated_release import v4_candidate_scores, v5_candidate_scores_marginal, wilson, Q

def test_v5_marginal_candidate_scores_equal_for_all_candidates():
    A=torch.arange(16,dtype=torch.int64).reshape(4,4)%Q
    candidates=torch.tensor([[0,1,2,3],[3,2,1,0],[5,6,7,8]],dtype=torch.int64)
    releases=[torch.tensor([1,4,8,9]),torch.tensor([2,4,7,9]),torch.tensor([3,4,6,9])]
    logp={15:-2.0,16:-1.0,0:-0.5,1:-1.0,2:-2.0}
    scores=v5_candidate_scores_marginal(A,candidates,releases,logp)
    assert float(scores.max()-scores.min()) < 1e-12

def test_v4_likelihood_uses_public_gallery_and_releases():
    A=torch.eye(3,dtype=torch.int64)
    gallery=torch.tensor([[1,2,3],[4,5,6]],dtype=torch.int64)
    scores=v4_candidate_scores(A,gallery,[torch.tensor([1,2,3])],{0:-0.1,1:-1.0,2:-2.0,15:-1.0,16:-2.0})
    assert scores.shape==(2,) and scores[0]>scores[1]

def test_wilson_interval_is_bounded_and_reports_n():
    x=wilson(7,10)
    assert x["n"]==10 and x["estimate"]==0.7
    assert 0<=x["ci95"][0]<=x["estimate"]<=x["ci95"][1]<=1

def test_cross_state_mask_reuse_identity():
    A=torch.tensor([[1,2],[3,4]],dtype=torch.int64)
    s1=torch.tensor([1,2]); s2=torch.tensor([5,6]); k=torch.tensor([4,7])
    assert torch.equal(((A@s2+k)-(A@s1+k))%Q,(A@(s2-s1))%Q)
