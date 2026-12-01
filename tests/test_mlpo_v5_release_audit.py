import numpy as np
from scripts.mlpo_v5_release_audit import run,make_states,sample_public,attack_scores,Q

def test_collisions_and_likelihood_invariance():
    r=run(seed=33,gallery=12,dim=4,m=3,repeats=(1,2,5))
    assert r["unique_quantized_states"]<r["gallery"]
    assert r["all_pass"]

def test_candidate_invariance_with_distinct_states():
    projections=np.array([[0,1],[3,5],[10,16]],dtype=np.int64)
    noise=np.array([[0,1],[1,0],[2,2]],dtype=np.int64)
    releases=sample_public(projections,noise,3,42)
    pmf=np.zeros(Q);pmf[[0,1,2]]=[.5,.3,.2]
    scores=attack_scores(releases,projections,pmf)
    assert np.allclose(scores,scores[:,[0]],atol=1e-8)

def test_mask_reuse_is_detectable_in_paired_positive_control():
    p=np.array([[1,3],[4,8]],dtype=np.int64)
    n=np.array([[1,0],[0,1]],dtype=np.int64)
    x=sample_public(p,n,2,2,reuse_mask=True)
    assert np.array_equal((x[1,0]-x[0,0])%Q,(p[1]-p[0])%Q)
