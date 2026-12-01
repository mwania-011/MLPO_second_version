"""V5 public repeated-release attack audit on exact quantized states.

Synthetic, operator-faithful public channel; no frozen checkpoints, CIFAR test,
or reconstruction artifacts are read. Positive control deliberately reuses masks.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from mlpo_v5.keyed_release import StateMaskSession

Q=17
RELEASE_COUNTS=(1,2,5,10,20,50,100)

def make_states(count:int,dim:int,seed:int,collision_fraction:float=0.5):
    if count<4 or dim<1 or not 0<=collision_fraction<1: raise ValueError("invalid gallery")
    rng=np.random.default_rng(seed)
    unique=max(2,int(round(count*(1-collision_fraction))))
    base=rng.integers(0,Q,size=(unique,dim),dtype=np.int64)
    states=base[np.arange(count)%unique].copy()
    rng.shuffle(states,axis=0)
    return states

def sample_public(projections,noise,n,seed,*,reuse_mask=False):
    """Projection shape [G,M], noise shape [N,M]; one mask per session by default."""
    projections=np.asarray(projections,dtype=np.int64)
    noise=np.asarray(noise,dtype=np.int64)
    if projections.ndim!=2 or noise.ndim!=2 or projections.shape[1]!=noise.shape[1] or n>len(noise):
        raise ValueError("invalid release shapes")
    rng=np.random.default_rng(seed)
    masks=rng.integers(0,Q,size=(1 if reuse_mask else len(projections),projections.shape[1]),dtype=np.int64)
    if reuse_mask: masks=np.repeat(masks,len(projections),axis=0)
    return (projections[:,None,:]+masks[:,None,:]+noise[None,:n,:])%Q

def attack_scores(releases,projections,noise_pmf):
    """Exact marginalized public likelihood is candidate-independent for uniform mask.

    This implementation explicitly marginalizes each possible uniform mask over
    Z_17 for each output coordinate. The attacker knows the discrete noise law,
    projection matrix and candidate states, but not the mask.
    """
    releases=np.asarray(releases,dtype=np.int64)
    projections=np.asarray(projections,dtype=np.int64)
    if releases.ndim!=3 or projections.ndim!=2 or releases.shape[2]!=projections.shape[1]:
        raise ValueError("invalid attack shapes")
    if len(noise_pmf)!=Q or not np.isclose(sum(noise_pmf),1):
        raise ValueError("noise pmf must sum to one")
    # Scores for each target session and each candidate projection.
    scores=np.zeros((len(releases),len(projections)),dtype=np.float64)
    pmf=np.asarray(noise_pmf,dtype=float)
    for target,sequence in enumerate(releases):
        for candidate,p in enumerate(projections):
            logp=0.
            for j in range(projections.shape[1]):
                residual=(sequence[:,j]-p[j])%Q
                # Marginalize one shared mask for the entire release sequence.
                likelihood=np.prod(pmf[(residual[None,:]-np.arange(Q)[:,None])%Q],axis=1)
                val=likelihood.mean()
                logp+=math.log(max(float(val),np.finfo(float).tiny))
            scores[target,candidate]=logp
    return scores

def attack_differences(releases):
    """Mask and projection cancel; checks repeated-release differences."""
    return (releases[:,1:,:]-releases[:,:1,:])%Q

def run(seed=20261028,gallery=32,dim=8,m=8,repeats=RELEASE_COUNTS):
    rng=np.random.default_rng(seed)
    states=make_states(gallery,dim,seed)
    A=rng.integers(0,Q,size=(m,dim),dtype=np.int64)
    projections=(states@A.T)%Q
    unique_states=len(np.unique(states,axis=0))
    unique_projections=len(np.unique(projections,axis=0))
    # Nonuniform, independent, bounded noise; matches the support of the V4 law,
    # but is explicitly illustrative, not a claim of exact frozen noise_probs.
    pmf=np.zeros(Q,dtype=float)
    pmf[[0,1,2,15,16]]=[.4,.2,.1,.1,.2]
    # Independent noise per release and coordinate, shared across sessions only
    # for paired counterfactual comparison; no release observations are shared.
    noise=rng.choice(Q,size=(max(repeats),m),p=pmf)
    normal=sample_public(projections,noise,max(repeats),seed+1)
    compromised=sample_public(projections,noise,max(repeats),seed+1,reuse_mask=True)
    rows=[]
    for n in repeats:
        scores=attack_scores(normal[:,:n,:],projections,pmf)
        # Scores should be exactly state-independent up to floating point error.
        spread=float(np.max(np.ptp(scores,axis=1)))
        diffs=attack_differences(normal[:,:n,:])
        # Same fresh noise across sessions permits exact paired-difference audit;
        # no inference relies on sharing noise across sessions.
        difference_spread=int(np.max(np.ptp(diffs,axis=0))) if diffs.size else 0
        # Positive control: with reused mask and known reference projection,
        # differences of first releases reveal candidate projection differences
        # exactly because the noise draw is paired in this controlled experiment.
        compromised_deltas=(compromised[:,0,:]-compromised[0,0,:])%Q
        expected=(projections-projections[0])%Q
        control_pass=bool(np.array_equal(compromised_deltas,expected))
        rows.append({"releases":n,"max_candidate_log_likelihood_spread":spread,
                     "candidate_independence_pass":spread<1e-8,
                     "repeated_difference_state_independence_pass":difference_spread==0,
                     "reused_mask_positive_control_pass":control_pass})
    return {"schema":"mlpo-v5-repeated-release-marginalization-audit-v1",
            "status":"SYNTHETIC_OPERATOR_AUDIT",
            "seed":seed,"q":Q,"gallery":gallery,"state_dimension":dim,
            "projection_dimension":m,"unique_quantized_states":unique_states,
            "unique_projected_states":unique_projections,
            "collision_fraction":1-unique_states/gallery,
            "noise_pmf_note":"illustrative bounded distribution, not audited frozen V4 probabilities",
            "assumptions":["uniform independent mask per state session",
                           "fixed state and mask across releases",
                           "independent state-independent release noise",
                           "no receiver output or side-channel leakage"],
            "rows":rows,"all_pass":all(all(v for k,v in row.items() if k.endswith("_pass")) for row in rows),
            "limitations":["Synthetic states, not frozen real-model state distribution",
                           "Reused-mask positive control pairs noise for exact algebraic isolation",
                           "No neural reconstruction attacker trained",
                           "No official test accessed","No formal DP or production cryptographic guarantee"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",required=True)
    p.add_argument("--seed",type=int,default=20261028)
    p.add_argument("--gallery",type=int,default=32)
    a=p.parse_args()
    out=Path(a.output_dir)
    if out.exists(): raise FileExistsError("fresh output directory required")
    result=run(seed=a.seed,gallery=a.gallery)
    out.mkdir(parents=True,exist_ok=False)
    (out/"repeated_release_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
