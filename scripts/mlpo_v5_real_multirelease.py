"""Real frozen-model quantized-state audit and multi-release exporter.

Reads CIFAR-10 TRAIN ONLY. No synthetic states, no test-set access, no classifier training.
Creates a new artifact; never changes frozen checkpoints or previous experiments.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from mlpo_v5.keyed_release import StateMaskSession, sample_v4_noise, center_modular
from security_evaluation.observation_export_r2 import (
    _load_frozen_models, _load_raw_cifar, _indices, _normalize, _raw_tensor,
    adapter_transform,
)
from security_evaluation.models import file_sha256

EXPECTED_A="581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47"
EXPECTED_C="8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74"
COUNTS=(1,2,5,10,20,50,100)

def state_keys(states):
    a=np.ascontiguousarray(torch.as_tensor(states,dtype=torch.int64).cpu().numpy())
    if a.ndim!=2: raise ValueError("expected [images,state_dim]")
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in a]

def state_audit(train_states,val_states,A,q=17):
    tr=torch.as_tensor(train_states,dtype=torch.int64)
    va=torch.as_tensor(val_states,dtype=torch.int64)
    matrix=torch.as_tensor(A,dtype=torch.int64)
    if tr.ndim!=2 or va.ndim!=2 or tr.shape[1]!=va.shape[1] or matrix.shape[1]!=tr.shape[1]:
        raise ValueError("state/projection shape mismatch")
    tk=state_keys(tr);vk=state_keys(va)
    tp=state_keys((tr@matrix.T)%q);vp=state_keys((va@matrix.T)%q)
    counts={k:tk.count(k) for k in set(tk)}
    return {"train_images":len(tr),"validation_images":len(va),
            "train_unique_states":len(set(tk)),"validation_unique_states":len(set(vk)),
            "train_unique_projections":len(set(tp)),"validation_unique_projections":len(set(vp)),
            "train_collision_images":len(tk)-len(set(tk)),
            "validation_collision_images":len(vk)-len(set(vk)),
            "validation_state_seen_in_train":sum(k in set(tk) for k in vk),
            "validation_projection_seen_in_train":sum(k in set(tp) for k in vp),
            "largest_train_state_group":max(counts.values(),default=0),
            "train_state_keys":tk,"validation_state_keys":vk,
            "train_projection_keys":tp,"validation_projection_keys":vp}

def group_disjoint_split(states,seed=20261017,val_fraction=.1):
    """Strict state-group split; may differ from original 45k/5k image split."""
    keys=state_keys(states)
    groups={}
    for i,k in enumerate(keys): groups.setdefault(k,[]).append(i)
    if len(groups)<2: raise ValueError("fewer than two distinct states: state-disjoint validation impossible")
    unique=sorted(groups)
    rng=np.random.default_rng(seed)
    rng.shuffle(unique)
    nval=max(1,min(len(unique)-1,int(round(len(unique)*val_fraction))))
    vkeys=set(unique[:nval])
    train=[i for i,k in enumerate(keys) if k not in vkeys]
    val=[i for i,k in enumerate(keys) if k in vkeys]
    assert set(state_keys(torch.as_tensor(states)[train])).isdisjoint(
        state_keys(torch.as_tensor(states)[val]))
    return train,val

def releases_for_state(state,A,operator,count,*,noise_generator):
    """True V5 StateMaskSession, authentic V4 noise, independent session mask."""
    session=StateMaskSession(state.cpu().to(torch.int64),A.cpu().to(torch.int64),q=int(operator.q))
    public=[];known=[];raw=[]
    try:
        for _ in range(count):
            noise=sample_v4_noise(operator,generator=noise_generator)
            release=session.release(noise)
            public.append(center_modular(release,int(operator.q)).float()/int(operator.q))
            known.append(session.trusted_input(release))
            raw.append(release)
        return torch.stack(public),torch.stack(known),torch.stack(raw)
    finally: session.close()

@torch.inference_mode()
def export(*,data_root,stage_a,stage_c,output,device="cuda",seed=20261017,batch_size=128,
           max_releases=100,split_file=None):
    if max_releases not in COUNTS: raise ValueError("max_releases must be one of "+str(COUNTS))
    out=Path(output)
    if out.exists(): raise FileExistsError(out)
    a=Path(stage_a);c=Path(stage_c)
    before={"stage_a":file_sha256(a).lower(),"stage_c":file_sha256(c).lower()}
    if before!={"stage_a":EXPECTED_A,"stage_c":EXPECTED_C}: raise RuntimeError("frozen checkpoint SHA mismatch")
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    dev=torch.device(device)
    _,model,loaded=_load_frozen_models(a,c,dev)
    if loaded["stage_a_checkpoint_sha256"].lower()!=EXPECTED_A or loaded["protected_checkpoint_sha256"].lower()!=EXPECTED_C:
        raise RuntimeError("loaded checkpoint hashes mismatch")
    # Intentionally does not call _load_raw_cifar, which also loads official test.
    from torchvision.datasets import CIFAR10
    data_root=Path(data_root)
    if not data_root.exists(): raise FileNotFoundError(data_root)
    train_ds=CIFAR10(str(data_root),train=True,download=False,transform=None)
    original_train,original_val,split_source=_indices(data_root,train_ds.targets,seed,Path(split_file) if split_file else None)
    A=model.operator.A.detach().cpu().to(torch.int64)
    states=[];images=[];ids=[]
    for start in range(0,len(train_ds),batch_size):
        indices=list(range(start,min(start+batch_size,len(train_ds))))
        raw=_raw_tensor(train_ds.data,indices)
        h=model.adapter(model.encoder(_normalize(raw).to(dev)))
        h=adapter_transform(h,float(model.adapter_bound),float(model.adapter_tanh_temperature))
        state=torch.remainder(torch.floor(float(model.operator.gamma)*h+0.5).to(torch.int64),int(model.operator.q))
        states.append(state.cpu());images.append(raw.cpu());ids.extend([f"cifar10_train:{i}" for i in indices])
    states=torch.cat(states);images=torch.cat(images)
    historical=state_audit(states[original_train],states[original_val],A,int(model.operator.q))
    train_idx,val_idx=group_disjoint_split(states,seed=seed)
    disjoint=state_audit(states[train_idx],states[val_idx],A,int(model.operator.q))
    if disjoint["validation_state_seen_in_train"]!=0: raise RuntimeError("state leakage")
    generator=torch.Generator(device="cpu").manual_seed(seed+1907)
    # Real release sequences; fresh independent OS-backed masks from StateMaskSession.
    # Store per-session public and compromised channels, not secret masks.
    channels={}
    for name,idx in (("train",train_idx),("val",val_idx)):
        pub=[];known=[]
        for i in idx:
            p,k,_=releases_for_state(states[i],A,model.operator,max_releases,noise_generator=generator)
            pub.append(p);known.append(k)
        channels[name]={"ids":[ids[i] for i in idx],"images":images[idx],
                        "states":states[idx],"v5_public":torch.stack(pub),
                        "known_mask":torch.stack(known)}
    after={"stage_a":file_sha256(a).lower(),"stage_c":file_sha256(c).lower()}
    if before!=after: raise RuntimeError("checkpoint changed during export")
    payload={"schema":"mlpo-v5-real-multirelease-v1","checkpoint_sha256":before,
             "operator":{"q":int(model.operator.q),"gamma":int(model.operator.gamma),
                         "matrix_seed":71017,"noise_values":model.operator.noise_values.detach().cpu(),
                         "noise_probs":model.operator.noise_probs.detach().cpu()},
             "projection_matrix":A,"max_releases":max_releases,
             "historical_split_audit":historical,"state_disjoint_audit":disjoint,
             "split_source":split_source,"channels":channels,
             "official_test_accessed":False,
             "limitations":["Known-mask condition is receiver-equivalent unmasking; not mask reuse",
                            "Repeated samples from the same state are not guaranteed independent images",
                            "No adaptive attacker trained by exporter"]}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as f:torch.save(payload,f)
    return {"output":str(out),"sha256":file_sha256(out),"historical_split_audit":
            {k:v for k,v in historical.items() if not k.endswith("_keys")},
            "state_disjoint_audit":{k:v for k,v in disjoint.items() if not k.endswith("_keys")},
            "train_count":len(train_idx),"val_count":len(val_idx),"max_releases":max_releases}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",required=True)
    p.add_argument("--stage-a",required=True)
    p.add_argument("--stage-c",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--max-releases",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--seed",type=int,default=20261017)
    a=p.parse_args()
    print(json.dumps(export(data_root=a.data_root,stage_a=a.stage_a,stage_c=a.stage_c,
          output=a.output,device=a.device,max_releases=a.max_releases,
          batch_size=a.batch_size,seed=a.seed),indent=2))
if __name__=="__main__":main()
