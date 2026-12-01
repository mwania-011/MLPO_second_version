"""Repartition the completed REAL-model V5 export without regenerating observations.

No synthetic data, checkpoint reload, official test access, or classifier training.
All 50k CIFAR-10 train images retain their original released sequences.
"""
from __future__ import annotations
import argparse, json, os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from scripts.mlpo_v5_real_multirelease import state_keys, state_audit
from security_evaluation.models import file_sha256

SOURCE_SHA="1a3959aa2ab29ea4bb88f606089b94036e092e510748b731465c91f23f42452f"
EXPECTED_C="8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74"

def balanced_state_split(states, target=5000, seed=20261017):
    """Deterministic group-aware subset-sum targeting IMAGE count, not state count.

    Dynamic programming over attainable sums <= target. Never splits a state group.
    Tie-breaking depends on the seed, never on reconstruction performance.
    """
    keys=state_keys(states)
    groups=defaultdict(list)
    for i,key in enumerate(keys): groups[key].append(i)
    if len(groups)<2: raise ValueError("state-disjoint split requires >=2 groups")
    if not 0<target<len(keys): raise ValueError("target must be inside dataset size")
    ordered=sorted(groups)
    np.random.default_rng(seed).shuffle(ordered)
    # Reachable image counts. Each entry stores predecessor sum and group index.
    # Immutable linked nodes avoid incorrect backtracking when a sum is improved.
    nodes=[(-1,-1)]
    reachable={0:0}
    for gi,key in enumerate(ordered):
        size=len(groups[key])
        for s,node in sorted(list(reachable.items()),reverse=True):
            new=s+size
            if new<=target and new not in reachable:
                nodes.append((node,gi))
                reachable[new]=len(nodes)-1
    best=max(reachable)
    if best==0: raise ValueError("no state group fits target")
    chosen=set()
    node=reachable[best]
    while node:
        prev,gi=nodes[node]
        chosen.add(ordered[gi])
        node=prev
    train=[i for i,k in enumerate(keys) if k not in chosen]
    val=[i for i,k in enumerate(keys) if k in chosen]
    if len(val)!=best or not train or set(keys[i] for i in train)&set(keys[i] for i in val):
        raise RuntimeError("invalid group partition")
    return train,val

def _merge_channel(channels,key):
    tr=channels["train"][key]
    va=channels["val"][key]
    if isinstance(tr,torch.Tensor):
        return torch.cat((tr,va),dim=0)
    return list(tr)+list(va)

def repartition(source,output,*,expected_sha=SOURCE_SHA,target=5000,seed=20261017,
                data_root=None):
    src=Path(source);dst=Path(output)
    if dst.exists(): raise FileExistsError(f"output already exists: {dst}")
    actual=file_sha256(src).lower()
    if actual!=expected_sha.lower(): raise RuntimeError(f"source hash mismatch: {actual}")
    # Existing artifact contains training images only; do not load official test.
    bundle=torch.load(src,map_location="cpu",weights_only=False)
    if bundle.get("schema")!="mlpo-v5-real-multirelease-v1":
        raise ValueError("unexpected real-model export schema")
    if bundle.get("official_test_accessed") is not False:
        raise ValueError("source must attest official test was not accessed")
    if bundle["checkpoint_sha256"]["stage_c"].lower()!=EXPECTED_C:
        raise ValueError("source frozen Stage C hash mismatch")
    ch=bundle["channels"]
    required=("ids","images","states","v5_public","known_mask")
    if set(ch)!={"train","val"}: raise ValueError("unexpected partitions")
    all_data={k:_merge_channel(ch,k) for k in required}
    ids=all_data["ids"];states=all_data["states"]
    if len(ids)!=50000 or len(set(ids))!=50000: raise ValueError("expected 50k distinct CIFAR-10 training IDs")
    if any(not str(x).startswith("cifar10_train:") for x in ids):
        raise ValueError("non-training image ID detected")
    if any(len(all_data[k])!=len(ids) for k in required):
        raise ValueError("observation alignment mismatch")
    if any(all_data[k].shape[1]!=bundle["max_releases"] for k in ("v5_public","known_mask")):
        raise ValueError("release-count mismatch")
    tr,va=balanced_state_split(states,target=target,seed=seed)
    A=bundle["projection_matrix"];q=int(bundle["operator"]["q"])
    audit=state_audit(states[tr],states[va],A,q)
    if audit["validation_state_seen_in_train"] or audit["validation_projection_seen_in_train"]:
        raise RuntimeError("state/projection overlap")
    result_channels={}
    for name,idx in (("train",tr),("val",va)):
        result_channels[name]={k:([ids[i] for i in idx] if k=="ids" else all_data[k][idx].contiguous())
                               for k in required}
    # Optional real CIFAR-10 labels used only to audit class balance, never to choose split.
    class_audit=None
    if data_root:
        from torchvision.datasets import CIFAR10
        ds=CIFAR10(str(data_root),train=True,download=False)
        labels=np.asarray(ds.targets,dtype=np.int64)
        if len(labels)!=50000: raise ValueError("CIFAR-10 label count mismatch")
        def counts(idx):
            values=[int(labels[int(ids[i].split(":")[-1])]) for i in idx]
            return {str(k):int(v) for k,v in sorted(Counter(values).items())}
        class_audit={"train":counts(tr),"validation":counts(va),
                     "labels_used_for_split_selection":False}
    old_audit=bundle["state_disjoint_audit"]
    result={"schema":"mlpo-v5-real-multirelease-balanced-v2",
            "source_sha256":actual,"checkpoint_sha256":bundle["checkpoint_sha256"],
            "operator":bundle["operator"],"projection_matrix":A,
            "max_releases":bundle["max_releases"],"channels":result_channels,
            "historical_split_audit":bundle["historical_split_audit"],
            "previous_state_disjoint_audit":old_audit,
            "balanced_state_disjoint_audit":audit,
            "class_audit":class_audit,
            "split_policy":{"target_validation_images":target,
                            "achieved_validation_images":len(va),
                            "seed":seed,"algorithm":"group-aware subset-sum, largest attainable <= target",
                            "uses_reconstruction_metrics":False,
                            "reuses_original_real_release_sequences":True},
            "official_test_accessed":False}
    dst.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation prevents overwriting existing evidence.
    with dst.open("xb") as f: torch.save(result,f)
    if file_sha256(src).lower()!=actual: raise RuntimeError("source changed during repartition")
    return {"output":str(dst),"sha256":file_sha256(dst),
            "source_sha256":actual,
            "train_images":len(tr),"validation_images":len(va),
            "train_unique_states":audit["train_unique_states"],
            "validation_unique_states":audit["validation_unique_states"],
            "validation_state_seen_in_train":audit["validation_state_seen_in_train"],
            "validation_projection_seen_in_train":audit["validation_projection_seen_in_train"],
            "class_audit":class_audit}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--expected-sha",default=SOURCE_SHA)
    p.add_argument("--target-validation",type=int,default=5000)
    p.add_argument("--seed",type=int,default=20261017)
    p.add_argument("--data-root",default=None)
    a=p.parse_args()
    print(json.dumps(repartition(a.source,a.output,expected_sha=a.expected_sha,
          target=a.target_validation,seed=a.seed,data_root=a.data_root),indent=2))
if __name__=="__main__":main()
