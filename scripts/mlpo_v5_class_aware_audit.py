"""Real-model state-group histogram and class-aware disjoint split audit.

Reads frozen 50k training observation bundle; writes only JSON index manifest.
Uses SciPy MILP to globally minimize weighted absolute class/count deviations.
No synthetic experiment, no test-set access, no model training.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
from scripts.mlpo_v5_real_multirelease import state_keys
from scripts.mlpo_v5_balanced_repartition import SOURCE_SHA, EXPECTED_C
from security_evaluation.models import file_sha256
from security_evaluation.observation_export_r2 import _indices

def state_group_histograms(states,labels):
    keys=state_keys(states)
    if len(keys)!=len(labels): raise ValueError("label/state count mismatch")
    groups=defaultdict(list)
    for i,k in enumerate(keys): groups[k].append(i)
    ordered=sorted(groups)
    hist=np.zeros((len(ordered),10),dtype=np.int64)
    for j,k in enumerate(ordered):
        hist[j]=np.bincount(np.asarray(labels)[groups[k]],minlength=10)
    return ordered,groups,hist

def optimize_partition(hist,target=5000,seed=20261017,time_limit=120,allowed_deviation=250):
    """Exact MILP optimization when solver reports optimal; otherwise best incumbent.

    Objective is total absolute per-class deviation, with smaller total-size
    deviation tie-breaker. Each state group is selected entirely or not at all.
    """
    h=np.asarray(hist,dtype=np.int64)
    if h.ndim!=2 or h.shape[1]!=10 or np.any(h<0): raise ValueError("hist must be nonnegative Gx10")
    n=len(h)
    if n<2 or target<=0 or target>=int(h.sum()): raise ValueError("invalid groups/target")
    desired=np.full(10,target/10,dtype=float)
    # Variables: n binary groups, 10 positive + 10 negative class deviations,
    # and two total-size deviations.
    cols=n+22
    A=lil_matrix((11,cols),dtype=float)
    A[:10,:n]=h.T
    A[10,:n]=h.sum(axis=1)
    for c in range(10):
        A[c,n+c]=-1
        A[c,n+10+c]=1
    A[10,n+20]=-1;A[10,n+21]=1
    rhs=np.r_[desired,float(target)]
    objective=np.r_[np.zeros(n),np.ones(20),np.array([0.01,0.01])]
    upper=np.r_[np.ones(n),np.full(22,np.inf)]
    integrality=np.r_[np.ones(n),np.zeros(22)]
    # No randomization needed: sorted state hashes define deterministic variable order.
    result=milp(objective,integrality=integrality,bounds=Bounds(np.zeros(cols),upper),
                constraints=LinearConstraint(A.tocsr(),rhs,rhs),
                options={"time_limit":float(time_limit),"mip_rel_gap":0.0})
    if result.x is None: raise RuntimeError(f"MILP produced no feasible incumbent: {result.message}")
    selected=result.x[:n]>0.5
    actual=h[selected].sum(axis=0)
    count=int(actual.sum())
    if not selected.any() or selected.all(): raise RuntimeError("degenerate split")
    max_dev=int(np.max(np.abs(actual-target/10)))
    status="optimal" if result.status==0 else "feasible_not_proven_optimal"
    acceptable=(abs(count-target)<=allowed_deviation and max_dev<=allowed_deviation)
    return selected,{"solver_status":status,"solver_message":str(result.message),
                     "optimality_proven":result.status==0,
                     "target_validation_images":target,"actual_validation_images":count,
                     "target_per_class":target/10,"validation_class_counts":actual.astype(int).tolist(),
                     "max_class_deviation":max_dev,"allowed_deviation":allowed_deviation,
                     "acceptable":bool(acceptable),"objective":float(result.fun),
                     "seed":seed,"seed_used_for_selection":False}

def audit(source,data_root,output,*,expected_sha=SOURCE_SHA,target=5000,
          time_limit=120,allowed_deviation=250,seed=20261017):
    src=Path(source);dst=Path(output)
    if dst.exists(): raise FileExistsError(dst)
    sha=file_sha256(src).lower()
    if sha!=expected_sha.lower(): raise RuntimeError("source SHA256 mismatch")
    b=torch.load(src,map_location="cpu",weights_only=False)
    if b.get("schema")!="mlpo-v5-real-multirelease-v1" or b.get("official_test_accessed") is not False:
        raise ValueError("expected real-model train-only v1 export")
    if b["checkpoint_sha256"]["stage_c"].lower()!=EXPECTED_C: raise ValueError("checkpoint mismatch")
    ch=b["channels"]
    ids=list(ch["train"]["ids"])+list(ch["val"]["ids"])
    states=torch.cat((ch["train"]["states"],ch["val"]["states"]))
    if len(ids)!=50000 or len(set(ids))!=50000: raise ValueError("expected 50k unique train IDs")
    from torchvision.datasets import CIFAR10
    ds=CIFAR10(str(data_root),train=True,download=False)
    if len(ds.targets)!=50000: raise ValueError("unexpected CIFAR train size")
    image_indices=[]
    for x in ids:
        prefix,sep,num=x.partition(":")
        if prefix!="cifar10_train" or not sep or not num.isdecimal(): raise ValueError("non-train ID")
        image_indices.append(int(num))
    if sorted(image_indices)!=list(range(50000)): raise ValueError("missing/duplicate train IDs")
    labels=np.asarray(ds.targets,dtype=np.int64)[image_indices]
    keys,groups,hist=state_group_histograms(states,labels)
    selected,report=optimize_partition(hist,target=target,seed=seed,time_limit=time_limit,
                                       allowed_deviation=allowed_deviation)
    val_keys={keys[i] for i in np.flatnonzero(selected)}
    all_keys=state_keys(states)
    val=[i for i,k in enumerate(all_keys) if k in val_keys]
    train=[i for i,k in enumerate(all_keys) if k not in val_keys]
    if len(val)!=report["actual_validation_images"] or set(all_keys[i] for i in train)&val_keys:
        raise RuntimeError("state overlap or count mismatch")
    # Audit projection overlap using actual frozen operator matrix.
    A=b["projection_matrix"].to(torch.int64);q=int(b["operator"]["q"])
    projected=state_keys((states.to(torch.int64)@A.T)%q)
    overlap=len(set(projected[i] for i in train)&set(projected[i] for i in val))
    if overlap: raise RuntimeError(f"projected-state overlap: {overlap}")
    original_train,original_val,source_split=_indices(Path(data_root),ds.targets,seed,None)
    # Historical split is expressed as CIFAR index; map into source-bundle ordering.
    lookup={idx:i for i,idx in enumerate(image_indices)}
    htr=[lookup[int(i)] for i in original_train]
    hva=[lookup[int(i)] for i in original_val]
    hist_train_keys={all_keys[i] for i in htr}
    historical_seen=[i for i in hva if all_keys[i] in hist_train_keys]
    historical_unseen=[i for i in hva if all_keys[i] not in hist_train_keys]
    per_group=[{"state_sha256":k,"image_count":int(hist[j].sum()),
                "class_histogram":hist[j].astype(int).tolist(),
                "validation_selected":bool(selected[j])}
               for j,k in enumerate(keys)]
    report.update({"source_sha256":sha,"source":str(src),
        "state_group_count":len(keys),
        "validation_unique_states":int(selected.sum()),
        "training_unique_states":int((~selected).sum()),
        "projected_state_overlap":overlap,
        "train_class_counts":np.bincount(labels[train],minlength=10).tolist(),
        "historical_split_source":str(source_split),
        "historical_validation_seen_state_count":len(historical_seen),
        "historical_validation_unseen_state_count":len(historical_unseen),
        "class_flags":[{"class":c,"validation_count":int(report["validation_class_counts"][c]),
                        "deviation":int(report["validation_class_counts"][c]-target/10),
                        "outside_tolerance":bool(abs(report["validation_class_counts"][c]-target/10)>allowed_deviation)}
                       for c in range(10)],
        "group_histograms":per_group,
        "indices":{"state_disjoint_train":train,"state_disjoint_validation":val,
                   "historical_train":htr,"historical_validation":hva,
                   "historical_validation_seen_state":historical_seen,
                   "historical_validation_unseen_state":historical_unseen},
        "primary_model_selection":"state_disjoint" if report["acceptable"] else "historical_stratified",
        "secondary_diagnostic":"historical_seen_unseen" if report["acceptable"] else "state_disjoint",
        "limitations":["MILP may return feasible incumbent before optimality proof",
                       "State-disjoint partitions can have distribution shift even with class balance",
                       "No reconstruction attacker trained; no security claim established"]})
    if file_sha256(src).lower()!=sha: raise RuntimeError("source changed during audit")
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    return {k:v for k,v in report.items() if k not in ("group_histograms","indices")}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--data-root",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--expected-sha",default=SOURCE_SHA)
    p.add_argument("--target-validation",type=int,default=5000)
    p.add_argument("--time-limit",type=float,default=120)
    p.add_argument("--allowed-deviation",type=int,default=250)
    p.add_argument("--seed",type=int,default=20261017)
    a=p.parse_args()
    print(json.dumps(audit(a.source,a.data_root,a.output,expected_sha=a.expected_sha,
          target=a.target_validation,time_limit=a.time_limit,
          allowed_deviation=a.allowed_deviation,seed=a.seed),indent=2))
if __name__=="__main__":main()
