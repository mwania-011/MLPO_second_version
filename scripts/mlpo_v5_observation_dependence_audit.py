"""Inference-only paired observation-dependence audit for a frozen release-aware attacker."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from scripts.mlpo_v5_release_aware_attack import ReleaseAwareDecoder
from scripts.mlpo_v5_real_adaptive_campaign import partitions
from scripts.mlpo_v5_real_multirelease import state_keys
from security_evaluation.models import file_sha256

def errors(model,observations,targets,indices,device,batch_size):
    model.eval();out=[]
    with torch.inference_mode():
        for start in range(0,len(indices),batch_size):
            batch=indices[start:start+batch_size]
            pred=model(observations[batch].to(device)).float()
            y=targets[batch].to(device).float()
            out.extend((pred-y).square().flatten(1).mean(1).cpu().tolist())
    return np.asarray(out,dtype=np.float64)

def audit_subset(model,x,y,indices,seed,device,batch_size,bootstrap):
    indices=list(indices)
    if len(indices)<2:raise ValueError("need at least two held-out examples")
    generator=torch.Generator().manual_seed(seed)
    perm=torch.randperm(len(indices),generator=generator)
    if torch.any(perm==torch.arange(len(indices))):
        # Derangement guarantees every observation is from a different image.
        perm=torch.roll(torch.arange(len(indices)),shifts=1)
    subset=x[indices]
    shuffled=subset[perm]
    zero=torch.zeros_like(subset)
    local=list(range(len(indices)))
    target=y[indices]
    original=errors(model,subset,target,local,device,batch_size)
    shuffled_err=errors(model,shuffled,target,local,device,batch_size)
    zero_err=errors(model,zero,target,local,device,batch_size)
    rng=np.random.default_rng(seed+91)
    delta=shuffled_err-original
    sample=rng.integers(0,len(delta),size=(bootstrap,len(delta)))
    means=delta[sample].mean(axis=1)
    return {"count":len(indices),"original_mse":float(original.mean()),
            "shuffled_mse":float(shuffled_err.mean()),"zero_mse":float(zero_err.mean()),
            "shuffled_minus_original_mse":float(delta.mean()),
            "shuffled_minus_original_bootstrap_95ci":[float(v) for v in np.quantile(means,[.025,.975])],
            "fraction_images_original_better_than_shuffled":float((delta>0).mean()),
            "paired_original_per_image_mse":original.tolist(),
            "paired_shuffled_per_image_mse":shuffled_err.tolist(),
            "paired_zero_per_image_mse":zero_err.tolist(),
            "shuffle_policy":"within-subset derangement; no image retains its own observation"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--bootstrap",type=int,default=2000);p.add_argument("--seed",type=int,default=20261017)
    a=p.parse_args()
    if a.batch_size<1 or a.bootstrap<100:raise ValueError("invalid batch or bootstrap")
    output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    checkpoint_sha=file_sha256(a.checkpoint).lower()
    checkpoint=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    if checkpoint.get("schema")!="mlpo-v5-release-aware-v1":raise ValueError("wrong checkpoint schema")
    source_sha=file_sha256(a.source).lower()
    if checkpoint["source_sha256"].lower()!=source_sha:raise RuntimeError("checkpoint/source hash mismatch")
    bundle=torch.load(a.source,map_location="cpu",weights_only=False)
    if bundle.get("schema")!="mlpo-v5-real-multirelease-v1" or bundle.get("official_test_accessed") is not False:
        raise ValueError("invalid source")
    manifest=json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if manifest["source_sha256"].lower()!=source_sha:raise RuntimeError("manifest/source hash mismatch")
    channels=bundle["channels"]
    ids=list(channels["train"]["ids"])+list(channels["val"]["ids"])
    states=torch.cat((channels["train"]["states"],channels["val"]["states"]))
    images=torch.cat((channels["train"]["images"],channels["val"]["images"])).float()
    condition=checkpoint["condition"];n=int(checkpoint["releases"])
    if condition not in ("v5_public","known_mask") or n not in (1,2,5,10,20,50,100):
        raise ValueError("invalid checkpoint condition/releases")
    x=torch.cat((channels["train"][condition][:,:n],
                 channels["val"][condition][:,:n])).float().contiguous()
    if x.ndim!=3 or x.shape[0]!=50000 or x.shape[-1]!=checkpoint["observation_dim"]:
        raise ValueError("observation shape mismatch")
    idx=manifest["indices"]
    tr,va,seen,unseen=partitions(ids,states,idx["historical_train"],idx["historical_validation"])
    strict=list(map(int,idx["state_disjoint_validation"]))
    strict_train=list(map(int,idx["state_disjoint_train"]))
    keys=state_keys(states)
    if {keys[i] for i in strict}&{keys[i] for i in strict_train}:raise ValueError("state overlap")
    heldout=[i for i in strict if i not in set(tr)]
    model=ReleaseAwareDecoder(checkpoint["observation_dim"],checkpoint["hidden"]).to(a.device)
    model.load_state_dict(checkpoint["state_dict"],strict=True);model.eval()
    subsets={"historical_all":va,"historical_seen_state":seen,
             "historical_unseen_state":unseen,"strict_disjoint_heldout_only":heldout}
    prior=images[tr].mean(0,keepdim=True)
    result={}
    for name,indices in subsets.items():
        result[name]=audit_subset(model,x,images,indices,a.seed,a.device,a.batch_size,a.bootstrap)
        result[name]["mean_image_baseline_mse"]=float((images[indices]-prior).square().mean())
        result[name]["ids"]=[ids[i] for i in indices]
    report={"schema":"mlpo-v5-observation-dependence-audit-v1",
            "checkpoint_sha256":checkpoint_sha,"source_sha256":source_sha,
            "condition":condition,"releases":n,"seed":a.seed,"bootstrap_replicates":a.bootstrap,
            "metrics":result,"official_test_accessed":False,
            "model_training_performed":False,
            "historical_validation_was_used_for_checkpoint_selection":True,
            "strict_disjoint_heldout_only_is_not_a_fully_independent_split":True,
            "caveat":"Shuffle changes the input distribution and may mix state classes; a positive delta is evidence of input dependence, not necessarily image-specific information."}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps({"report":str(output),"checkpoint_sha256":checkpoint_sha,
      "metrics":{k:{field:v[field] for field in ("count","original_mse","shuffled_mse","zero_mse",
      "shuffled_minus_original_mse","shuffled_minus_original_bootstrap_95ci","mean_image_baseline_mse")}
      for k,v in result.items()}},indent=2))
if __name__=="__main__":main()
