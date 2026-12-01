"""Phase 2B read-only inputs, fresh-output FiLM recovery and utility calibration."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import torch
from security_evaluation.phase2_protocol import validate_plan,select_utility_match,sha256
from security_evaluation.reconstruction_r4_diagnostics import fit_validation_attacker,shuffled_observation_control

def tasks(plan):
    validate_plan(dict(plan,status="NOT_APPROVED_NO_GPU_TRAINING"))
    return [(condition,control,seed) for condition in plan["conditions"]
            for control in plan["controls"] for seed in plan["seeds"]]

def partition(channel):
    """Intentionally never reads test keys; verifies independent train/validation IDs."""
    ids0=list(map(str,channel["train_ids"]))
    ids1=list(map(str,channel["val_ids"]))
    if len(ids0)!=len(set(ids0)) or len(ids1)!=len(set(ids1)) or set(ids0)&set(ids1):
        raise ValueError("train/validation IDs overlap or repeat")
    return tuple(torch.as_tensor(channel[k]).float() for k in
                 ("train_obs","train_images","val_obs","val_images"))

def validate_public_pair(bundle, plan):
    """Fail closed on paired train/validation identities and targets; never read test keys."""
    import numpy as np
    if bundle.get("schema") != "mlpo-reconstruction-r2-observation-bundle-v1":
        raise ValueError("unexpected observation bundle schema")
    channels = bundle["channels"]
    if any(name not in channels for name in plan["conditions"]):
        raise ValueError("missing public observation channel")
    a, b = (channels[name] for name in plan["conditions"])
    for split, count in (("train", 45000), ("val", 5000)):
        ids_a = np.asarray(a[f"{split}_ids"])
        ids_b = np.asarray(b[f"{split}_ids"])
        if ids_a.ndim != 1 or len(ids_a) != count or not np.array_equal(ids_a, ids_b):
            raise ValueError(f"{split} cross-condition ID alignment failure")
        if len(np.unique(ids_a)) != count:
            raise ValueError(f"{split} repeated IDs")
        images_a, images_b = a[f"{split}_images"], b[f"{split}_images"]
        if images_a.shape != (count, 3, 32, 32) or not torch.equal(images_a, images_b):
            raise ValueError(f"{split} cross-condition target alignment failure")
        for channel in (a, b):
            obs = channel[f"{split}_obs"]
            if obs.shape != (count, 64) or not bool(torch.isfinite(obs).all()):
                raise ValueError(f"{split} invalid public observation tensor")
    if set(map(str, a["train_ids"])) & set(map(str, a["val_ids"])):
        raise ValueError("train/validation IDs overlap")
    return True


def atomic_json(path:Path,data:dict):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    if tmp.exists():
        raise FileExistsError(tmp)
    try:
        with tmp.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
        os.replace(tmp,path)
    finally:
        if tmp.exists():
            tmp.unlink()

def validation_per_image_mse(model, observations, targets, *, device, batch_size):
    """Best-checkpoint per-image RGB MSE, in frozen validation order."""
    from torch.nn import functional as F
    values = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(observations), batch_size):
            xb = observations[start:start + batch_size].to(device).float()
            yb = targets[start:start + batch_size].to(device).float()
            pred = model(xb)
            errors = (pred - yb).square().flatten(1).mean(1)
            if not bool(torch.isfinite(errors).all()):
                raise ValueError("nonfinite per-image validation errors")
            values.extend(errors.cpu().tolist())
    if len(values) != len(observations):
        raise ValueError("validation error length mismatch")
    return values


def atomic_checkpoint(path, payload):
    """Create a new checkpoint without overwriting existing files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(payload, f)


def run_film(bundle_path:Path,plan:dict,output:Path,*,device:str,benchmark:bool=False):
    """One-epoch benchmark is one fit only; full campaign requires separate approval flag."""
    validate_plan(dict(plan,status="NOT_APPROVED_NO_GPU_TRAINING"))
    if not benchmark and plan["status"]!="APPROVED_GPU_TRAINING":
        raise PermissionError("full FiLM campaign requires an explicitly approved config")
    if sha256(bundle_path)!=plan["bundle_sha256"]:
        raise ValueError("frozen bundle hash mismatch")
    if output.exists() and not output.is_dir():
        raise FileExistsError(output)
    # Trusted, pinned local research artifact only (pickle-capable load).
    bundle=torch.load(bundle_path,map_location="cpu",weights_only=False)
    validate_public_pair(bundle,plan)
    jobs=tasks(plan)
    if benchmark:
        jobs=jobs[:1]
    for condition,control,seed in jobs:
        name=f"{condition}_{control}_{seed}"+("_benchmark" if benchmark else "")
        result=output/(name+".json")
        checkpoint=output/(name+".pt")
        errors_path=output/(name+"_val_errors.json")
        if result.exists():
            prior=json.loads(result.read_text(encoding="utf-8"))
            if prior.get("schema")!="mlpo-phase2b-film-fit-v1" or prior.get("bundle_sha256")!=plan["bundle_sha256"] or prior.get("task")!=[condition,control,seed]:
                raise ValueError("existing fit report does not match immutable identity")
            if not checkpoint.exists() or not errors_path.exists():
                raise ValueError("existing report missing reproducibility artifacts")
            continue
        if checkpoint.exists() or errors_path.exists():
            raise FileExistsError("partial existing fit artifacts; manual audit required")
        channel=bundle["channels"][condition]
        tx,ty,vx,vy=partition(channel)
        if control=="shuffled":
            tx=shuffled_observation_control(tx,seed=seed+101)
        meta,model=fit_validation_attacker(tx,ty,vx,vy,architecture=plan["architecture"],
            seed=seed,epochs=1 if benchmark else plan["epochs_per_fit"],
            batch_size=plan["batch_size"],learning_rate=plan["learning_rate"],device=device,
            return_model=True)
        errors=validation_per_image_mse(model,vx,vy,device=device,batch_size=plan["batch_size"])
        mean_error=sum(errors)/len(errors)
        if abs(mean_error-meta["best_validation_mse"])>1e-5:
            raise ValueError("per-image validation MSE disagrees with selected checkpoint")
        atomic_checkpoint(checkpoint,{"schema":"mlpo-phase2b-selected-decoder-v1",
            "task":[condition,control,seed],"bundle_sha256":plan["bundle_sha256"],
            "best_epoch":meta["best_epoch"],"architecture":plan["architecture"],
            "input_dim":int(vx.shape[1]),
            "model_state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}})
        atomic_json(errors_path,{"schema":"mlpo-phase2b-validation-errors-v1",
            "task":[condition,control,seed],"bundle_sha256":plan["bundle_sha256"],
            "val_ids":list(map(str,channel["val_ids"])),
            "per_image_mse":errors,"mean_mse":mean_error,
            "official_test_accessed":False})
        atomic_json(result,{"schema":"mlpo-phase2b-film-fit-v1","status":"PASS",
            "task":[condition,control,seed],"bundle_sha256":plan["bundle_sha256"],
            "benchmark_only":benchmark,"train_examples":len(tx),"validation_examples":len(vx),
            "metadata":meta,"official_test_accessed":False,
            "checkpoint_sha256":sha256(checkpoint),
            "validation_errors_sha256":sha256(errors_path),
            "control_semantics":"training observation permutation; validation remains paired"})
    if sha256(bundle_path)!=plan["bundle_sha256"]:
        raise ValueError("bundle changed during execution")
    return {"jobs":len(jobs),"benchmark":benchmark,"training_performed":True}

def calibrate_from_validation_logits(clean_logits,labels,candidate_logits,noise_stds):
    """Accept only validation logits computed with frozen receiver, never test."""
    if len(candidate_logits)!=len(noise_stds):
        raise ValueError("candidate count mismatch")
    labels=torch.as_tensor(labels).long()
    rows=[]
    for sigma,logits in zip(noise_stds,candidate_logits):
        logits=torch.as_tensor(logits)
        if logits.ndim!=2 or logits.shape!=(len(labels),10) or not torch.isfinite(logits).all():
            raise ValueError("invalid frozen receiver logits")
        rows.append({"noise_std":float(sigma),"validation_accuracy_percent":
                     float((logits.argmax(1)==labels).float().mean())*100})
    selection=select_utility_match(rows)
    return {"schema":"mlpo-phase2b-gaussian-validation-v1","status":selection["status"],
            "selection":selection,"candidate_rows":rows,"official_test_used":False,
            "receiver_retrained":False,"formal_dp_claim":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/phase2_confirmatory.json"))
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--benchmark-one-epoch",action="store_true")
    p.add_argument("--approved-full-run",action="store_true")
    a=p.parse_args()
    if a.benchmark_one_epoch==a.approved_full_run:
        p.error("choose exactly one execution mode")
    plan=json.loads(a.config.read_text(encoding="utf-8"))
    if a.approved_full_run:
        if plan["status"]!="APPROVED_GPU_TRAINING":
            p.error("full campaign requires approved status in separate approved configuration")
        # Approval is explicit; all other protocol invariants remain frozen.
    result=run_film(a.bundle,plan,a.output_dir,device=a.device,benchmark=a.benchmark_one_epoch)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
