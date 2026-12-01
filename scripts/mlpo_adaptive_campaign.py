"""Adaptive validation-only reconstruction campaign: conv and observation U-Net.
Frozen R2 bundle is read-only. Official test remains locked; this runner only
indexes train/val keys, and does not report test-isolation of deserialization.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from security_evaluation.phase2b import partition, validate_public_pair, validation_per_image_mse, atomic_checkpoint, atomic_json
from security_evaluation.reconstruction_r4_diagnostics import fit_validation_attacker
from security_evaluation.mlpo_final_evaluation import sha256
from scripts.mlpo_validation_evidence import paired_effect, load_errors

ARCHS=("conv","observation_unet")
CONDITIONS=("v4_public","v5_public")
SEEDS=(20261017,20261018,20261019)
def jobs():
    return [(arch,seed,c) for arch in ARCHS for seed in SEEDS for c in CONDITIONS]
def paths(root,arch,seed,condition):
    stem=f"adaptive_{arch}_{condition}_paired_{seed}"
    return tuple(Path(root)/(stem+suffix) for suffix in (".pt",".json","_val_errors.json"))
def validate_artifacts(root,arch,seed,condition,bundle_hash):
    ckpt,report,errors=paths(root,arch,seed,condition)
    if not all(p.exists() for p in (ckpt,report,errors)):
        if any(p.exists() for p in (ckpt,report,errors)):
            raise RuntimeError(f"partial existing artifacts: {ckpt}")
        return False
    r=json.loads(report.read_text(encoding="utf-8"))
    if r.get("task")!=[arch,condition,"paired",seed] or r.get("bundle_sha256")!=bundle_hash:
        raise RuntimeError(f"artifact identity mismatch: {report}")
    if r.get("checkpoint_sha256")!=sha256(ckpt) or r.get("validation_errors_sha256")!=sha256(errors):
        raise RuntimeError(f"artifact SHA mismatch: {report}")
    load_errors(errors,(condition,"paired",seed),bundle_hash)
    return True
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/mlpo_final_evaluation.json")
    p.add_argument("--bundle")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--device",default="cuda")
    p.add_argument("--status-only",action="store_true")
    args=p.parse_args()
    if not 1<=args.epochs<=40: p.error("epochs must be 1..40")
    plan=json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if plan["official_test"]["status"]!="LOCKED" or plan["conditions"]!=list(CONDITIONS) or plan["seeds"]!=list(SEEDS):
        raise RuntimeError("frozen protocol mismatch")
    root=Path(args.output_dir)
    records=[{"architecture":a,"seed":s,"condition":c,
              "verified":validate_artifacts(root,a,s,c,plan["bundle_sha256"])} for a,s,c in jobs()]
    if args.status_only:
        print(json.dumps({"jobs":len(records),"verified":sum(r["verified"] for r in records),"tasks":records},indent=2))
        return
    if args.device!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no silent CPU fallback")
    bundle_path=Path(args.bundle or plan["frozen_bundle"])
    if sha256(bundle_path).lower()!=plan["bundle_sha256"].lower():
        raise RuntimeError("frozen observation bundle hash mismatch")
    # The historical artifact contains test tensors; torch.load deserializes them.
    # Training, validation selection, and metric reporting access train/val keys only.
    bundle=torch.load(bundle_path,map_location="cpu",weights_only=False)
    validate_public_pair(bundle,plan)
    for arch,seed,condition in jobs():
        ckpt,report,errors=paths(root,arch,seed,condition)
        if validate_artifacts(root,arch,seed,condition,plan["bundle_sha256"]):
            print(f"[VERIFIED] {arch} {seed} {condition}",flush=True)
            continue
        channel=bundle["channels"][condition]
        tx,ty,vx,vy=partition(channel)
        print(f"[TRAIN] {arch} {seed} {condition} epochs={args.epochs}",flush=True)
        meta,model=fit_validation_attacker(tx,ty,vx,vy,architecture=arch,seed=seed,
            epochs=args.epochs,batch_size=128,learning_rate=.001,device=args.device,return_model=True)
        per_image=validation_per_image_mse(model,vx,vy,device=args.device,batch_size=128)
        if abs(np.mean(per_image)-meta["best_validation_mse"])>1e-5:
            raise RuntimeError("best-checkpoint validation MSE mismatch")
        atomic_checkpoint(ckpt,{"schema":"mlpo-adaptive-reconstruction-checkpoint-v1",
            "task":[arch,condition,"paired",seed],"bundle_sha256":plan["bundle_sha256"],
            "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}})
        atomic_json(errors,{"schema":"mlpo-adaptive-reconstruction-validation-errors-v1",
            "task":[condition,"paired",seed],"architecture":arch,"bundle_sha256":plan["bundle_sha256"],
            "val_ids":list(map(str,channel["val_ids"])),"per_image_mse":per_image,
            "official_test_accessed":False})
        atomic_json(report,{"schema":"mlpo-adaptive-reconstruction-fit-v1",
            "task":[arch,condition,"paired",seed],"bundle_sha256":plan["bundle_sha256"],
            "metadata":meta,"checkpoint_sha256":sha256(ckpt),
            "validation_errors_sha256":sha256(errors),
            "official_test_tensors_deserialized_from_historical_bundle":True,
            "official_test_used_for_training_or_selection":False})
        if not validate_artifacts(root,arch,seed,condition,plan["bundle_sha256"]):
            raise RuntimeError("post-training verification failed")
        print(f"[DONE] {arch} {seed} {condition}: val_mse={np.mean(per_image):.8f}",flush=True)
    summary={}
    for arch in ARCHS:
        summary[arch]={}
        for seed in SEEDS:
            pair=[load_errors(paths(root,arch,seed,c)[2],(c,"paired",seed),plan["bundle_sha256"]) for c in CONDITIONS]
            summary[arch][str(seed)]=paired_effect(*pair[0],*pair[1],seed=seed)
    summary_path=root/"adaptive_validation_summary.json"
    atomic_json(summary_path,{"schema":"mlpo-adaptive-reconstruction-summary-v1",
        "bundle_sha256":plan["bundle_sha256"],"official_test_used_for_selection":False,
        "historical_bundle_test_tensors_deserialized":True,"results":summary})
    print(json.dumps({"status":"VALIDATION_COMPLETE","summary":str(summary_path),"results":summary},indent=2))
if __name__=="__main__": main()
