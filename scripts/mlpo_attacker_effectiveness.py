"""Validation-only diagnostic: do MLPO decoders exploit their observations?
No decoder training, no official-test metrics, no changes to historical artifacts.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from security_evaluation.mlpo_final_evaluation import sha256
from security_evaluation.phase2b import validate_public_pair, partition, atomic_json
from scripts.mlpo_validation_evidence import load_errors, paired_effect

SEEDS=(20261017,20261018,20261019)
CONDITIONS=("v4_public","v5_public")
ARCHS=("film","residual_mlp","conv","observation_unet")

def mean_image_errors(train_images, val_images):
    mean=train_images.float().mean(dim=0,keepdim=True)
    return (val_images.float()-mean).square().flatten(1).mean(1).numpy().astype(float)

def describe(values):
    v=np.asarray(values,dtype=float)
    if v.shape!=(5000,) or not np.isfinite(v).all():
        raise ValueError("expected 5000 finite per-image errors")
    return float(v.mean())

def inputs_for(arch,condition,seed,control,roots):
    if arch=="film":
        stem=f"{condition}_{control}_{seed}"
    elif arch=="residual_mlp":
        if control!="paired": raise ValueError("no residual shuffled control")
        stem=f"residual_mlp_{condition}_paired_{seed}"
    else:
        if control!="paired": raise ValueError("no adaptive shuffled control")
        stem=f"adaptive_{arch}_{condition}_paired_{seed}"
    return Path(roots[arch])/(stem+"_val_errors.json")

def audit(roots,bundle_path,plan):
    expected_hash=plan["bundle_sha256"]
    if sha256(bundle_path).lower()!=expected_hash.lower():
        raise ValueError("frozen R2 bundle SHA mismatch")
    # Historical R2 artifact includes test tensors; loading it deserializes them.
    # Only train/val keys are indexed below.
    bundle=torch.load(bundle_path,map_location="cpu",weights_only=False)
    validate_public_pair(bundle,plan)
    channels=bundle["channels"]
    tx,ty,vx,vy=partition(channels["v4_public"])
    baseline=mean_image_errors(ty,vy)
    baseline_mse=describe(baseline)
    if baseline_mse<=0: raise ValueError("degenerate mean-image baseline")
    ids=np.asarray(channels["v4_public"]["val_ids"]).astype(str)
    result={"mean_image_baseline_mse":baseline_mse,"architectures":{},
            "limitations":["Historical bundle test tensors deserialized but never indexed",
            "FiLM shuffled control trains with randomly permuted training observations, not a fixed-architecture paired permutation test",
            "This audit measures reconstruction signal, not formal privacy or differential privacy"]}
    for arch in ARCHS:
        rows={}
        for seed in SEEDS:
            rows[str(seed)]={}
            for condition in CONDITIONS:
                pair_ids,errors=load_errors(inputs_for(arch,condition,seed,"paired",roots),
                                            (condition,"paired",seed),expected_hash)
                if not np.array_equal(ids,pair_ids):
                    raise ValueError(f"{arch}/{seed}/{condition}: baseline ID mismatch")
                mse=describe(errors)
                row={"paired_mse":mse,"mean_image_mse":baseline_mse,
                     "gain_over_mean_image_mse":baseline_mse-mse,
                     "gain_over_mean_image_percent":100*(baseline_mse-mse)/baseline_mse,
                     "beats_mean_image":bool(mse<baseline_mse)}
                if arch=="film":
                    sh_ids,sh=load_errors(inputs_for(arch,condition,seed,"shuffled",roots),
                                          (condition,"shuffled",seed),expected_hash)
                    if not np.array_equal(ids,sh_ids):
                        raise ValueError("FiLM shuffled IDs do not align")
                    sh_mse=describe(sh)
                    row.update({"shuffled_training_mse":sh_mse,
                       "paired_advantage_over_shuffled_mse":sh_mse-mse,
                       "paired_advantage_over_shuffled_percent":100*(sh_mse-mse)/sh_mse if sh_mse>0 else None,
                       "beats_shuffled":bool(mse<sh_mse)})
                rows[str(seed)][condition]=row
            a=load_errors(inputs_for(arch,"v4_public",seed,"paired",roots),
                          ("v4_public","paired",seed),expected_hash)
            b=load_errors(inputs_for(arch,"v5_public",seed,"paired",roots),
                          ("v5_public","paired",seed),expected_hash)
            rows[str(seed)]["v5_vs_v4"]=paired_effect(*a,*b,seed=seed)
        result["architectures"][arch]=rows
    for arch,rows in result["architectures"].items():
        result["architectures"][arch]["summary"]={}
        for condition in CONDITIONS:
            gain=[rows[str(seed)][condition]["gain_over_mean_image_mse"] for seed in SEEDS]
            result["architectures"][arch]["summary"][condition]={
                "mean_gain_over_mean_image_mse":float(np.mean(gain)),
                "all_seeds_beat_mean_image":all(rows[str(seed)][condition]["beats_mean_image"] for seed in SEEDS)}
            if arch=="film":
                shuffled=[rows[str(seed)][condition]["paired_advantage_over_shuffled_mse"] for seed in SEEDS]
                result["architectures"][arch]["summary"][condition].update({
                    "mean_paired_advantage_over_shuffled_mse":float(np.mean(shuffled)),
                    "all_seeds_beat_shuffled":all(rows[str(seed)][condition]["beats_shuffled"] for seed in SEEDS)})
    result["interpretation"]={
        "mean_image":"Positive gain indicates learned reconstruction improves on a target-independent image prior.",
        "shuffled_film":"Positive paired advantage indicates FiLM uses training observation-image correspondence.",
        "decision":"If paired FiLM does not beat shuffled or mean-image, the reconstruction advantage is not yet substantiated; investigate bottleneck before Gaussian comparison.",
        "caveat":"Passing FiLM controls does not prove conv/U-Net observation dependence; those require architecture-matched controls."
    }
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/mlpo_final_evaluation.json")
    p.add_argument("--bundle")
    p.add_argument("--film-dir",default="results_phase2b_confirmatory_full")
    p.add_argument("--residual-dir",default="outputs/mlpo_final")
    p.add_argument("--adaptive-dir",default="outputs/mlpo_adaptive_20261028")
    p.add_argument("--output-dir",required=True)
    args=p.parse_args()
    plan=json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if plan["official_test"]["status"]!="LOCKED" or plan["conditions"]!=list(CONDITIONS) or plan["seeds"]!=list(SEEDS):
        raise RuntimeError("locked validation protocol mismatch")
    out=Path(args.output_dir)
    if out.exists(): raise FileExistsError("choose a fresh output directory")
    roots={"film":args.film_dir,"residual_mlp":args.residual_dir,
           "conv":args.adaptive_dir,"observation_unet":args.adaptive_dir}
    results=audit(roots,Path(args.bundle or plan["frozen_bundle"]),plan)
    out.mkdir(parents=True,exist_ok=False)
    target=out/"attacker_effectiveness.json"
    atomic_json(target,{"schema":"mlpo-attacker-effectiveness-v1","bundle_sha256":plan["bundle_sha256"],
                        "official_test_used_for_analysis":False,
                        "historical_test_tensors_deserialized":True,"results":results})
    print(json.dumps({"status":"VALIDATION_DIAGNOSTIC_COMPLETE","output":str(target),
                      "mean_image_baseline_mse":results["mean_image_baseline_mse"],
                      "summary":{a:r["summary"] for a,r in results["architectures"].items()}},indent=2))
if __name__=="__main__":main()
