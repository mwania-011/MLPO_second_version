"""MLPO final evaluation: source-level preflight and audited complementary attacker.

No official-test read path is provided here. Gaussian mechanism integration remains
blocked until its receiver/public-boundary protocol is verified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import torch
from security_evaluation.phase2b import (
    validate_public_pair, partition, validation_per_image_mse,
    atomic_json, atomic_checkpoint,
)
from security_evaluation.reconstruction_r4_diagnostics import fit_validation_attacker
from security_evaluation.mlpo_residual_status import inspect_task, status_summary, write_run_manifest

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def load_config(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if plan.get("schema") != "mlpo-final-evaluation-plan-v1":
        raise ValueError("unexpected plan schema")
    if plan.get("official_test",{}).get("status") != "LOCKED":
        raise PermissionError("official test must remain locked")
    if plan.get("formal_dp_claim") is not False:
        raise ValueError("formal DP claim forbidden")
    if plan.get("conditions") != ["v4_public","v5_public"] or plan.get("seeds") != [20261017,20261018,20261019]:
        raise ValueError("condition/seed drift")
    if plan.get("complementary_attacker",{}).get("architecture") != "residual_mlp":
        raise ValueError("expected audited residual MLP")
    return plan

def expected_tasks(plan):
    return [(c,int(seed)) for c in plan["conditions"] for seed in plan["seeds"]]

def audit_existing(plan, root):
    root = Path(root)
    reports=[]
    for condition in plan["conditions"]:
        for control in ("paired","shuffled"):
            for seed in plan["seeds"]:
                stem=f"{condition}_{control}_{seed}"
                report_path=root/(stem+".json")
                errors_path=root/(stem+"_val_errors.json")
                checkpoint_path=root/(stem+".pt")
                report=json.loads(report_path.read_text(encoding="utf-8"))
                if report.get("task") != [condition,control,seed]:
                    raise ValueError("FiLM report task mismatch "+stem)
                if report.get("bundle_sha256") != plan["bundle_sha256"]:
                    raise ValueError("FiLM report bundle mismatch "+stem)
                if sha256(checkpoint_path) != report.get("checkpoint_sha256") or sha256(errors_path) != report.get("validation_errors_sha256"):
                    raise ValueError("FiLM artifact hash mismatch "+stem)
                reports.append(stem)
    if len(reports)!=12: raise ValueError("missing FiLM reports")
    return reports

def preflight(plan, bundle_path, existing_film_dir):
    if sha256(bundle_path) != plan["bundle_sha256"]:
        raise ValueError("frozen observation bundle changed")
    film=audit_existing(plan,existing_film_dir)
    return {"status":"PASS","frozen_bundle_sha256":plan["bundle_sha256"],
            "verified_film_fits":len(film),"complementary_fits_planned":len(expected_tasks(plan)),
            "official_test_accessed":False,"official_test_status":"LOCKED",
            "gaussian_status":plan["gaussian"]["status"]}

def run_validation(plan,bundle_path,out,device):
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("validation training requires CUDA; no CPU fallback")
    if sha256(bundle_path)!=plan["bundle_sha256"]:
        raise ValueError("frozen bundle hash mismatch")
    # Frozen local bundle is explicitly trusted. Test partition is never accessed.
    bundle=torch.load(bundle_path,map_location="cpu",weights_only=False)
    validate_public_pair(bundle,plan)
    out=Path(out)
    a=plan["complementary_attacker"]
    task_records=[]
    for condition,seed in expected_tasks(plan):
        stem=f"residual_mlp_{condition}_paired_{seed}"
        report_path=out/(stem+".json")
        checkpoint_path=out/(stem+".pt")
        errors_path=out/(stem+"_val_errors.json")
        existing=inspect_task(out,condition,seed,plan)
        if existing["status"]=="VERIFIED_EXISTING":
            print(f"[RESUME] {stem}: verified existing checkpoint and validation errors",flush=True)
            task_records.append(existing)
            continue
        if existing["status"]!="MISSING":
            raise ValueError(f"{stem}: {existing['status']} - {existing.get('reason','invalid artifact')}")
        print(f"[TRAIN] {stem}: starting residual MLP seed={seed} epochs={a['epochs']} batch={a['batch_size']}",flush=True)
        channel=bundle["channels"][condition]
        tx,ty,vx,vy=partition(channel)
        metadata,model=fit_validation_attacker(tx,ty,vx,vy,architecture="residual_mlp",
            seed=seed,epochs=a["epochs"],batch_size=a["batch_size"],
            learning_rate=a["learning_rate"],device=device,return_model=True)
        errors=validation_per_image_mse(model,vx,vy,device=device,batch_size=a["batch_size"])
        if abs(sum(errors)/len(errors)-metadata["best_validation_mse"])>1e-5:
            raise ValueError("selected decoder validation MSE mismatch")
        atomic_checkpoint(checkpoint_path,{"schema":"mlpo-final-residual-mlp-checkpoint-v1",
            "task":[condition,"paired",seed],"bundle_sha256":plan["bundle_sha256"],
            "architecture":"residual_mlp","model_state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}})
        atomic_json(errors_path,{"schema":"mlpo-final-residual-mlp-errors-v1",
            "task":[condition,"paired",seed],"bundle_sha256":plan["bundle_sha256"],
            "val_ids":list(map(str,channel["val_ids"])),"per_image_mse":errors,
            "official_test_accessed":False})
        atomic_json(report_path,{"schema":"mlpo-final-residual-mlp-fit-v1",
            "task":[condition,"paired",seed],"bundle_sha256":plan["bundle_sha256"],
            "metadata":metadata,"checkpoint_sha256":sha256(checkpoint_path),
            "validation_errors_sha256":sha256(errors_path),"official_test_accessed":False})
        verified=inspect_task(out,condition,seed,plan)
        if verified["status"]!="VERIFIED_EXISTING":
            raise RuntimeError(f"post-training verification failed: {stem}: {verified}")
        verified["status"]="TRAINED_AND_VERIFIED_THIS_RUN"
        task_records.append(verified)
        print(f"[DONE] {stem}: checkpoint and validation errors verified",flush=True)
    summary=status_summary(task_records,expected_count=len(expected_tasks(plan)))
    summary.update({"status":"PASS","official_test_accessed":False})
    manifest=write_run_manifest(out,plan,bundle_path,task_records,summary)
    summary["run_manifest"]=str(manifest)
    print("[SUMMARY] "+json.dumps(summary,sort_keys=True),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/mlpo_final_evaluation.json"))
    p.add_argument("--bundle",type=Path)
    p.add_argument("--existing-film-dir",type=Path,default=Path("results_phase2b_confirmatory_full"))
    p.add_argument("--output-dir",type=Path,default=Path("results_mlpo_final_evaluation"))
    p.add_argument("--device",default="cuda")
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight",action="store_true")
    modes.add_argument("--run-validation",action="store_true")
    modes.add_argument("--status-only",action="store_true")
    modes.add_argument("--run-official-test",action="store_true")
    modes.add_argument("--run-all",action="store_true")
    args=p.parse_args()
    plan=load_config(args.config)
    if args.run_official_test:
        raise PermissionError("official-test runner not implemented; explicit selection freeze and authorization required")
    if args.run_all:
        raise PermissionError("run-all disabled until Gaussian, utility and official-test gates are implemented")
    bundle=args.bundle or Path(plan["frozen_bundle"])
    status=preflight(plan,bundle,args.existing_film_dir)
    if args.status_only:
        records=[inspect_task(args.output_dir,c,seed,plan) for c,seed in expected_tasks(plan)]
        status["residual_status"]=status_summary(records,expected_count=len(expected_tasks(plan)))
        status["residual_tasks"]=records
    if args.run_validation:
        status["validation"]=run_validation(plan,bundle,args.output_dir,args.device)
    print(json.dumps(status,indent=2))

if __name__=="__main__":
    main()
