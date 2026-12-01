"""Fail-closed, selection-only evidence consolidation for final MLPO evaluation.

No model, dataset, optimizer, CUDA, or official-test access.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

SEEDS=(20261017,20261018,20261019)
CONDITIONS=("v4_public","v5_public")
BUNDLE_SHA="6ea7f6ce19512d96d2b7013f0eb132892f65648d390769373dedae9e737f0a62"
CHECKPOINT_SHA="8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74"
SPLIT_SHA="7becfcbb6ee4bba63b987abdbe11e7edd47e346fae78a34af091083b007a9a58"

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def verify_hash(path, expected):
    actual=digest(path)
    if actual.lower()!=expected.lower():
        raise ValueError(f"SHA256 mismatch: {path}")
    return actual

def read_attacker(root,condition,seed):
    stem=f"residual_mlp_{condition}_paired_{seed}"
    report_path=root/(stem+".json")
    error_path=root/(stem+"_val_errors.json")
    checkpoint_path=root/(stem+".pt")
    report=read_json(report_path)
    errors=read_json(error_path)
    if report.get("schema")!="mlpo-final-residual-mlp-fit-v1" or errors.get("schema")!="mlpo-final-residual-mlp-errors-v1":
        raise ValueError("attacker schema mismatch")
    if report.get("task")!=[condition,"paired",seed] or errors.get("task")!=[condition,"paired",seed]:
        raise ValueError("attacker task mismatch")
    if report.get("bundle_sha256")!=BUNDLE_SHA or errors.get("bundle_sha256")!=BUNDLE_SHA:
        raise ValueError("attacker bundle mismatch")
    if report.get("official_test_accessed") is not False or errors.get("official_test_accessed") is not False:
        raise ValueError("official test leakage flag")
    ck_hash=verify_hash(checkpoint_path,report["checkpoint_sha256"])
    err_hash=verify_hash(error_path,report["validation_errors_sha256"])
    ids=list(map(str,errors["val_ids"]))
    values=list(map(float,errors["per_image_mse"]))
    if len(ids)!=5000 or len(set(ids))!=5000 or len(values)!=5000:
        raise ValueError("validation ID/count mismatch")
    if any(not math.isfinite(x) or x<0 for x in values):
        raise ValueError("invalid validation MSE")
    mean=sum(values)/len(values)
    if abs(mean-float(report["metadata"]["best_validation_mse"]))>1e-5:
        raise ValueError("attacker selected MSE mismatch")
    return {"condition":condition,"seed":seed,"checkpoint_sha256":ck_hash,
            "validation_errors_sha256":err_hash,"validation_mse":mean},ids,values

def audit_residual(root):
    results=[];reference=None;paired={}
    for condition in CONDITIONS:
        for seed in SEEDS:
            result,ids,values=read_attacker(Path(root),condition,seed)
            if reference is None: reference=ids
            if ids!=reference: raise ValueError("cross-attacker validation IDs/order mismatch")
            results.append(result);paired[(condition,seed)]=values
    diffs={str(seed):sum(b-a for a,b in zip(paired["v4_public",seed],paired["v5_public",seed]))/5000 for seed in SEEDS}
    means={c:sum(r["validation_mse"] for r in results if r["condition"]==c)/3 for c in CONDITIONS}
    return {"schema":"mlpo-final-residual-validation-audit-v1","fits":results,
            "mean_mse":means,"paired_seed_differences":diffs,
            "relative_mse_increase_percent":100*(means["v5_public"]-means["v4_public"])/means["v4_public"],
            "official_test_accessed":False,
            "note":"Per-seed differences are not independent image-bootstrap intervals."}

def audit_gaussian(path):
    d=read_json(path)
    if d.get("schema")!="mlpo-phase2c1-gaussian-selection-v1" or d.get("zero_noise_gate")!="PASS":
        raise ValueError("invalid Gaussian diagnostic provenance")
    if d.get("official_test_used") is not False or d.get("training_performed") is not False:
        raise ValueError("Gaussian diagnostic test/training access")
    if d.get("status")!="MATCHED_NONZERO_VALIDATION_ONLY":
        raise ValueError("Gaussian diagnostic not matched")
    if d.get("checkpoint_sha256")!=CHECKPOINT_SHA or d.get("split_sha256")!=SPLIT_SHA:
        raise ValueError("Gaussian diagnostic frozen artifact mismatch")
    return {"diagnostic_sha256":digest(path),"selected_sigma":d["selection"]["noise_std"],
            "validation_accuracy_percent":d["selection"]["validation_accuracy_percent"],
            "independent_gaussian_comparator":False}

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def build_manifest(*,config,film_dir,residual_dir,gaussian_report,checkpoint,bundle,split,git_revision):
    if not git_revision or len(git_revision)!=40 or any(c not in "0123456789abcdef" for c in git_revision.lower()):
        raise ValueError("full git revision required")
    plan=read_json(config)
    if plan.get("schema")!="mlpo-final-evaluation-plan-v1" or plan.get("official_test",{}).get("status")!="LOCKED":
        raise PermissionError("invalid plan or official-test lock")
    frozen={"stage_c_checkpoint_sha256":verify_hash(checkpoint,CHECKPOINT_SHA),
            "bundle_sha256":verify_hash(bundle,BUNDLE_SHA),
            "split_sha256":verify_hash(split,SPLIT_SHA)}
    from security_evaluation.mlpo_final_evaluation import audit_existing
    film=audit_existing(plan,film_dir)
    residual=audit_residual(residual_dir)
    diagnostic=audit_gaussian(gaussian_report)
    core={"schema":"mlpo-final-selection-manifest-v1","git_revision":git_revision,
          "config_sha256":digest(config),"frozen":frozen,
          "film_verified_fits":film,"residual_validation":residual,
          "receiver_input_gaussian_diagnostic":diagnostic,
          "independent_gaussian_status":"NOT_VALIDATED",
          "official_test_status":"LOCKED_AWAITING_SEPARATE_AUTHORIZATION",
          "selection_frozen_for_official_test":False,
          "formal_dp_claim":False}
    return {**core,"content_sha256":canonical_hash(core)}

def write_new(path,payload):
    path=Path(path)
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(payload,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

def verify_manifest(path):
    d=read_json(path)
    content_hash=d.pop("content_sha256",None)
    if content_hash!=canonical_hash(d): raise ValueError("manifest content hash mismatch")
    if d.get("selection_frozen_for_official_test") is not False:
        raise ValueError("unapproved selection freeze")
    return d

def official_test_gate(manifest,authorization):
    """Intentionally deny official test while independent Gaussian remains unvalidated."""
    d=verify_manifest(manifest)
    if d.get("independent_gaussian_status")!="VALIDATED_AND_FROZEN":
        raise PermissionError("independent Gaussian validation incomplete")
    if d.get("selection_frozen_for_official_test") is not True:
        raise PermissionError("selection is not frozen")
    if not authorization:
        raise PermissionError("separate official-test authorization required")
    raise NotImplementedError("official-test evaluator not yet implemented; no test data accessed")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/mlpo_final_evaluation.json"))
    p.add_argument("--film-dir",type=Path,default=Path("results_phase2b_confirmatory_full"))
    p.add_argument("--residual-dir",type=Path,default=Path("results_mlpo_final_evaluation"))
    p.add_argument("--gaussian-report",type=Path,default=Path("results_r4/phase2c1_gaussian_selection_20261027_run1.json"))
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--git-revision",required=True)
    p.add_argument("--output",type=Path,default=Path("results_mlpo_final_evaluation/validation_evidence_manifest.json"))
    a=p.parse_args()
    manifest=build_manifest(config=a.config,film_dir=a.film_dir,residual_dir=a.residual_dir,
        gaussian_report=a.gaussian_report,checkpoint=a.checkpoint,bundle=a.bundle,split=a.split,git_revision=a.git_revision)
    write_new(a.output,manifest)
    print(json.dumps({"status":"VALIDATION_EVIDENCE_AUDITED_NOT_FINAL_SELECTION","output":str(a.output),
                      "content_sha256":manifest["content_sha256"]},indent=2))
if __name__=="__main__":main()
