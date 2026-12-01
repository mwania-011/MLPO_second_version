"""Evidence-only residual fit inventory and immutable per-invocation manifests.

No torch import, checkpoint loading, training, or official-test access.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid

CONDITIONS=("v4_public","v5_public")
SEEDS=(20261017,20261018,20261019)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def inspect_task(root,condition,seed,plan):
    if condition not in CONDITIONS or seed not in SEEDS:
        raise ValueError("unapproved residual task")
    stem=f"residual_mlp_{condition}_paired_{seed}"
    root=Path(root)
    paths={k:root/(stem+suffix) for k,suffix in
           (("report",".json"),("errors","_val_errors.json"),("checkpoint",".pt"))}
    record={"task":[condition,"paired",seed],"stem":stem}
    present={k:p.is_file() for k,p in paths.items()}
    if not any(present.values()):
        return {**record,"status":"MISSING"}
    if not all(present.values()):
        return {**record,"status":"PARTIAL","reason":"checkpoint/report/errors not all present"}
    try:
        report=json.loads(paths["report"].read_text(encoding="utf-8"))
        errors=json.loads(paths["errors"].read_text(encoding="utf-8"))
        if report.get("schema")!="mlpo-final-residual-mlp-fit-v1":
            raise ValueError("report schema mismatch")
        if errors.get("schema")!="mlpo-final-residual-mlp-errors-v1":
            raise ValueError("error schema mismatch")
        for d in (report,errors):
            if d.get("task")!=record["task"] or d.get("bundle_sha256")!=plan["bundle_sha256"]:
                raise ValueError("task/bundle mismatch")
            if d.get("official_test_accessed") is not False:
                raise ValueError("official-test provenance missing or true")
        if digest(paths["checkpoint"])!=report.get("checkpoint_sha256"):
            raise ValueError("checkpoint hash mismatch")
        if digest(paths["errors"])!=report.get("validation_errors_sha256"):
            raise ValueError("validation error hash mismatch")
        ids=list(map(str,errors["val_ids"]))
        values=list(map(float,errors["per_image_mse"]))
        if len(ids)!=5000 or len(set(ids))!=5000 or len(values)!=5000:
            raise ValueError("validation ID or error count mismatch")
        if any(not math.isfinite(x) or x<0 for x in values):
            raise ValueError("invalid validation error")
        metadata=report["metadata"]
        a=plan["complementary_attacker"]
        if (metadata.get("architecture")!="residual_mlp" or metadata.get("seed")!=seed or
            metadata.get("epochs_requested")!=a["epochs"] or
            metadata.get("batch_size")!=a["batch_size"] or
            abs(float(metadata.get("learning_rate",0))-float(a["learning_rate"]))>1e-12):
            raise ValueError("attacker configuration mismatch")
        mse=sum(values)/len(values)
        if abs(mse-float(metadata["best_validation_mse"]))>1e-5:
            raise ValueError("validation MSE mismatch")
        return {**record,"status":"VERIFIED_EXISTING","checkpoint_sha256":report["checkpoint_sha256"],
                "validation_errors_sha256":report["validation_errors_sha256"],
                "validation_mse":mse}
    except (OSError,ValueError,KeyError,TypeError,OverflowError) as exc:
        return {**record,"status":"INVALID","reason":str(exc)}

def status_summary(records,expected_count=6):
    if len(records)!=expected_count or len({tuple(r["task"]) for r in records})!=expected_count:
        raise ValueError("incomplete/duplicate residual task inventory")
    trained=sum(r["status"]=="TRAINED_AND_VERIFIED_THIS_RUN" for r in records)
    reused=sum(r["status"]=="VERIFIED_EXISTING" for r in records)
    missing=sum(r["status"]=="MISSING" for r in records)
    invalid=len(records)-trained-reused-missing
    return {"complementary_fits_planned":expected_count,
            "complementary_fits_trained_this_run":trained,
            "complementary_fits_reused_verified":reused,
            "complementary_fits_verified_total":trained+reused,
            "complementary_fits_missing":missing,
            "complementary_fits_invalid_or_partial":invalid,
            "all_six_verified":trained+reused==expected_count and invalid==0}

def write_run_manifest(root,plan,bundle_path,records,summary):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    try:
        revision=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True,
                                timeout=10,check=True).stdout.strip()
    except (OSError,subprocess.SubprocessError):
        revision="UNAVAILABLE"
    now=datetime.now(timezone.utc)
    manifest={"schema":"mlpo-residual-validation-run-v1",
              "timestamp_utc":now.isoformat(),"git_revision":revision,
              "python":sys.version.split()[0],"bundle_sha256":digest(bundle_path),
              "plan_sha256":hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest(),
              "official_test_accessed":False,"official_test_status":"LOCKED",
              "tasks":records,"summary":summary}
    path=root/("residual_run_"+now.strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8]+".json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(manifest,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    return path
