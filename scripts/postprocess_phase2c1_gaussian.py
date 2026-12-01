"""Selection-only migration of immutable Phase 2C validation JSON."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from security_evaluation.phase2c_gaussian import (choose_candidate,SELECTION_POLICY,SEED_DERIVATION)
from security_evaluation.phase2b import atomic_json

def migrate(source:Path,output:Path,*,tolerance_pp:float=0.5)->dict:
    if source.resolve()==output.resolve() or output.exists():
        raise FileExistsError("refusing overwrite or in-place migration")
    original=source.read_bytes()
    data=json.loads(original)
    if data.get("schema")!="mlpo-phase2c-gaussian-receiver-input-v1":
        raise ValueError("unexpected source schema")
    if data.get("zero_noise_gate")!="PASS":
        raise ValueError("zero-noise correctness gate did not pass")
    if data.get("official_test_used") is not False or data.get("training_performed") is not False:
        raise ValueError("expected validation-only inference-free historical report")
    rows=data.get("candidate_rows")
    if not isinstance(rows,list) or not rows:
        raise ValueError("missing candidate rows")
    if "grid" in data and list(map(float,data["grid"]))!=[float(r["noise_std"]) for r in rows]:
        raise ValueError("grid differs from candidate rows")
    target=float(data["zero_noise_validation_accuracy_percent"])
    selection=choose_candidate(rows,target,tolerance_pp)
    result=dict(data)
    result.update({"schema":"mlpo-phase2c1-gaussian-selection-v1",
        "source_schema":data["schema"],
        "original_report_sha256":hashlib.sha256(original).hexdigest(),
        "status":selection["status"],"selection":selection,
        "selection_policy":SELECTION_POLICY,
        "utility_tolerance_pp":tolerance_pp,
        "candidate_seed":data.get("seed"),
        "seed_derivation":SEED_DERIVATION,
        "qualifying_nonzero_candidates":selection["qualifying_nonzero_candidates"],
        "candidate_rows":[{**r,"gap_pp":abs(float(r["validation_accuracy_percent"])-target)} for r in rows],
        "comparison_type":"Gaussian perturbation of authorized MLPO receiver inputs; not standalone Gaussian privacy",
        "formal_dp_claim":False})
    if source.read_bytes()!=original:
        raise RuntimeError("historical source changed during migration")
    atomic_json(output,result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--tolerance-pp",type=float,default=0.5)
    a=p.parse_args()
    report=migrate(a.input,a.output,tolerance_pp=a.tolerance_pp)
    print(json.dumps({"status":report["status"],"selection":report["selection"],
                      "output":str(a.output)},indent=2))
if __name__=="__main__":
    main()
