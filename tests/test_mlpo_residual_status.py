import hashlib
import json
import pytest
from security_evaluation.mlpo_residual_status import inspect_task,status_summary

PLAN={"bundle_sha256":"abc","complementary_attacker":{
    "architecture":"residual_mlp","epochs":20,"batch_size":128,"learning_rate":0.001}}

def test_missing_is_not_completed(tmp_path):
    row=inspect_task(tmp_path,"v4_public",20261017,PLAN)
    assert row["status"]=="MISSING"
    summary=status_summary([{"task":[c,"paired",s],"status":"MISSING"}
        for c in ("v4_public","v5_public") for s in (20261017,20261018,20261019)])
    assert summary["complementary_fits_verified_total"]==0
    assert summary["complementary_fits_planned"]==6

def test_partial_fails_closed(tmp_path):
    (tmp_path/"residual_mlp_v4_public_paired_20261017.json").write_text("{}")
    assert inspect_task(tmp_path,"v4_public",20261017,PLAN)["status"]=="PARTIAL"

def test_verified_existing_not_new_training(tmp_path):
    stem="residual_mlp_v4_public_paired_20261017"
    ck=tmp_path/(stem+".pt");ck.write_bytes(b"checkpoint fixture")
    errors={"schema":"mlpo-final-residual-mlp-errors-v1",
            "task":["v4_public","paired",20261017],"bundle_sha256":"abc",
            "official_test_accessed":False,"val_ids":list(range(5000)),
            "per_image_mse":[0.1]*5000}
    ep=tmp_path/(stem+"_val_errors.json");ep.write_text(json.dumps(errors))
    report={"schema":"mlpo-final-residual-mlp-fit-v1",
            "task":["v4_public","paired",20261017],"bundle_sha256":"abc",
            "official_test_accessed":False,
            "checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),
            "validation_errors_sha256":hashlib.sha256(ep.read_bytes()).hexdigest(),
            "metadata":{"architecture":"residual_mlp","seed":20261017,
                "epochs_requested":20,"batch_size":128,"learning_rate":0.001,
                "best_validation_mse":0.1}}
    (tmp_path/(stem+".json")).write_text(json.dumps(report))
    assert inspect_task(tmp_path,"v4_public",20261017,PLAN)["status"]=="VERIFIED_EXISTING"
    report["official_test_accessed"]=True
    (tmp_path/(stem+".json")).write_text(json.dumps(report))
    assert inspect_task(tmp_path,"v4_public",20261017,PLAN)["status"]=="INVALID"

def test_status_counts_are_disjoint():
    records=[{"task":["v4_public","paired",20261017+i],
              "status":("TRAINED_AND_VERIFIED_THIS_RUN" if i==0 else "VERIFIED_EXISTING")}
             for i in range(3)]
    records += [{"task":["v5_public","paired",20261017+i],"status":"MISSING"} for i in range(3)]
    s=status_summary(records)
    assert (s["complementary_fits_trained_this_run"],
            s["complementary_fits_reused_verified"],s["complementary_fits_missing"])==(1,2,3)
    assert s["all_six_verified"] is False

def test_duplicate_inventory_rejected():
    with pytest.raises(ValueError):
        status_summary([{"task":["v4_public","paired",20261017],"status":"MISSING"}]*6)
