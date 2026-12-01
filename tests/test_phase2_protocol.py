import copy
import json
from pathlib import Path
import pytest
from security_evaluation.phase2_protocol import validate_plan, select_utility_match, paired_mean_bootstrap, sha256

PLAN=json.loads(Path("configs/phase2_confirmatory.json").read_text(encoding="utf-8"))

def test_budget_and_no_gpu_approval():
    x=validate_plan(PLAN)
    assert x["fits"]==12 and x["max_fit_epochs"]==240

def test_budget_tamper_rejected():
    x=copy.deepcopy(PLAN)
    x["total_fit_epochs_max"]=241
    with pytest.raises(ValueError,match="budget"):
        validate_plan(x)

def test_test_leakage_rejected():
    x=copy.deepcopy(PLAN)
    x["test_policy"]="choose by test accuracy"
    with pytest.raises(ValueError,match="leakage"):
        validate_plan(x)

def test_gaussian_calibration_is_validation_only():
    rows=[{"noise_std":0.1,"validation_accuracy_percent":87.0},
          {"noise_std":0.2,"validation_accuracy_percent":85.9}]
    r=select_utility_match(rows)
    assert r["status"]=="MATCHED_VALIDATION_ONLY"
    assert r["noise_std"]==0.1 and not r["official_test_used"]
    assert select_utility_match([{"noise_std":1,"validation_accuracy_percent":40}])["status"]=="UNMATCHED"

def test_calibration_rejects_duplicates():
    with pytest.raises(ValueError,match="duplicate"):
        select_utility_match([{"noise_std":1,"validation_accuracy_percent":80},
                              {"noise_std":1,"validation_accuracy_percent":81}])

def test_paired_bootstrap():
    x=paired_mean_bootstrap([0.1,0.2,0.3],[0.2,0.3,0.4],replicates=100)
    assert x["mean_difference_v5_minus_v4"]==pytest.approx(0.1)
    assert x["ci95"][0]==pytest.approx(0.1)

def test_sha256_read_only(tmp_path):
    p=tmp_path/"frozen"
    p.write_bytes(b"abc")
    assert sha256(p)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert p.read_bytes()==b"abc"
