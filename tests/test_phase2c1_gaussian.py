"""Selection-only Phase 2C.1 tests: no model or dataset inference."""
import hashlib
import json
import pytest
from security_evaluation.phase2c_gaussian import choose_candidate
from scripts.postprocess_phase2c1_gaussian import migrate

ROWS=[{"noise_std":s,"validation_accuracy_percent":a} for s,a in
      [(0,88.26),(.01,88.20),(.025,88.18),(.05,88.16),(.1,87.78),(.2,86.50)]]

def test_exact_six_candidate_selection():
    result=choose_candidate(ROWS,88.26,.5)
    assert result["noise_std"]==.1
    assert result["validation_accuracy_percent"]==87.78
    assert result["gap_pp"]==pytest.approx(.48)
    assert result["status"]=="MATCHED_NONZERO_VALIDATION_ONLY"
    assert [r["noise_std"] for r in result["qualifying_nonzero_candidates"]]==[.01,.025,.05,.1]

def test_excludes_zero():
    result=choose_candidate([ROWS[0]],88.26,.5)
    assert result["status"]=="UNMATCHED_NONZERO" and result["noise_std"] is None

def test_largest_not_closest():
    result=choose_candidate([ROWS[0],ROWS[1],ROWS[4]],88.26,.5)
    assert result["noise_std"]==.1

def test_unmatched_nonzero():
    result=choose_candidate([ROWS[0],ROWS[-1]],88.26,.5)
    assert result["status"]=="UNMATCHED_NONZERO"

@pytest.mark.parametrize("tolerance",[0,-.1,float("nan"),float("inf")])
def test_bad_tolerance(tolerance):
    with pytest.raises(ValueError):
        choose_candidate(ROWS,88.26,tolerance)

def test_duplicate_sigma():
    with pytest.raises(ValueError,match="duplicate"):
        choose_candidate(ROWS+[ROWS[1]],88.26,.5)

def test_missing_zero():
    with pytest.raises(ValueError,match="zero"):
        choose_candidate(ROWS[1:],88.26,.5)

def test_inconsistent_reference():
    with pytest.raises(ValueError,match="disagrees"):
        choose_candidate(ROWS,88.25,.5)

def test_deterministic():
    assert choose_candidate(ROWS,88.26,.5)==choose_candidate(ROWS,88.26,.5)

def source():
    return {"schema":"mlpo-phase2c-gaussian-receiver-input-v1",
            "zero_noise_gate":"PASS","zero_noise_validation_accuracy_percent":88.26,
            "candidate_rows":ROWS,"grid":[r["noise_std"] for r in ROWS],
            "seed":20261027,"checkpoint_sha256":"abc","split_sha256":"def",
            "official_test_used":False,"training_performed":False,
            "comparison_type":"perturbed MLPO authorized receiver inputs; NOT standalone Gaussian"}

def test_migration_preserves_source_and_provenance(tmp_path):
    inp=tmp_path/"old.json";out=tmp_path/"new.json"
    inp.write_text(json.dumps(source()))
    before=hashlib.sha256(inp.read_bytes()).hexdigest()
    result=migrate(inp,out)
    assert result["selection"]["noise_std"]==.1
    assert result["checkpoint_sha256"]=="abc"
    assert result["original_report_sha256"]==before
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==before
    with pytest.raises(FileExistsError):
        migrate(inp,out)

def test_migration_invalid_schema(tmp_path):
    inp=tmp_path/"old.json";out=tmp_path/"new.json"
    obj=source();obj["schema"]="bad";inp.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="schema"):
        migrate(inp,out)

def test_migration_gate_failure(tmp_path):
    inp=tmp_path/"old.json";out=tmp_path/"new.json"
    obj=source();obj["zero_noise_gate"]="FAIL";inp.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="gate"):
        migrate(inp,out)

def test_migration_inconsistent_baseline(tmp_path):
    inp=tmp_path/"old.json";out=tmp_path/"new.json"
    obj=source();obj["zero_noise_validation_accuracy_percent"]=88.20;inp.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="disagrees"):
        migrate(inp,out)
