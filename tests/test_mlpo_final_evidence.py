import json
import pytest
from security_evaluation.mlpo_final_evidence import (canonical_hash,write_new,verify_manifest,
    official_test_gate,audit_residual,read_attacker)

def test_hash_deterministic():
    assert canonical_hash({"b":2,"a":1})==canonical_hash({"a":1,"b":2})

def test_output_immutable(tmp_path):
    p=tmp_path/"a.json";write_new(p,{"a":1})
    with pytest.raises(FileExistsError):write_new(p,{"a":2})
    assert json.loads(p.read_text())=={"a":1}

def test_manifest_tampering_rejected(tmp_path):
    p=tmp_path/"manifest.json";d={"selection_frozen_for_official_test":False,
        "independent_gaussian_status":"NOT_VALIDATED"}
    write_new(p,{**d,"content_sha256":canonical_hash(d)})
    assert verify_manifest(p)==d
    with pytest.raises(PermissionError,match="Gaussian"):
        official_test_gate(p,True)
    d["selection_frozen_for_official_test"]=True
    p.write_text(json.dumps({**d,"content_sha256":canonical_hash(d)}))
    with pytest.raises(ValueError,match="unapproved"):
        verify_manifest(p)

def test_manifest_hash_mismatch(tmp_path):
    p=tmp_path/"m.json";write_new(p,{"content_sha256":"bad"})
    with pytest.raises(ValueError,match="hash"):
        verify_manifest(p)

def test_attacker_missing_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit_residual(tmp_path)
