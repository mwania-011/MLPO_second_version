"""No-training selection-freeze checks with synthetic audited evidence."""
import json
import pytest
from security_evaluation.mlpo_final_evidence import (
    BUNDLE_SHA, CHECKPOINT_SHA, SPLIT_SHA, canonical_hash, write_new,
)
from security_evaluation.mlpo_freeze_validation_selection import (
    freeze, verify_selection, verify_gaussian_report,
)

REV = "dfbca28acae4861667b940ee039b4118caa25376"


def fixture_files(tmp_path):
    e = {
        "schema":"mlpo-final-selection-manifest-v1",
        "git_revision":REV,
        "frozen":{"stage_c_checkpoint_sha256":CHECKPOINT_SHA,"bundle_sha256":BUNDLE_SHA,
                  "split_sha256":SPLIT_SHA},
        "independent_gaussian_status":"NOT_VALIDATED",
        "official_test_status":"LOCKED_AWAITING_SEPARATE_AUTHORIZATION",
        "selection_frozen_for_official_test":False,"formal_dp_claim":False,
        "film_verified_fits":[str(i) for i in range(12)],
        "residual_validation":{"fits":[str(i) for i in range(6)],"official_test_accessed":False},
        "receiver_input_gaussian_diagnostic":{"independent_gaussian_comparator":False},
    }
    ep=tmp_path/"evidence.json"
    write_new(ep,{**e,"content_sha256":canonical_hash(e)})
    g={
        "schema":"mlpo-independent-gaussian-validation-v1",
        "status":"UNMATCHED","comparison":"independent_clipped_gaussian_clean_64d_projection",
        "checkpoint_sha256":CHECKPOINT_SHA,"split_sha256":SPLIT_SHA,
        "official_test_used":False,"training_performed":False,"attacker_training_performed":False,
        "formal_mlpo_dp_claim":False,"n_validation":5000,"selected":None,
        "clipping_norm":2.0,"delta":1e-5,"epsilons":[0.1,0.25,0.5,1.0],
        "target_accuracy_percent":86.68,"tolerance_pp":0.5,
        "candidates":[{"epsilon":eps,"correct":500,"validation_accuracy_percent":10.0,
                       "matched":False} for eps in [0.1,0.25,0.5,1.0]],
    }
    gp=tmp_path/"gaussian.json"
    write_new(gp,g)
    return ep,gp


def test_freeze_preserves_unmatched_and_lock(tmp_path):
    ep,gp=fixture_files(tmp_path)
    result=freeze(ep,gp,git_revision=REV)
    assert result["selection_frozen"] is True
    assert result["independent_gaussian"]["selected"] is None
    assert result["official_test_accessed"] is False
    assert result["training_performed"] is False
    dest=tmp_path/"frozen.json"
    write_new(dest,result)
    assert verify_selection(dest)["independent_gaussian"]["status"]=="UNMATCHED"
    with pytest.raises(FileExistsError):
        write_new(dest,result)


def test_mismatched_evidence_revision_rejected(tmp_path):
    ep,gp=fixture_files(tmp_path)
    with pytest.raises(ValueError,match="revision"):
        freeze(ep,gp,git_revision="0"*40)


def test_gaussian_false_match_rejected(tmp_path):
    _,gp=fixture_files(tmp_path)
    g=json.loads(gp.read_text())
    g["candidates"][0]["matched"]=True
    gp.write_text(json.dumps(g))
    with pytest.raises(ValueError,match="candidate"):
        verify_gaussian_report(gp)


def test_tampered_selection_rejected(tmp_path):
    ep,gp=fixture_files(tmp_path)
    result=freeze(ep,gp,git_revision=REV)
    result["official_test_status"]="OPEN"
    dest=tmp_path/"frozen.json"
    write_new(dest,result)
    with pytest.raises(ValueError,match="hash"):
        verify_selection(dest)
