"""CPU-focused tests for the MLPO security evaluation package."""
import json
import pytest
import torch
from models.mlpo_operator import MLPOOperator
from security_evaluation.attacks import modular_rank_and_inverse, attribute_inference_status
from security_evaluation.config import config_hash, write_json_new
from security_evaluation.correctness import run_correctness_tests, evaluate_bounded_error_sufficient_condition
from security_evaluation.metrics import bootstrap_mean_ci, image_metrics

def test_operator_protocol_constants_and_exact_forward_range():
    op=MLPOOperator(matrix_seed=71017)
    assert (op.q,op.gamma,op.sigma,op.bound,op.beta)==(17,4,1.0,2,1.0)
    h=torch.tensor([[-.625,-.375,.125,.375]+[0.0]*60])
    rounded=torch.floor(op.gamma*h+.5).long()
    assert rounded[0,:4].tolist()==[-2,-1,1,2]
    z=op.exact_forward(torch.zeros(2,64),generator=torch.Generator(device="cpu").manual_seed(7))
    assert z.shape==(2,64)
    assert torch.all(z>=-8/17) and torch.all(z<=8/17)

def test_matrix_generation_is_deterministic_and_modular_inverse_is_valid():
    a=MLPOOperator(matrix_seed=71017); b=MLPOOperator(matrix_seed=71017)
    assert torch.equal(a.A,b.A)
    inv=modular_rank_and_inverse(a.A.T,17)
    if inv["inverse"] is not None:
        assert torch.equal(torch.remainder(a.A.T @ inv["inverse"],17),torch.eye(64,dtype=torch.int64))

def test_correctness_harness_cpu():
    result=run_correctness_tests(seed=20261017,noise_draws=5000)
    failed=[row for row in result["tests"] if row["status"]=="FAIL"]
    assert result["n_fail"]==0, failed

def test_bootstrap_ci_reports_independent_sample_count():
    r=bootstrap_mean_ci([0,1,1,1],seed=1,replicates=100)
    assert r["n"]==4 and 0<=r["ci_low"]<=r["estimate"]<=r["ci_high"]<=1

def test_image_metrics_are_finite_for_identical_images():
    x=torch.zeros(2,3,32,32)
    m=image_metrics(x,x)
    assert float(m["mse"].max())==0
    assert torch.isfinite(torch.tensor(m["ssim"])).all()
    assert torch.allclose(torch.tensor(m["ssim"]),torch.ones(2),atol=1e-5)
    assert torch.isfinite(torch.tensor(m["ssim_global_approx"])).all()

def test_write_json_never_overwrites(tmp_path):
    p=tmp_path/"artifact.json"
    write_json_new(p,{"status":"PASS","configuration_sha256":config_hash({"x":1})})
    first=p.read_bytes()
    with pytest.raises(FileExistsError):
        write_json_new(p,{"status":"FAIL"})
    assert p.read_bytes()==first

def test_attribute_inference_is_blocked_without_real_attribute_data():
    r=attribute_inference_status({"attribute_dataset":None})
    assert r["status"]=="BLOCKED"
    assert "CIFAR-10 class labels" in r["reason"]


def test_resume_skips_only_hash_verified_result_artifacts(tmp_path):
    from security_evaluation.runner import _write_result, _read_completed
    out=tmp_path
    chash=config_hash({"study":"unit-test"})
    _write_result(out,"candidate_recovery.json",{"status":"PASS","metric":0.5},chash)
    verified=_read_completed(out,"candidate_recovery.json",chash,True)
    assert verified["metric"]==0.5
    sidecar=tmp_path/"candidate_recovery.json.sha256.json"
    sidecar.write_text(json.dumps({"configuration_sha256":chash,"artifact_sha256":"wrong","status":"PASS"}),encoding="utf-8")
    with pytest.raises(RuntimeError,match="hash-sidecar verification"):
        _read_completed(out,"candidate_recovery.json",chash,True)


def test_bounded_error_sufficient_condition_is_not_misread_as_impossibility():
    result=evaluate_bounded_error_sufficient_condition(q=17,B=2,m=64,k=64,eta=0)
    assert result["status"]=="NOT_SATISFIED"
    assert result["lhs"] < result["rhs"]
    assert result["derivation_status"]=="NOT_INDEPENDENTLY_VERIFIED"
    assert "does not establish" in result["interpretation"]
