import pytest
import torch
from models.mlpo_operator import MLPOOperator
from security_evaluation.phase2c_gaussian import (authorized_pair,perturb,validate_grid,
    choose_candidate,verify_inputs,CHECKPOINT_SHA,SPLIT_SHA)
from mlpo_v5.keyed_release import sample_v4_noise

def test_authorized_t2_synthetic_exact():
    op=MLPOOperator(matrix_seed=71017)
    h=torch.tanh(torch.linspace(-2,2,64)/2)
    n=sample_v4_noise(op,torch.Generator().manual_seed(11))
    z=authorized_pair(h,op,n)
    assert z.shape==(64,) and z.dtype==torch.float32

def test_zero_gaussian_identity():
    x=torch.rand(3,64)
    assert torch.equal(x,perturb(x,0,99))

def test_gaussian_seed_repeatable():
    x=torch.rand(3,64)
    assert torch.equal(perturb(x,0.2,99),perturb(x,0.2,99))
    assert not torch.equal(perturb(x,0.2,99),perturb(x,0.2,100))

def test_noise_grid_rejects_invalid():
    for grid in [[],[0.1],[0,0],[0,float("nan")],[0,-1]]:
        with pytest.raises(ValueError):
            validate_grid(grid)

def test_match_failure_closed():
    with pytest.raises(ValueError, match="missing zero-noise reference"):
        choose_candidate([{"noise_std":0.2,"validation_accuracy_percent":10}],80,0.5)

def test_match_uses_validation_target():
    x=choose_candidate([{"noise_std":0,"validation_accuracy_percent":80}],80,0.5)
    assert x["status"]=="UNMATCHED_NONZERO"
    assert x["noise_std"] is None
    assert x["zero_noise_reference_accuracy_percent"]==80

def test_integrity_rejects_bad_checkpoint(tmp_path):
    ck=tmp_path/"ck.pt";sp=tmp_path/"split.json"
    ck.write_bytes(b"bad");sp.write_text("{}")
    with pytest.raises(ValueError,match="checkpoint"):
        verify_inputs(ck,sp)

def test_integrity_rejects_bad_split(tmp_path,monkeypatch):
    from security_evaluation import phase2c_gaussian as p
    ck=tmp_path/"ck.pt";sp=tmp_path/"split.json"
    ck.write_bytes(b"abc");sp.write_text("{}")
    monkeypatch.setattr(p,"CHECKPOINT_SHA",p.sha256(ck))
    with pytest.raises(ValueError,match="split"):
        verify_inputs(ck,sp)

def test_receiver_dimension_rejected():
    with pytest.raises(ValueError,match="64-dimensional"):
        perturb(torch.zeros(2,63),0.1,9)
