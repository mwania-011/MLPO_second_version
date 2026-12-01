"""Candidate-identification leakage and tie-handling regression tests."""
from types import SimpleNamespace

import torch

from models.mlpo_operator import MLPOOperator
from security_evaluation.attacks import candidate_testing


def test_closed_world_gallery_uses_public_candidate_arrays_not_observed_truth():
    operator=MLPOOperator(matrix_seed=71017)
    model=SimpleNamespace(operator=operator)
    observed={
        "z":torch.zeros((1,64),dtype=torch.float32),
        # Poisoned truth fields: an attacker must not use these to construct the target candidate.
        "noiseless_projection":torch.full((1,64),4,dtype=torch.int64),
        "quantized_state":torch.full((1,64),4,dtype=torch.int64),
        "labels":torch.tensor([9]),
        "logits":torch.tensor([[10.0]+[0.0]*9]),
    }
    decoy_u=torch.full((1,64),4,dtype=torch.int64)
    decoy_states=torch.ones((1,64),dtype=torch.int64)
    target_u=torch.zeros((1,64),dtype=torch.int64)
    target_states=torch.zeros((1,64),dtype=torch.int64)
    result=candidate_testing(model,observed,decoy_states,decoy_u,torch.tensor([3]),
        sizes=(2,),top_k=(1,),seed=44,max_targets=1,
        target_candidate_states=target_states,target_candidate_u=target_u,
        target_public_classes=torch.tensor([0]),candidate_public_classes=torch.tensor([1]))
    assert result["status"]=="PASS",result
    assert result["observed_ground_truth_used_for_gallery"] is False
    assert result["candidate_results"][0]["top1_identification"]==1.0
    assert result["candidate_results"][0]["class_baseline_status"]=="PASS"
    assert result["candidate_results"][0]["class_baseline_top1"]==1.0


def test_candidate_attack_blocks_when_public_target_gallery_is_not_supplied():
    model=SimpleNamespace(operator=MLPOOperator(matrix_seed=71017))
    observed={"z":torch.zeros((1,64)),"noiseless_projection":torch.zeros((1,64),dtype=torch.long),
              "quantized_state":torch.zeros((1,64),dtype=torch.long),"labels":torch.zeros(1,dtype=torch.long)}
    result=candidate_testing(model,observed,torch.zeros((1,64),dtype=torch.long),
        torch.zeros((1,64),dtype=torch.long),torch.zeros(1,dtype=torch.long),
        sizes=(2,),max_targets=1)
    assert result["status"]=="BLOCKED"
    assert "ground-truth" in result["reason"]
