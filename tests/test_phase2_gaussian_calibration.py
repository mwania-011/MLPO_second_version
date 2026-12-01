import pytest
import torch
from scripts.calibrate_phase2_gaussian import validation_indices,gaussian_logits

def test_split_requires_complete_disjoint_train_partition():
    split={"train_indices":list(range(8)),"val_indices":[8,9]}
    assert validation_indices(split,n=10)==[8,9]
    with pytest.raises(ValueError,match="overlapping"):
        validation_indices({"train_indices":list(range(9)),"val_indices":[8]},n=10)

def test_split_rejects_test_only_or_incomplete():
    with pytest.raises(ValueError,match="persisted"):
        validation_indices({"test_indices":[0,1]},n=10)
    with pytest.raises(ValueError,match="incomplete"):
        validation_indices({"train_indices":[0],"val_indices":[1]},n=10)

def test_seeded_gaussian_logits_repeatable():
    receiver=torch.nn.Linear(64,10)
    features=torch.ones(4,64)
    a=gaussian_logits(features,receiver,[0.0,0.2],11)
    b=gaussian_logits(features,receiver,[0.0,0.2],11)
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    assert not torch.equal(a[0],a[1])

def test_gaussian_rejects_invalid_feature_dimension():
    with pytest.raises(ValueError,match="64-dimensional"):
        gaussian_logits(torch.zeros(2,63),torch.nn.Linear(64,10),[0.1],7)
