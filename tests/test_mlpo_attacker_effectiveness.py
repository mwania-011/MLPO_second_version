import numpy as np
import torch
from scripts.mlpo_attacker_effectiveness import mean_image_errors,describe,inputs_for

def test_mean_image_uses_training_only():
    train=torch.zeros(4,3,32,32)
    val=torch.ones(5000,3,32,32)
    result=mean_image_errors(train,val)
    assert result.shape==(5000,)
    assert describe(result)==1.0

def test_mean_image_not_validation_mean():
    train=torch.ones(2,3,32,32)*.25
    val=torch.ones(5000,3,32,32)*.75
    assert np.allclose(mean_image_errors(train,val),.25)

def test_paths_are_control_specific():
    roots={"film":"f","residual_mlp":"r","conv":"a","observation_unet":"a"}
    assert str(inputs_for("film","v4_public",20261017,"shuffled",roots)).endswith("v4_public_shuffled_20261017_val_errors.json")
    assert str(inputs_for("conv","v5_public",20261019,"paired",roots)).endswith("adaptive_conv_v5_public_paired_20261019_val_errors.json")
