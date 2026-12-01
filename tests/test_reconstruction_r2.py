import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
from security_evaluation.reconstruction_r2 import (
    MLPDecoder, ConvDecoder, image_metrics, validate_bundle, bootstrap_ci, prior_baselines, run_r2
)

def test_decoders_output_rgb32():
    assert MLPDecoder(64)(torch.randn(2,64)).shape == (2,3,32,32)
    assert ConvDecoder(64)(torch.randn(2,64)).shape == (2,3,32,32)

def test_metrics_identical_and_per_image():
    x=torch.rand(3,3,32,32); m=image_metrics(x,x)
    assert np.allclose(m["mse"],0)
    assert np.allclose(m["psnr_db"],120,atol=1e-4)
    assert np.allclose(m["ssim"],1,atol=1e-5)
    assert len(m["mse"])==3

def test_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError):
        image_metrics(torch.rand(2,3,32,32),torch.rand(3,3,32,32))

def test_bundle_rejects_split_overlap():
    x=torch.rand(2,3,32,32)
    b={"train_obs":torch.rand(2,4),"val_obs":torch.rand(1,4),"test_obs":torch.rand(1,4),
       "train_images":x,"val_images":x[:1],"test_images":x[:1],
       "train_ids":[1,2],"val_ids":[3],"test_ids":[3]}
    with pytest.raises(ValueError,match="overlap"): validate_bundle(b,"toy")

def test_bundle_rejects_normalized_targets_outside_unit_interval():
    x=torch.rand(2,3,32,32)*2-1
    b={"train_obs":torch.rand(2,4),"val_obs":torch.rand(1,4),"test_obs":torch.rand(1,4),
       "train_images":x,"val_images":torch.rand(1,3,32,32),"test_images":torch.rand(1,3,32,32),
       "train_ids":[1,2],"val_ids":[3],"test_ids":[4]}
    with pytest.raises(ValueError,match="raw RGB"): validate_bundle(b,"toy")

def test_bootstrap_ci_uses_image_count():
    out=bootstrap_ci([1,2,3,4],seed=1,reps=100)
    assert out["n_images"]==4 and out["ci_low"] <= out["mean"] <= out["ci_high"]

def test_prior_baseline_is_pixel_mean():
    train=torch.zeros(2,3,32,32); train[1]=1
    prior=prior_baselines(train)["image_prior_pixel_mean"]
    assert torch.allclose(prior,torch.full_like(prior,.5))

def test_r2_refuses_cpu_experiment():
    with pytest.raises(RuntimeError,match="CUDA"):
        run_r2({}, "should_not_be_created", device="cpu")
