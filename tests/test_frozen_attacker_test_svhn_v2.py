from pathlib import Path
from scripts.frozen_attacker_test_v1 import checked_manifest, windowed_ssim
import torch

def test_windowed_ssim_identity():
    x = torch.rand(2,3,32,32)
    assert torch.allclose(windowed_ssim(x,x), torch.ones(2), atol=1e-5)

def test_missing_classifier_fails():
    try:
        checked_manifest(Path('not_present'), Path('not_present'), 'svhn', 20261017, 'split', 65932, 7325)
    except FileNotFoundError:
        return
    raise AssertionError('Expected missing checkpoint failure')
