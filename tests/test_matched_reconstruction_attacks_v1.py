import torch
from scripts.run_matched_reconstruction_attacks_v1 import (
    MLPDecoder, ConvDecoder, ssim_per_image, to_rgb, evaluate,
)

def test_decoder_shapes():
    for cls in (MLPDecoder, ConvDecoder):
        x = cls()(torch.randn(2, 64))
        assert x.shape == (2, 3, 32, 32)
        assert torch.isfinite(x).all()
        assert x.min() >= 0 and x.max() <= 1

def test_global_ssim_identity():
    x = torch.rand(3, 3, 32, 32)
    assert torch.allclose(ssim_per_image(x, x), torch.ones(3), atol=1e-5)

def test_inverse_normalization():
    rgb = torch.rand(2, 3, 32, 32)
    mean = torch.tensor([.4914, .4822, .4465]).view(1, 3, 1, 1)
    std = torch.tensor([.247, .2435, .2616]).view(1, 3, 1, 1)
    assert torch.allclose(to_rgb((rgb-mean)/std, mean, std), rgb, atol=1e-6)

def test_metrics_finite():
    model = MLPDecoder()
    out = evaluate(model, torch.randn(3, 64), torch.rand(3, 3, 32, 32), 2, 'cpu')
    assert out['images'] == 3
    assert all(torch.isfinite(torch.tensor(out[k])) for k in ('mse','psnr_db','ssim_global'))
