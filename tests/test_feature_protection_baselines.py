import pytest
import torch

from security_evaluation.feature_protection_baselines import (
    gaussian_feature_mechanism, inverse_orthogonal_feature_transform,
    l2_clip_rows, orthogonal_feature_transform,
)


def test_l2_clip_rows_respects_radius_and_direction():
    x = torch.tensor([[3.0, 4.0], [0.2, 0.1]])
    y = l2_clip_rows(x, 1.0)
    assert torch.linalg.vector_norm(y, dim=1).tolist() == pytest.approx([1.0, 0.2236068])
    assert torch.allclose(y[0] / y[0, 0], x[0] / x[0, 0])


def test_gaussian_mechanism_reproducible_and_dimension_preserving():
    x = torch.randn(12, 64, generator=torch.Generator().manual_seed(8))
    a, meta = gaussian_feature_mechanism(
        x, clip_norm=1.5, epsilon=1.0, delta=1e-5,
        generator=torch.Generator().manual_seed(91))
    b, _ = gaussian_feature_mechanism(
        x, clip_norm=1.5, epsilon=1.0, delta=1e-5,
        generator=torch.Generator().manual_seed(91))
    assert a.shape == x.shape
    assert torch.equal(a, b)
    assert meta["l2_sensitivity_replace_one"] == 3.0
    assert meta["feature_vector_release_only"] is True
    assert meta["raw_image_dp_claim"] is False


@pytest.mark.parametrize("kwargs", [
    {"clip_norm": 0, "epsilon": 1.0, "delta": 1e-5},
    {"clip_norm": 1.0, "epsilon": 2.0, "delta": 1e-5},
    {"clip_norm": 1.0, "epsilon": 1.0, "delta": 0},
])
def test_gaussian_mechanism_rejects_invalid_privacy_parameters(kwargs):
    with pytest.raises(ValueError):
        gaussian_feature_mechanism(torch.ones(2, 3), **kwargs)


def test_orthogonal_transform_preserves_shape_norm_and_is_reversible():
    x = torch.randn(20, 64, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    y, meta = orthogonal_feature_transform(x, seed=44)
    z = inverse_orthogonal_feature_transform(y, seed=44)
    assert y.shape == x.shape
    assert torch.allclose(torch.linalg.vector_norm(x, dim=1),
                          torch.linalg.vector_norm(y, dim=1), atol=1e-10)
    assert torch.allclose(z, x, atol=1e-10)
    assert meta["formal_privacy_guarantee"] is False


def test_feature_baselines_reject_nonfinite_input():
    x = torch.ones(3, 4)
    x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        orthogonal_feature_transform(x, seed=1)
