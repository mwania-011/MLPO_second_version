"""External-comparator primitives for fixed-dimensional released features.

The Gaussian mechanism is calibrated to the classical (epsilon, delta)-DP bound
for a single clipped feature-vector release under replace-one feature adjacency.
This guarantee is about the clipped feature vector, not automatically about raw
images, training data, or repeated/composed releases.

The square orthogonal transform is an invertible randomized-transformation
control, not a privacy guarantee: an attacker who knows the matrix can invert it.
"""
from __future__ import annotations

import math
import torch


def _validate_matrix(x: torch.Tensor) -> None:
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError("features must be a nonempty [N,D] tensor")
    if not x.is_floating_point() or not torch.isfinite(x).all().item():
        raise ValueError("features must be finite floating-point values")


def l2_clip_rows(x: torch.Tensor, clip_norm: float) -> torch.Tensor:
    _validate_matrix(x)
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm must be positive and finite")
    norms = torch.linalg.vector_norm(x, ord=2, dim=1, keepdim=True)
    scale = torch.clamp(clip_norm / norms.clamp_min(torch.finfo(x.dtype).tiny), max=1.0)
    return x * scale


def gaussian_feature_mechanism(features: torch.Tensor, *, clip_norm: float,
                               epsilon: float, delta: float,
                               generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
    """Clip each feature row and add calibrated Gaussian noise.

    Uses sigma = (2*C)*sqrt(2*ln(1.25/delta))/epsilon, the classical sufficient
    bound for 0 < epsilon <= 1 and 0 < delta < 1. The factor 2*C is the
    replace-one L2 sensitivity of a row-wise clipped vector in the ball of radius C.
    """
    _validate_matrix(features)
    if not (math.isfinite(epsilon) and 0 < epsilon <= 1):
        raise ValueError("classical Gaussian calibration requires 0 < epsilon <= 1")
    if not (math.isfinite(delta) and 0 < delta < 1):
        raise ValueError("delta must lie in (0,1)")
    clipped = l2_clip_rows(features, clip_norm)
    sensitivity = 2.0 * float(clip_norm)
    sigma = sensitivity * math.sqrt(2.0 * math.log(1.25 / float(delta))) / float(epsilon)
    noise_device = features.device if generator is None else torch.device(generator.device)
    noise = torch.randn(features.shape, dtype=features.dtype, device=noise_device, generator=generator)
    output = clipped + noise.to(features.device) * sigma
    return output, {
        "method": "classical_gaussian_mechanism_on_clipped_feature_vectors",
        "epsilon": float(epsilon), "delta": float(delta), "clip_norm": float(clip_norm),
        "l2_sensitivity_replace_one": sensitivity, "noise_standard_deviation": float(sigma),
        "feature_vector_release_only": True, "composition_accounted": False,
        "raw_image_dp_claim": False,
        "reference": "Dwork and Roth, The Algorithmic Foundations of Differential Privacy, 2014",
    }


def _orthogonal_matrix(dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((dim, dim), generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(raw)
    signs = torch.sign(torch.diagonal(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0)


def orthogonal_feature_transform(features: torch.Tensor, *, seed: int) -> tuple[torch.Tensor, dict]:
    """Apply a seeded square orthogonal transform, preserving N and D exactly."""
    _validate_matrix(features)
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    dim = int(features.shape[1])
    q = _orthogonal_matrix(dim, seed).to(device=features.device, dtype=features.dtype)
    transformed = features @ q
    return transformed, {
        "method": "seeded_square_orthogonal_feature_transform", "seed": seed,
        "input_dim": dim, "output_dim": dim, "invertible_in_exact_arithmetic": True,
        "attacker_knows_transform": True, "formal_privacy_guarantee": False,
        "interpretation": "negative control: known square orthogonal transforms are reversible",
    }


def inverse_orthogonal_feature_transform(features: torch.Tensor, *, seed: int) -> torch.Tensor:
    """Invert orthogonal_feature_transform when the seed/matrix is known."""
    _validate_matrix(features)
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    q = _orthogonal_matrix(int(features.shape[1]), seed).to(device=features.device, dtype=features.dtype)
    return features @ q.T
