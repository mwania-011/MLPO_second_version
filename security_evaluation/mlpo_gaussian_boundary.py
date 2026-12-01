"""Fail-closed Gaussian comparator boundary contract for MLPO.

This module performs no training, model loading, or official-test access.
It distinguishes an independent 64-D Gaussian public release from the
post-unmask receiver-input perturbation diagnostic in phase2c_gaussian.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from security_evaluation.feature_protection_baselines import gaussian_feature_mechanism

PUBLIC_DIM = 64
ENCODER_DIM = 512
RECEIVER_DIM = 64

@dataclass(frozen=True)
class GaussianBoundary:
    source: str = "noiseless_projection_64d_before_mlpo_discrete_noise_or_mask"
    public_release: str = "l2_clip_then_gaussian_64d"
    receiver_policy: str = "frozen_receiver_evaluation_only_no_retraining"
    utility_status: str = "UNVALIDATED_RECEIVER_DISTRIBUTION_SHIFT"
    official_test_status: str = "LOCKED"
    formal_mlpo_dp_claim: bool = False

def validate_boundary(*, source_dim: int, receiver_dim: int = RECEIVER_DIM,
                      source_name: str = "noiseless_projection_64d_before_mlpo_discrete_noise_or_mask"):
    """Never silently feed 512-D encoder features to the 64-D receiver."""
    if source_dim != PUBLIC_DIM or receiver_dim != RECEIVER_DIM:
        raise ValueError("Gaussian public release must be 64-D and receiver must accept 64-D; no implicit projection")
    if source_name != GaussianBoundary().source:
        raise ValueError("Independent Gaussian comparator must start before MLPO discrete noise and masking")
    return GaussianBoundary()

def release_gaussian_public(noiseless_projection: torch.Tensor, *, clip_norm: float,
                            epsilon: float, delta: float, generator: torch.Generator):
    """Generate independent Gaussian public observations from 64-D clean projection.

    Source must be regenerated from the frozen encoder/adapter/operator on
    train/validation images. The R2 bundle's v4_public and v5_public already
    include discrete noise and must not be substituted as source.
    """
    if not isinstance(noiseless_projection, torch.Tensor) or noiseless_projection.ndim != 2:
        raise ValueError("Expected [N,64] clean projection")
    validate_boundary(source_dim=noiseless_projection.shape[1])
    if generator is None:
        raise ValueError("Explicit seeded generator required for reproducibility")
    if not noiseless_projection.is_floating_point() or not bool(torch.isfinite(noiseless_projection).all()):
        raise ValueError("Finite floating-point clean projection required")
    result, meta = gaussian_feature_mechanism(
        noiseless_projection, clip_norm=clip_norm, epsilon=epsilon,
        delta=delta, generator=generator)
    if result.shape != noiseless_projection.shape or not bool(torch.isfinite(result).all()):
        raise ValueError("Invalid Gaussian public release")
    meta.update({
        "source": GaussianBoundary().source,
        "public_release": GaussianBoundary().public_release,
        "receiver_policy": GaussianBoundary().receiver_policy,
        "utility_status": GaussianBoundary().utility_status,
        "official_test_accessed": False,
        "mlpo_formal_dp_claim": False,
        "comparability_note": "Receiver trained on MLPO authorized inputs; Gaussian utility is out-of-distribution until validated. Reconstruction comparison needs a separately fitted attacker on Gaussian releases."
    })
    return result, meta
