"""Authentic MLPO model composition for scientific recovery.

Uses the original temperature-aware Stage C implementation.
No synthetic privacy metrics or fixed-tanh substitute.
"""

import torch
from torch import nn

from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.train_stage_c_bounded import ProtectedModel


def build_authentic_mlpo(
    matrix_seed=71017,
    adapter_bound=1.0,
    temperature=2.0,
    receiver_hidden=512,
    num_classes=10,
):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    if adapter_bound <= 0:
        raise ValueError("Adapter bound must be positive")

    classifier = make_resnet18()
    encoder = encoder_from_classifier(classifier)

    adapter = RepresentationAdapter(
        in_features=512,
        out_features=64,
    )

    operator = MLPOOperator(
        matrix_seed=matrix_seed,
        q=17,
        gamma=4,
    )

    receiver = Receiver(
        in_features=64,
        hidden=receiver_hidden,
        num_classes=num_classes,
    )

    model = ProtectedModel(
        encoder,
        adapter,
        operator,
        receiver,
    )

    model.adapter_bound = float(adapter_bound)
    model.adapter_tanh_temperature = float(temperature)

    return model


def adapter_representation(model, images):
    """Return the exact bounded adapter representation."""

    h = model.adapter(model.encoder(images))

    bound = float(model.adapter_bound)
    temperature = float(model.adapter_tanh_temperature)

    return bound * torch.tanh(
        h / (bound * temperature)
    )


def receiver_logits_from_representation(
    model,
    representation,
    noise_generator=None,
):
    """Apply the original MLPO operator and trained receiver."""

    z = model.operator(
        representation,
        generator=noise_generator,
    )

    return model.receiver(z)


def forward_with_observation(
    model,
    images,
    noise_generator=None,
):
    """Return trusted receiver observation and classification logits.

    The observation is confidential receiver-side data.
    It must not be treated as a public keyed release.
    """

    h = adapter_representation(model, images)

    z = model.operator(
        h,
        generator=noise_generator,
    )

    logits = model.receiver(z)

    return logits, z
