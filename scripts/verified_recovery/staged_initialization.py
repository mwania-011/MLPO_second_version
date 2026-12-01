"""Strict, read-only MLPO Stage A/B1 initialization."""

import hashlib
from pathlib import Path

import torch

from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo
from scripts.verified_recovery.verified_core import sha256


ALLOWED_ENCODER_EXCLUSIONS = frozenset({
    "fc.weight",
    "fc.bias",
})


def state_hash(state):
    """Canonical hash over names, tensor metadata and tensor bytes."""
    digest = hashlib.sha256()

    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())

    return digest.hexdigest()


def strict_load(module, state, component):
    expected = module.state_dict()

    if set(expected) != set(state):
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        raise RuntimeError(
            f"{component} key mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    for name in expected:
        if expected[name].shape != state[name].shape:
            raise RuntimeError(
                f"{component}.{name}: shape mismatch"
            )

        if expected[name].dtype != state[name].dtype:
            raise RuntimeError(
                f"{component}.{name}: dtype mismatch"
            )

    module.load_state_dict(state, strict=True)

    for name, tensor in module.state_dict().items():
        if not torch.equal(tensor.cpu(), state[name].cpu()):
            raise RuntimeError(
                f"{component}.{name}: tensor equality failed"
            )

    return state_hash(state)


def initialize_staged_model(
    artifact_root,
    seed,
    expected_stage_a_sha256,
    expected_b1_sha256,
):
    root = Path(artifact_root)

    stage_a = (
        root / f"results/seed_{seed}/stage_a/best.pt"
    )
    b1 = (
        root / f"results/seed_{seed}/stage_b1_initialization.pt"
    )

    for path in (stage_a, b1):
        if not path.is_file():
            raise FileNotFoundError(path)

    stage_a_hash = sha256(stage_a)
    b1_hash = sha256(b1)

    if stage_a_hash != expected_stage_a_sha256:
        raise RuntimeError("Stage A SHA256 mismatch")

    if b1_hash != expected_b1_sha256:
        raise RuntimeError("B1 SHA256 mismatch")

    a = torch.load(
        stage_a, map_location="cpu", weights_only=True
    )
    b = torch.load(
        b1, map_location="cpu", weights_only=True
    )

    if b["seed"] != seed:
        raise RuntimeError("B1 seed mismatch")

    if b["matrix_seed"] != 71017:
        raise RuntimeError("B1 matrix seed mismatch")

    model = build_authentic_mlpo(
        matrix_seed=71017,
        adapter_bound=1.0,
        temperature=2.0,
    )

    encoder_state = a["model"]

    excluded = set(encoder_state) - set(
        model.encoder.state_dict()
    )

    if excluded != ALLOWED_ENCODER_EXCLUSIONS:
        raise RuntimeError(
            f"Unexpected encoder exclusions: {excluded}"
        )

    filtered_encoder = {
        key: value
        for key, value in encoder_state.items()
        if key not in ALLOWED_ENCODER_EXCLUSIONS
    }

    component_hashes = {
        "encoder": strict_load(
            model.encoder, filtered_encoder, "encoder"
        ),
        "adapter": strict_load(
            model.adapter, b["adapter"], "adapter"
        ),
        "receiver": strict_load(
            model.receiver, b["receiver"], "receiver"
        ),
    }

    provenance = {
        "initialization": "stage_a_plus_b1_initialization",
        "seed": seed,
        "stage_a_path": str(stage_a),
        "stage_a_sha256": stage_a_hash,
        "b1_path": str(b1),
        "b1_sha256": b1_hash,
        "excluded_stage_a_keys": sorted(excluded),
        "component_state_sha256": component_hashes,
        "adapter_temperature": 2.0,
        "matrix_seed": 71017,
        "checkpoint_tensor_equality_verified": True,
    }

    return model, provenance
