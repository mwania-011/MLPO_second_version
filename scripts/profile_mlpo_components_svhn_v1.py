#!/usr/bin/env python
"""Component-level latency profiler for the frozen SVHN MLPO-v5 inference path.

Run from the MLPO-v5-GitHub repository root. This script does not train models,
write checkpoints, or modify the original evaluation artifacts. It writes a
separate JSON report. Component timings are diagnostic; end-to-end latency is
measured independently using the original FrozenObservation.inference path.
"""
import argparse
import json
import math
import secrets
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_svhn_reconstruction_v1 import (
    load_frozen, seed_all
)
from scripts.run_matched_five_methods_v2 import loaders
from scripts.verified_recovery.authentic_mlpo import adapter_representation
from mlpo_v5.keyed_release import sample_v4_noise, center_modular


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, device, warmup, repeats):
    """Synchronized wall-clock measurement; includes CPU work in fn."""
    for _ in range(warmup):
        fn()
    sync(device)
    values = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        values.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(np.median(values)),
        "mean_ms": float(np.mean(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(np.min(values)),
        "repeats": len(values),
        "raw_ms": values,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint-root", default="results_matched_table_i_classification_v2")
    p.add_argument("--output", default="results_mlpo_component_profile_svhn_v1/component_latency.json")
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    if args.batch_size < 1 or args.warmup < 0 or args.repeats < 1:
        p.error("batch-size/repeats must be positive and warmup nonnegative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")

    device = torch.device(args.device)
    seed_all(args.seed)

    # Use the exact saved SVHN split and the original frozen MLPO checkpoint loader.
    _, val, _, split = loaders(
        "svhn", args.data_root, args.seed, args.batch_size,
        workers=0, download=False
    )
    batch, _ = next(iter(val))
    batch = batch[:args.batch_size].to(device)

    obs, checkpoint = load_frozen(
        "mlpo", Path(args.checkpoint_root), args.seed, device
    )
    net = obs.model.net
    operator = net.operator
    q = int(operator.q)
    gamma = float(operator.gamma)

    # Stage inputs are prepared once, outside each timed region.
    with torch.inference_mode():
        encoder_features = net.encoder(batch)
        adapter_linear = net.adapter(encoder_features)
        h = adapter_representation(net, batch)

    h_rows = [row.detach() for row in h]
    cpu_A = operator.A.detach().to(device="cpu", dtype=torch.int64)
    states = [
        torch.remainder(
            torch.floor(gamma * row.detach().to("cpu") + 0.5).to(torch.int64), q
        )
        for row in h_rows
    ]

    def encoder_fn():
        with torch.inference_mode():
            return net.encoder(batch)

    def adapter_fn():
        with torch.inference_mode():
            return net.adapter(encoder_features)

    def bounded_adapter_fn():
        with torch.inference_mode():
            v = net.adapter(encoder_features)
            return float(net.adapter_bound) * torch.tanh(
                v / (float(net.adapter_bound) * float(net.adapter_tanh_temperature))
            )

    def quantization_fn():
        return [
            torch.remainder(
                torch.floor(gamma * row.detach().to("cpu") + 0.5).to(torch.int64), q
            )
            for row in h_rows
        ]

    def projection_fn():
        projected = []
        for state in states:
            # Mirror StateMaskSession.__init__: obtain the CPU int64 matrix
            # for each row, then perform integer projection and reduction.
            row_A = operator.A.detach().to(device="cpu", dtype=torch.int64)
            projected.append(torch.remainder(row_A @ state, q))
        return projected

    # Match the original code's CPU noise generation and per-row seeded generator.
    def noise_fn():
        out = []
        for i in range(len(h_rows)):
            g = torch.Generator(device="cpu").manual_seed(args.seed + 1000)
            out.append(sample_v4_noise(operator, generator=g))
        return out

    projections = projection_fn()
    noises = noise_fn()

    def mask_generation_fn():
        return [
            torch.tensor(
                [secrets.randbelow(q) for _ in range(int(operator.A.shape[0]))],
                dtype=torch.int64,
            )
            for _ in h_rows
        ]

    masks = mask_generation_fn()

    def mask_application_fn():
        return [
            torch.remainder(projections[i] + masks[i] + noises[i], q)
            for i in range(len(h_rows))
        ]

    public_values = mask_application_fn()

    def recovery_fn():
        recovered = []
        for i in range(len(h_rows)):
            residues = torch.remainder(public_values[i] - masks[i], q)
            receiver_value = center_modular(residues, q).to(dtype=h.dtype) / q
            # Mirror the original per-row CPU-to-device receiver transfer.
            recovered.append(receiver_value.to(device=device, dtype=h.dtype))
        return torch.stack(recovered)

    recovered = recovery_fn()

    def classifier_fn():
        with torch.inference_mode():
            return net.receiver(recovered)

    def full_pipeline_fn():
        with torch.inference_mode():
            # Original inference method includes encoder, adapter, per-state
            # session construction, fresh noise, public mask release,
            # authorized unmasking, transfer, and receiver classifier.
            return obs.inference(batch, args.seed + 1000)

    stages = {
        "encoder": encoder_fn,
        "learned_adapter_linear": adapter_fn,
        "learned_adapter_with_bounding": bounded_adapter_fn,
        "quantization_state_conversion": quantization_fn,
        "modular_projection_and_reduction": projection_fn,
        "noise_sampling": noise_fn,
        "mask_generation": mask_generation_fn,
        "mask_application": mask_application_fn,
        "authorized_recovery_and_receiver_format_conversion": recovery_fn,
        "classifier_inference": classifier_fn,
        "complete_end_to_end_pipeline": full_pipeline_fn,
    }

    results = {}
    for name, fn in stages.items():
        print(f"Timing {name} ...", flush=True)
        results[name] = measure(fn, device, args.warmup, args.repeats)

    # Report component medians as descriptive diagnostics, not as an additive
    # decomposition of the independently measured end-to-end wall-clock time.
    component_names = [
        "encoder",
        "learned_adapter_with_bounding",
        "quantization_state_conversion",
        "modular_projection_and_reduction",
        "noise_sampling",
        "mask_generation",
        "mask_application",
        "authorized_recovery_and_receiver_format_conversion",
        "classifier_inference",
    ]
    component_sum = sum(results[n]["median_ms"] for n in component_names)
    e2e = results["complete_end_to_end_pipeline"]["median_ms"]

    report = {
        "status": "COMPLETE",
        "dataset": "SVHN",
        "method": "MLPO keyed release and authorized inference",
        "checkpoint": checkpoint,
        "split": split,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "protocol": {
            "batch_size": len(batch),
            "warmup": args.warmup,
            "timing_repeats": args.repeats,
            "seed": args.seed,
            "q": q,
            "gamma": gamma,
            "timing": "synchronized wall-clock; CPU keyed operations included",
            "note": (
                "Each component is timed independently. Component medians are not "
                "expected to sum exactly to end-to-end latency because of synchronization, "
                "allocation, transfer, and interaction overhead. End-to-end timing calls "
                "the original FrozenObservation.inference implementation."
            ),
        },
        "timings": results,
        "diagnostics": {
            "sum_of_selected_component_medians_ms": float(component_sum),
            "independently_measured_end_to_end_median_ms": float(e2e),
            "component_sum_to_end_to_end_ratio": float(component_sum / e2e) if e2e else None,
        },
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {out}")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nPROFILE COMPLETE: {out}", flush=True)
    print(json.dumps(report["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
