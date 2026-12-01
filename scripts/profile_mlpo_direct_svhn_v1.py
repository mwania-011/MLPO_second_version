#!/usr/bin/env python3
"""Direct instrumentation of the original SVHN MLPO keyed-inference path.

This profiler wraps the actual functions invoked by FrozenObservation.inference.
It does not alter model weights, checkpoints, protocol parameters, or source files.
Instrumented component timings are diagnostic and include synchronization at
instrumentation boundaries. A separate uninstrumented end-to-end pass is measured
after every wrapper/hook has been removed.
"""
import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import scripts.evaluate_svhn_reconstruction_v1 as evalmod
import mlpo_v5.keyed_release as kr
from scripts.run_matched_five_methods_v2 import loaders


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Recorder:
    def __init__(self, device):
        self.device = device
        self.samples = defaultdict(list)
        self.active = defaultdict(int)

    def timed(self, name, fn):
        def wrapped(*args, **kwargs):
            sync(self.device)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                sync(self.device)
                self.samples[name].append((time.perf_counter() - t0) * 1000.0)
        return wrapped

    def add(self, name, ms):
        self.samples[name].append(float(ms))

    def summarize(self, name):
        v = self.samples.get(name, [])
        if not v:
            return {"calls": 0, "status": "NOT_OBSERVED"}
        return {
            "calls": len(v),
            "median_ms_per_call": float(np.median(v)),
            "mean_ms_per_call": float(np.mean(v)),
            "p95_ms_per_call": float(np.percentile(v, 95)),
            "total_ms": float(np.sum(v)),
            "raw_ms": [float(x) for x in v],
        }


def measure_batch(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(device)
    vals = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        vals.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(np.median(vals)),
        "mean_ms": float(np.mean(vals)),
        "p95_ms": float(np.percentile(vals, 95)),
        "min_ms": float(np.min(vals)),
        "repeats": len(vals),
        "raw_ms": [float(x) for x in vals],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint-root", required=True)
    ap.add_argument("--output", default="results_mlpo_direct_profile_svhn_v1/direct_profile.json")
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.batch_size < 1 or args.warmup < 0 or args.repeats < 1:
        ap.error("batch-size/repeats must be positive and warmup nonnegative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing CPU fallback")

    device = torch.device(args.device)
    evalmod.seed_all(args.seed)

    _, val_loader, _, split = loaders(
        "svhn", args.data_root, args.seed, args.batch_size,
        workers=0, download=False
    )
    x, _ = next(iter(val_loader))
    x = x[:args.batch_size].to(device)

    obs, checkpoint = evalmod.load_frozen(
        "mlpo", Path(args.checkpoint_root), args.seed, device
    )
    net = obs.model.net
    channel = obs.channel
    recorder = Recorder(device)

    # Retain originals so every monkeypatch is restored even on failure.
    originals = {}
    hooks = []

    def patch(obj, attr, name):
        original = getattr(obj, attr)
        originals[(obj, attr)] = original
        setattr(obj, attr, recorder.timed(name, original))

    try:
        # Actual model stages reached by adapter_representation(x).
        # Forward hooks measure module execution on the real inference call.
        def module_hook(name):
            def pre(_module, _inputs):
                sync(device)
                _module.__dict__.setdefault("_direct_prof_stack", []).append(time.perf_counter())
            def post(_module, _inputs, _output):
                sync(device)
                t0 = _module.__dict__["_direct_prof_stack"].pop()
                recorder.add(name, (time.perf_counter() - t0) * 1000.0)
            return pre, post

        for module, name in ((net.encoder, "encoder_forward"),
                             (net.adapter, "learned_adapter_forward"),
                             (net.receiver, "classifier_forward")):
            pre, post = module_hook(name)
            hooks.append(module.register_forward_pre_hook(pre))
            hooks.append(module.register_forward_hook(post))

        # Wrap adapter representation function at the exact call site used by
        # FrozenObservation.inference; it includes encoder + adapter transform.
        patch(evalmod, "adapter_representation", "adapter_representation_total")

        # Exact keyed-channel/session operations used by the original inference.
        patch(channel, "begin_session", "begin_session_total")
        patch(channel, "public_release", "public_release_total")
        patch(channel, "authorized_receiver_input", "authorized_receiver_input_total")

        # Split public_release into its actual noise sampler and StateMaskSession.release.
        patch(kr, "sample_v4_noise", "noise_sampling_actual")
        patch(kr.StateMaskSession, "release", "session_release_mask_application")
        patch(kr.StateMaskSession, "unmask", "session_unmask")
        patch(kr, "center_modular", "center_modular_conversion")

        # Time OS-backed random draws inside the actual StateMaskSession constructor.
        # Count and aggregate randbelow calls; this is CPU wall-clock time.
        original_randbelow = kr.secrets.randbelow
        originals[(kr.secrets, "randbelow")] = original_randbelow
        def timed_randbelow(n):
            t0 = time.perf_counter()
            try:
                return original_randbelow(n)
            finally:
                recorder.add("mask_random_draw_single_call",
                             (time.perf_counter() - t0) * 1000.0)
        kr.secrets.randbelow = timed_randbelow

        # Instrumented pass: invokes the exact production inference method.
        def instrumented_call():
            with torch.inference_mode():
                return obs.inference(x, args.seed + 1000)

        print("Running direct-instrumentation warm-up and measurement ...", flush=True)
        for _ in range(args.warmup):
            instrumented_call()
        sync(device)
        for _ in range(args.repeats):
            instrumented_call()

    finally:
        # Remove hooks and restore every patched function before clean E2E timing.
        for h in hooks:
            h.remove()
        for (obj, attr), original in reversed(list(originals.items())):
            setattr(obj, attr, original)

    # Uninstrumented end-to-end measurement: no per-component hooks/wrappers.
    print("Running clean end-to-end timing after restoring originals ...", flush=True)
    clean_e2e = measure_batch(
        lambda: obs.inference(x, args.seed + 1000),
        device, args.warmup, args.repeats
    )

    # Separate operator trace to identify actual CPU copies and device transfers.
    # This trace is diagnostic and is deliberately not used for latency statistics.
    print("Capturing one separate PyTorch operator trace ...", flush=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities, record_shapes=False, profile_memory=False
    ) as prof:
        with torch.inference_mode():
            obs.inference(x, args.seed + 1000)
        sync(device)
    transfer_ops = []
    for item in prof.key_averages():
        key = item.key.lower()
        if any(token in key for token in ("aten::to", "aten::_to_copy",
                                          "aten::copy_", "memcpy", "memset")):
            transfer_ops.append({
                "operator": item.key,
                "calls": int(item.count),
                "self_cpu_time_us": float(item.self_cpu_time_total),
                "self_device_time_us": float(
                    getattr(item, "self_device_time_total",
                            getattr(item, "self_cuda_time_total", 0.0))
                ),
            })

    # Summaries are per invocation. Per-batch total component cost is the sum
    # of event totals divided by the number of instrumented full-pipeline calls.
    instrumented_calls = args.warmup + args.repeats
    names = [
        "adapter_representation_total", "encoder_forward", "learned_adapter_forward",
        "begin_session_total", "mask_random_draw_single_call",
        "noise_sampling_actual", "session_release_mask_application",
        "public_release_total", "session_unmask", "center_modular_conversion",
        "authorized_receiver_input_total", "classifier_forward"
    ]
    components = {n: recorder.summarize(n) for n in names}

    # Per-batch average totals across the measured (non-warmup) calls.
    per_batch = {}
    for n in names:
        vals = recorder.samples.get(n, [])
        if n == "mask_random_draw_single_call":
            # All random draws are nested inside begin_session; retain total per
            # measured inference, excluding warm-up, using calls per batch.
            m = net.operator.A.shape[0] * args.batch_size
            per_batch[n] = {
                "total_ms_per_inference_batch_estimate":
                    float(np.sum(vals[-args.repeats * m:]) / args.repeats)
                    if len(vals) >= args.repeats * m else None,
                "note": "Aggregate of OS random draws inside StateMaskSession initialization."
            }
        else:
            per_batch[n] = {
                "total_ms_per_inference_batch_measured":
                    float(np.sum(vals[-args.repeats:]) / args.repeats)
                    if len(vals) >= args.repeats else None,
                "calls_per_inference_batch_expected": args.batch_size
                    if n in ("begin_session_total", "noise_sampling_actual",
                             "session_release_mask_application", "public_release_total",
                             "session_unmask", "center_modular_conversion",
                             "authorized_receiver_input_total") else 1
            }

    # Estimate non-random session setup cost from actual begin_session totals.
    # This remainder includes quantization/state conversion, CPU matrix copy,
    # projection, and allocations; it is not split further without source edits.
    begin_batch_ms = per_batch.get("begin_session_total", {}).get(
        "total_ms_per_inference_batch_measured"
    )
    random_batch_ms = per_batch.get("mask_random_draw_single_call", {}).get(
        "total_ms_per_inference_batch_estimate"
    )
    session_setup_remainder = (
        max(0.0, begin_batch_ms - random_batch_ms)
        if begin_batch_ms is not None and random_batch_ms is not None else None
    )

    report = {
        "status": "COMPLETE",
        "profile_type": "direct instrumentation of original FrozenObservation.inference",
        "dataset": "SVHN",
        "method": "MLPO keyed release and authorized inference",
        "checkpoint": checkpoint,
        "split": split,
        "hardware": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "protocol": {
            "batch_size": len(x), "warmup": args.warmup, "timing_repeats": args.repeats,
            "seed": args.seed, "noise_seed": args.seed + 1000,
            "timing": "synchronized wall-clock around actual original functions",
            "instrumented_pipeline_calls": instrumented_calls,
            "clean_end_to_end_calls": args.repeats,
            "note": (
                "Instrumentation synchronizes at component boundaries and therefore "
                "adds diagnostic overhead. Use component timings to rank actual functions, "
                "not as an additive decomposition. Clean end-to-end timing is collected "
                "after all wrappers and hooks are restored."
            )
        },
        "component_call_statistics": components,
        "per_inference_batch_estimates": per_batch,
        "session_initialization_non_rng_remainder_ms_per_batch": session_setup_remainder,
        "pytorch_transfer_and_copy_operator_trace": transfer_ops,
        "clean_uninstrumented_end_to_end": clean_e2e,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {out}")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DIRECT PROFILE COMPLETE: {out}", flush=True)
    print(json.dumps({
        "clean_end_to_end_median_ms": clean_e2e["median_ms"],
        "instrumented_components": list(components),
    }, indent=2))


if __name__ == "__main__":
    main()
