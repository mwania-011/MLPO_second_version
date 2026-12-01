#!/usr/bin/env python3
"""Read-only A/B benchmark: cache the public CPU projection matrix per channel.
No repository source files or checkpoints are modified.
"""
import argparse
import hashlib
import json
import secrets
import time
from pathlib import Path

import numpy as np
import torch

import scripts.evaluate_svhn_reconstruction_v1 as ev
from scripts.run_matched_five_methods_v2 import loaders
import mlpo_v5.keyed_release as kr


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bench(fn, dev, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(dev)
    out = []
    for _ in range(repeats):
        sync(dev)
        t = time.perf_counter()
        fn()
        sync(dev)
        out.append(1000 * (time.perf_counter() - t))
    return dict(median_ms=float(np.median(out)), mean_ms=float(np.mean(out)),
                p95_ms=float(np.percentile(out, 95)), samples_ms=out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint-root", default="results_svhn_stagea_recovery_v1/training")
    ap.add_argument("--output", default="results_mlpo_session_cache_svhn_v1/benchmark.json")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--device", default="cuda:0")
    a=ap.parse_args()
    if a.repeats < 2 or a.batch_size < 1 or a.warmup < 0:
        ap.error("Invalid repeat/batch/warmup settings")
    dev=torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    ev.seed_all(a.seed)
    _, loader, _, _ = loaders("svhn", a.data_root, a.seed, a.batch_size,
                              workers=0, download=False)
    x,_=next(iter(loader))
    x=x[:a.batch_size].to(dev)
    obs, ckpt=ev.load_frozen("mlpo",Path(a.checkpoint_root),a.seed,dev)
    channel=obs.channel
    orig_begin=channel.begin_session
    orig_randbelow=kr.secrets.randbelow

    # Fixed, public, preprocessed A; only the repeated per-image copy is avoided.
    # No key material is cached. Original StateMaskSession.__init__ is preserved.
    A=channel.operator.A.detach().to(device="cpu",dtype=torch.int64)
    q=int(channel.operator.q)
    A_cached=torch.remainder(A.clone(),q).contiguous()
    A_digest=hashlib.sha256(A_cached.numpy().tobytes()).hexdigest()

    class CachedMatrixSession(kr.StateMaskSession):
        def __init__(self, state):
            if state.ndim != 1 or state.dtype != torch.int64 or state.numel() != A_cached.shape[1]:
                raise ValueError("Invalid state for cached matrix")
            self.q=q
            self._state=torch.remainder(state.detach().to("cpu").clone(),q)
            self._A=A_cached
            self._projection=torch.remainder(A_cached @ self._state,q)
            self._mask=torch.tensor([secrets.randbelow(q) for _ in range(A_cached.shape[0])],
                                    dtype=torch.int64)
            self._closed=False

    def cached_begin(h):
        if h.ndim != 1:
            raise ValueError("Expected one adapter vector")
        t=torch.floor(float(channel.operator.gamma)*h.detach().to("cpu")+0.5).to(torch.int64)
        return CachedMatrixSession(torch.remainder(t,q))

    def run():
        with torch.inference_mode():
            return obs.inference(x,a.seed+1000)

    # Equivalence test uses deterministic OS-random replacement *only* for this
    # test, so both paths receive identical masks. It is always restored.
    try:
        rng=np.random.default_rng(771)
        def deterministic(n):
            return int(rng.integers(0,n))
        kr.secrets.randbelow=deterministic
        rng=np.random.default_rng(771)
        ref=run().detach().cpu()
        channel.begin_session=cached_begin
        rng=np.random.default_rng(771)
        candidate=run().detach().cpu()
        if not torch.equal(ref,candidate):
            raise RuntimeError("Receiver-equivalence check FAILED; benchmark aborted")
    finally:
        kr.secrets.randbelow=orig_randbelow
        channel.begin_session=orig_begin

    # Benchmark real OS-backed independent masks, not deterministic test masks.
    # ABBA order reduces simple drift/order bias.
    results={"baseline":[],"cached_matrix":[]}
    try:
        for mode in ("baseline","cached_matrix","cached_matrix","baseline"):
            channel.begin_session=orig_begin if mode=="baseline" else cached_begin
            print("Benchmarking",mode,flush=True)
            results[mode].append(bench(run,dev,a.warmup,a.repeats))
    finally:
        channel.begin_session=orig_begin
        kr.secrets.randbelow=orig_randbelow

    # Combine raw samples across the two passes per mode.
    summary={}
    for mode, passes in results.items():
        samples=[v for pass_ in passes for v in pass_["samples_ms"]]
        summary[mode]={
            "median_ms":float(np.median(samples)),
            "mean_ms":float(np.mean(samples)),
            "p95_ms":float(np.percentile(samples,95)),
            "n":len(samples),
            "passes":passes,
        }
    base=summary["baseline"]["median_ms"]
    opt=summary["cached_matrix"]["median_ms"]
    report={
        "status":"COMPLETE",
        "checkpoint":ckpt,
        "device":str(dev),
        "gpu":torch.cuda.get_device_name(dev) if dev.type=="cuda" else None,
        "batch_size":len(x),
        "protocol":"ABBA, clean end-to-end wall-clock, no instrumentation",
        "optimization":"Cache only public reduced CPU projection matrix",
        "matrix_sha256":A_digest,
        "exact_receiver_equivalence_with_identical_masks_and_noise":True,
        "os_random_masks_used_in_benchmark":True,
        "baseline":summary["baseline"],
        "optimized":summary["cached_matrix"],
        "median_latency_change_percent":100*(opt/base-1),
        "speedup_ratio":base/opt,
        "notes":"Equivalence test uses a temporary deterministic mask source, restored before benchmarking. No production RNG or checkpoint is modified."
    }
    output=Path(a.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("status","exact_receiver_equivalence_with_identical_masks_and_noise","median_latency_change_percent","speedup_ratio")},indent=2))
    print("Saved:",output)


if __name__=="__main__":
    main()
