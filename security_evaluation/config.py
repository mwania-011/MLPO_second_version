"""Configuration, provenance, and artifact-safe output helpers."""
from __future__ import annotations
import hashlib, json, os, platform, sys
from datetime import datetime, timezone
from pathlib import Path
import torch

DEFAULTS = {
    "seed": 20261017, "matrix_seed": 71017, "q": 17, "gamma": 4, "sigma": 1.0,
    "noise_bound": 2, "beta": 1.0, "m": 64, "k": 64, "temperature": 2.0,
    "adapter_bound": 1.0, "data_root": "./data",
    "stage_a_checkpoint": "./results/seed_20261017/stage_a/best.pt",
    "protected_checkpoint": "./results_stage_c_adapter_tanh_T2_20261024/seed_20261017/stage_c/best.pt",
    "baseline_evaluation": "./results/baseline_seed_20261017_test_evaluation.json",
    "t2_evaluation": "./results/t2_inference_comparison_seed_20261017.json",
    "global_multirelease_summary": "./checkpoint_archive/global_multirelease_epoch14/summary.json",
    "max_eval_samples": 512, "candidate_sizes": [2, 5, 10, 20, 50],
    "top_k": [1, 3, 5], "release_counts": [1, 2, 5, 10, 20, 50, 100],
    "reconstruction_train_samples": 2048, "reconstruction_val_samples": 512,
    "reconstruction_test_samples": 512, "decoder_epochs": 3, "decoder_seeds": [20261017, 20261018, 20261019], "decoder_batch_size": 128,
    "decoder_lr": 0.001, "bootstrap_replicates": 1000, "warmup": 5, "benchmark_repeats": 20,
    "attribute_dataset": None, "attribute_license_reviewed": False, "attribute_stage_a_checkpoint": None, "attribute_protected_checkpoint": None, "attribute_data_root": "./data_celeba", "attribute_name": "Smiling", "solver": "z3", "solver_max_instances": 16, "solver_timeout_ms": 1000, "solver_rlimit": 100000,
}
REQUIRED_OUTPUTS = [
    "configuration.json", "correctness_tests.json", "candidate_recovery.json",
    "state_recovery.json", "reconstruction.json", "attribute_inference.json",
    "repeated_release.json", "utility_comparison.json", "efficiency.json",
    "statistical_summary.json", "experiment_status.json", "research_summary.md",
    "ieee_results_tables.tex",
]

def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")

def sha256_bytes(data): return hashlib.sha256(data).hexdigest()
def sha256_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def config_hash(cfg): return sha256_bytes(canonical_json(cfg))
def load_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def write_json_new(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(value,indent=2,sort_keys=True,default=str)+"\n"
    # Exclusive creation prevents accidental overwrite, including resume races.
    with path.open("x",encoding="utf-8",newline="\n") as f: f.write(payload)
    return sha256_file(path)
def make_output_dir(root="results_security_validation"):
    stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    base=Path(root); base.mkdir(parents=True,exist_ok=True)
    candidate=base/f"run_{stamp}"; suffix=1
    while candidate.exists():
        candidate=base/f"run_{stamp}_{suffix:02d}"; suffix+=1
    candidate.mkdir(parents=False,exist_ok=False)
    return candidate
def latest_output_dir(root="results_security_validation"):
    base=Path(root)
    dirs=sorted((p for p in base.glob("run_*") if p.is_dir() and (p/"run_state.json").is_file()),key=lambda p:p.stat().st_mtime,reverse=True) if base.exists() else []
    if not dirs: raise FileNotFoundError(f"No prior security-validation run exists under {base}")
    return dirs[0]
def environment_manifest():
    return {"created_at":datetime.now(timezone.utc).isoformat(),"python":sys.version,
        "platform":platform.platform(),"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),
        "cuda_version":torch.version.cuda,"device_name":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
def verify_resume_artifact(path, cfg_hash):
    path=Path(path)
    if not path.is_file(): return None
    try: value=load_json(path)
    except Exception as exc: raise RuntimeError(f"Existing artifact is not valid JSON; refusing overwrite: {path}: {exc}")
    if value.get("configuration_sha256") != cfg_hash:
        raise RuntimeError(f"Existing artifact configuration hash differs; refusing overwrite: {path}")
    if value.get("status") not in ("PASS","FAIL","BLOCKED","NOT_RUN"):
        raise RuntimeError(f"Existing artifact has no recognized status; refusing overwrite: {path}")
    return value
