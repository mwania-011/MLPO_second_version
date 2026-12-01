"""Read-only Windows MLPO environment and artifact preflight; never downloads data."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def inspect(config,bundle,film_dir,output_dir,require_cuda=False,min_free_gb=4.0):
    report={"schema":"mlpo-windows-preflight-v1","python":sys.version.split()[0],
            "executable":sys.executable,"platform":platform.platform(),"checks":{},
            "packages":{},"gpu":{},"status":"BLOCKED"}
    for name in ("torch","torchvision","numpy","pandas","pytest"):
        try: report["packages"][name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:report["packages"][name]="MISSING"
    try:
        import torch
        report["gpu"]["cuda_available"]=bool(torch.cuda.is_available())
        report["gpu"]["torch_cuda_version"]=torch.version.cuda
        if torch.cuda.is_available():
            report["gpu"]["device_name"]=torch.cuda.get_device_name(0)
            props=torch.cuda.get_device_properties(0)
            report["gpu"]["total_vram_gb"]=round(props.total_memory/1024**3,2)
            free,total=torch.cuda.mem_get_info(0)
            report["gpu"]["free_vram_gb"]=round(free/1024**3,2)
            report["checks"]["gpu_memory_budget"]=free>=min_free_gb*1024**3
        else: report["checks"]["gpu_memory_budget"]=not require_cuda
        report["checks"]["cuda_required"]=not require_cuda or torch.cuda.is_available()
    except Exception as exc:
        report["gpu"]["error"]=type(exc).__name__+": "+str(exc)
        report["checks"]["cuda_required"]=not require_cuda
        report["checks"]["gpu_memory_budget"]=not require_cuda
    config=Path(config);bundle=Path(bundle);film_dir=Path(film_dir);output_dir=Path(output_dir)
    report["checks"]["config_exists"]=config.is_file()
    report["checks"]["bundle_exists"]=bundle.is_file()
    report["checks"]["film_directory_exists"]=film_dir.is_dir()
    if config.is_file():
        try:
            plan=json.loads(config.read_text(encoding="utf-8-sig"))
            report["checks"]["official_test_locked"]=plan.get("official_test",{}).get("status")=="LOCKED"
            report["checks"]["plan_schema"]=plan.get("schema")=="mlpo-final-evaluation-plan-v1"
            if bundle.is_file():
                actual=file_hash(bundle)
                report["bundle_sha256"]=actual
                report["checks"]["bundle_hash_matches"]=actual==plan.get("bundle_sha256")
            else: report["checks"]["bundle_hash_matches"]=False
        except (OSError,ValueError) as exc:
            report["config_error"]=str(exc)
            report["checks"]["plan_schema"]=False
    try:
        output_dir.mkdir(parents=True,exist_ok=True)
        probe=output_dir/(".mlpo_preflight_"+str(os.getpid()))
        with probe.open("x",encoding="utf-8") as f:f.write("probe")
        probe.unlink()
        report["checks"]["output_writable"]=True
        free=shutil.disk_usage(output_dir).free
        report["disk_free_gb"]=round(free/1024**3,2)
        report["checks"]["disk_free_minimum"]=free>=2*1024**3
    except (OSError,FileExistsError) as exc:
        report["checks"]["output_writable"]=False
        report["output_error"]=str(exc)
    report["status"]="PASS" if all(report["checks"].values()) else "BLOCKED"
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/mlpo_final_evaluation.json")
    p.add_argument("--bundle",default="results_r2_observations/observations_20261026_203551.pt")
    p.add_argument("--film-dir",default="results_phase2b_confirmatory_full")
    p.add_argument("--output-dir",default="outputs/mlpo_final")
    p.add_argument("--require-cuda",action="store_true")
    p.add_argument("--min-free-gb",type=float,default=4.0)
    a=p.parse_args()
    result=inspect(a.config,a.bundle,a.film_dir,a.output_dir,a.require_cuda,a.min_free_gb)
    print(json.dumps(result,indent=2,sort_keys=True))
    return 0 if result["status"]=="PASS" else 2
if __name__=="__main__":sys.exit(main())
