"""GPU-only R2 runner for an audited observation bundle.

The bundle must be produced by a reviewed exporter. This runner deliberately does not
invent V5 mask semantics or infer channel meaning from tensor shapes.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch
from security_evaluation.reconstruction_r2 import CHANNELS, run_r2

EXPECTED_OPERATOR={"q":17,"gamma":4,"sigma":1.0,"noise_bound":2,"matrix_seed":71017,"adapter_temperature":2.0,"adapter_bound":1.0}
REQUIRED_PROVENANCE={"stage_a_checkpoint_sha256","protected_checkpoint_sha256","operator","adapter_transform","model_input_normalization","metric_target_range","noise_policy","source_revision","channel_semantics"}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",required=True,help="audited torch bundle containing channels and provenance")
    p.add_argument("--config",default="configs/reconstruction_r2.json")
    p.add_argument("--output-dir",required=True,help="new, nonexistent output directory")
    p.add_argument("--stage-a-checkpoint",required=True)
    p.add_argument("--protected-checkpoint",required=True)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("BLOCKED: CUDA is unavailable; R2 execution never falls back to CPU.")
    device="cuda"
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("device")!="cuda" or cfg.get("target_classifier_training") is not False or cfg.get("checkpoint_mutation") is not False:
        raise SystemExit("BLOCKED: config violates the frozen-target GPU-only policy.")
    bundle_path=Path(args.bundle)
    bundle=torch.load(bundle_path,map_location="cpu",weights_only=False)
    if not isinstance(bundle,dict) or not isinstance(bundle.get("channels"),dict) or not isinstance(bundle.get("provenance"),dict):
        raise SystemExit("BLOCKED: bundle must contain 'channels' and 'provenance' mappings.")
    meta=bundle["provenance"]
    missing=REQUIRED_PROVENANCE-set(meta)
    if missing: raise SystemExit(f"BLOCKED: missing observation provenance fields: {sorted(missing)}")
    if set(bundle["channels"])!=set(CHANNELS): raise SystemExit(f"BLOCKED: channels must be exactly {list(CHANNELS)}")
    actual={"stage_a_checkpoint_sha256":sha256(args.stage_a_checkpoint),"protected_checkpoint_sha256":sha256(args.protected_checkpoint)}
    for key,digest in actual.items():
        if meta.get(key)!=digest: raise SystemExit(f"BLOCKED: {key} does not match the supplied checkpoint file.")
    if meta.get("operator")!=EXPECTED_OPERATOR: raise SystemExit("BLOCKED: operator/adapter configuration differs from the frozen R2 specification.")
    if meta.get("metric_target_range")!="raw_rgb_[0,1]": raise SystemExit("BLOCKED: metric targets must be raw RGB [0,1], not normalized model inputs.")
    if meta.get("adapter_transform")!="h = b*tanh(h/(b*T)); b=1.0; T=2.0": raise SystemExit("BLOCKED: adapter temperature/bound transformation is not explicitly verified.")
    semantics=meta.get("channel_semantics",{})
    if set(semantics)!=set(CHANNELS) or any(not isinstance(semantics.get(k),str) or not semantics[k].strip() for k in CHANNELS):
        raise SystemExit("BLOCKED: all five observation channel semantics must be documented.")
    out=Path(args.output_dir)
    result=run_r2(bundle["channels"],out,seeds=tuple(cfg["attacker_seeds"]),epochs=int(cfg["epochs"]),
      batch_size=int(cfg["batch_size"]),lr=float(cfg["learning_rate"]),device=device,
      bootstrap_replicates=int(cfg["bootstrap_replicates"]),lpips=bool(cfg.get("lpips",True)))
    (out/"configuration.json").write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
    manifest={"status":result["status"],"bundle_sha256":sha256(bundle_path),**actual,
      "operator":meta["operator"],"adapter_transform":meta["adapter_transform"],
      "model_input_normalization":meta["model_input_normalization"],"metric_target_range":meta["metric_target_range"],
      "noise_policy":meta["noise_policy"],"source_revision":meta["source_revision"],
      "channel_semantics":semantics,"device_name":torch.cuda.get_device_name(0),
      "torch_version":torch.__version__,"cuda_version":torch.version.cuda}
    (out/"provenance.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":result["status"],"output_dir":str(out.resolve()),"device":manifest["device_name"]},indent=2))

if __name__=="__main__": main()
