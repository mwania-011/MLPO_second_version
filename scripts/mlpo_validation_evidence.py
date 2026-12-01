"""Validation-only paired reconstruction effect; no checkpoint or test-tensor access."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SEEDS=(20261017,20261018,20261019)
CONDITIONS=("v4_public","v5_public")
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_errors(path,task,bundle_hash):
    doc=json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("task")!=list(task) or doc.get("bundle_sha256","").lower()!=bundle_hash.lower():
        raise ValueError(f"task or frozen bundle mismatch: {path}")
    if doc.get("official_test_accessed") is not False:
        raise ValueError(f"official-test isolation not attested: {path}")
    ids=np.asarray(doc.get("val_ids",[]),dtype=str)
    mse=np.asarray(doc.get("per_image_mse",[]),dtype=np.float64)
    if ids.shape!=(5000,) or mse.shape!=(5000,) or len(set(ids))!=5000:
        raise ValueError(f"expected 5000 distinct validation IDs and MSE values: {path}")
    if not all(x.startswith("cifar10_train:") for x in ids):
        raise ValueError("validation IDs must originate from training partition")
    if not np.isfinite(mse).all() or (mse<0).any() or (mse>1).any():
        raise ValueError("MSE must be finite in [0,1] for RGB targets and bounded predictions")
    return ids,mse

def paired_effect(ids_a,a,ids_b,b,*,seed=20261028,reps=5000):
    if not np.array_equal(ids_a,ids_b):
        raise ValueError("paired validation IDs must match exactly in order")
    delta=np.asarray(b)-np.asarray(a)
    rng=np.random.default_rng(seed)
    means=np.empty(reps)
    for i in range(0,reps,50):
        n=min(50,reps-i)
        means[i:i+n]=delta[rng.integers(0,len(delta),(n,len(delta)))].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975])
    return {"v4_mse":float(np.mean(a)),"v5_mse":float(np.mean(b)),
            "v5_minus_v4_mse":float(delta.mean()),"relative_change_percent":float(100*delta.mean()/np.mean(a)) if np.mean(a)>0 else None,
            "ci95":[float(lo),float(hi)],"n_paired_validation_images":len(delta),
            "bootstrap_replicates":reps,"bootstrap_seed":seed,
            "uncertainty_scope":"image-level conditional on fitted attacker seeds; not a seed-level CI",
            "direction":"positive means V5 is harder to reconstruct under this attacker"}

def analyze(film_dir,residual_dir,bundle_hash):
    rows={}
    for arch,root,stem in (("film",Path(film_dir),lambda c,s:f"{c}_paired_{s}"),
                           ("residual_mlp",Path(residual_dir),lambda c,s:f"residual_mlp_{c}_paired_{s}")):
        rows[arch]={}
        for seed in SEEDS:
            pair=[]
            for condition in CONDITIONS:
                p=root/(stem(condition,seed)+"_val_errors.json")
                pair.append(load_errors(p,(condition,"paired",seed),bundle_hash))
            rows[arch][str(seed)]=paired_effect(*pair[0],*pair[1],seed=seed)
        effects=[rows[arch][str(s)]["v5_minus_v4_mse"] for s in SEEDS]
        rows[arch]["seed_summary"]={"mean_of_seed_effects":float(np.mean(effects)),
            "sample_std_across_three_seeds":float(np.std(effects,ddof=1)),
            "seed_effects":effects,"note":"three seeds; descriptive only, not an independent-image CI"}
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/mlpo_final_evaluation.json")
    p.add_argument("--film-dir",default="results_phase2b_confirmatory_full")
    p.add_argument("--residual-dir",default="outputs/mlpo_final")
    p.add_argument("--output-dir",required=True)
    args=p.parse_args()
    cfg_path=Path(args.config)
    cfg=json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if cfg["official_test"]["status"]!="LOCKED" or cfg["conditions"]!=list(CONDITIONS) or cfg["seeds"]!=list(SEEDS):
        raise ValueError("locked protocol mismatch")
    out=Path(args.output_dir)
    if out.exists(): raise FileExistsError("unique output directory required")
    results=analyze(args.film_dir,args.residual_dir,cfg["bundle_sha256"])
    payload={"schema":"mlpo-validation-reconstruction-evidence-v1","status":"VALIDATION_ONLY",
             "official_test_accessed":False,"generated_at_utc":datetime.now(timezone.utc).isoformat(),
             "config_sha256":sha(cfg_path),"bundle_sha256_expected":cfg["bundle_sha256"],
             "input_dirs":{"film":str(Path(args.film_dir).resolve()),"residual":str(Path(args.residual_dir).resolve())},
             "results":results,"limitations":["No official-test claims","No formal DP guarantee",
             "Per-image CI conditions on fitted models; seeds are not independent image replications"]}
    out.mkdir(parents=True,exist_ok=False)
    (out/"validation_reconstruction_evidence.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"status":"VALIDATION_ONLY","output":str(out/"validation_reconstruction_evidence.json"),"results":results},indent=2))
if __name__=="__main__":main()
