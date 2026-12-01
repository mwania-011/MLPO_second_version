"""Phase 2 protocol gates: read-only validation, no implicit GPU execution."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

def validate_plan(plan: dict) -> dict:
    if plan.get("schema") != "mlpo-phase2-confirmatory-protocol-v1":
        raise ValueError("unexpected Phase 2 schema")
    if plan.get("status") != "NOT_APPROVED_NO_GPU_TRAINING":
        raise ValueError("GPU approval status must remain explicit")
    conditions, controls, seeds = plan["conditions"], plan["controls"], plan["seeds"]
    if conditions != ["v4_public","v5_public"] or controls != ["paired","shuffled"]:
        raise ValueError("conditions or controls changed")
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("require three unique paired attacker seeds")
    if plan["architecture"] != "fullres_film" or plan["batch_size"] != 128:
        raise ValueError("architecture or batch size changed")
    if not (1 <= plan["epochs_per_fit"] <= 20):
        raise ValueError("maximum 20 epochs per fit")
    expected = len(conditions)*len(controls)*len(seeds)
    if plan["total_fits"] != expected or plan["total_fit_epochs_max"] != expected*plan["epochs_per_fit"]:
        raise ValueError("budget arithmetic mismatch")
    if plan["validation_selection"] != "minimum validation MSE per fit; never select on test":
        raise ValueError("selection rule mismatch")
    if plan["test_policy"] != "no official test access during training or hyperparameter selection":
        raise ValueError("test leakage risk")
    if plan["formal_dp_claim"] is not False:
        raise ValueError("no DP claim authorized")
    return {"fits":expected,"max_fit_epochs":expected*plan["epochs_per_fit"],
            "seeds":seeds,"conditions":conditions,"controls":controls}

def select_utility_match(rows: list[dict], *, target_percent: float = 86.68,
                         tolerance_pp: float = 0.5) -> dict:
    """Select closest validation accuracy; never infer test accuracy or DP."""
    if not rows or not math.isfinite(target_percent) or tolerance_pp <= 0:
        raise ValueError("invalid calibration input")
    seen=set()
    for row in rows:
        strength=float(row["noise_std"])
        accuracy=float(row["validation_accuracy_percent"])
        if not (math.isfinite(strength) and strength >= 0 and math.isfinite(accuracy) and 0 <= accuracy <= 100):
            raise ValueError("invalid candidate")
        if strength in seen:
            raise ValueError("duplicate noise candidate")
        seen.add(strength)
    best=min(rows,key=lambda row:(abs(float(row["validation_accuracy_percent"])-target_percent),
                                  float(row["noise_std"])))
    gap=abs(float(best["validation_accuracy_percent"])-target_percent)
    return {"status":"MATCHED_VALIDATION_ONLY" if gap <= tolerance_pp else "UNMATCHED",
            "noise_std":float(best["noise_std"]),"validation_accuracy_percent":float(best["validation_accuracy_percent"]),
            "target_accuracy_percent":float(target_percent),"absolute_gap_pp":gap,
            "tolerance_pp":float(tolerance_pp),"official_test_used":False,
            "formal_dp_claim":False}

def paired_mean_bootstrap(v4, v5, *, seed: int = 20261027, replicates: int = 5000) -> dict:
    """Image-aligned paired bootstrap, conditional on frozen attacker selection."""
    import numpy as np
    a,b=np.asarray(v4,dtype=np.float64),np.asarray(v5,dtype=np.float64)
    if a.ndim != 1 or b.shape != a.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("finite, aligned per-image vectors required")
    if replicates < 100:
        raise ValueError("at least 100 replicates required")
    diff=b-a
    rng=np.random.default_rng(seed)
    means=[]
    for _ in range(0,replicates,32):
        n=min(32,replicates-len(means))
        idx=rng.integers(0,len(diff),size=(n,len(diff)))
        means.extend(diff[idx].mean(axis=1).tolist())
    lo,hi=np.quantile(means,[0.025,0.975])
    return {"n_images":len(diff),"mean_difference_v5_minus_v4":float(diff.mean()),
            "ci95":[float(lo),float(hi)],"bootstrap_replicates":replicates,
            "conditional_on_selected_attackers":True}

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> int:
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/phase2_confirmatory.json"))
    p.add_argument("--bundle",type=Path)
    p.add_argument("--preflight-only",action="store_true",required=True,
                   help="Never starts training or accesses official test observations")
    args=p.parse_args()
    plan=json.loads(args.config.read_text(encoding="utf-8"))
    result=validate_plan(plan)
    if args.bundle:
        digest=sha256(args.bundle)
        if digest != plan["bundle_sha256"]:
            raise ValueError("frozen R2 bundle hash mismatch")
        result["bundle_sha256_verified"]=digest
    result["gpu_training_started"]=False
    print(json.dumps(result,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
