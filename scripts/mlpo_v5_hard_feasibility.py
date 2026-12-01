"""Hard-constrained state-disjoint feasibility test from real state-group histograms."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix

def solve_feasibility(hist,target=5000,total_tolerance=250,class_tolerance=250,time_limit=300):
    h=np.asarray(hist,dtype=np.int64)
    if h.ndim!=2 or h.shape[1]!=10 or len(h)<2 or (h<0).any():raise ValueError("expected nonnegative Gx10 histograms")
    if target<=0 or total_tolerance<0 or class_tolerance<0 or time_limit<=0:raise ValueError("invalid parameters")
    lo=np.r_[np.full(10,max(0,target/10-class_tolerance)),max(1,target-total_tolerance)]
    hi=np.r_[np.full(10,target/10+class_tolerance),min(int(h.sum())-1,target+total_tolerance)]
    if (lo>hi).any():raise ValueError("inconsistent bounds")
    a=csr_matrix(np.vstack((h.T,h.sum(axis=1))))
    result=milp(np.zeros(len(h)),integrality=np.ones(len(h)),
        bounds=Bounds(np.zeros(len(h)),np.ones(len(h))),
        constraints=LinearConstraint(a,lo,hi),
        options={"time_limit":float(time_limit),"mip_rel_gap":0.0})
    if result.x is not None:
        selected=result.x>0.5;counts=h[selected].sum(axis=0);n=int(counts.sum())
        if not (lo[:-1]<=counts).all() or not (counts<=hi[:-1]).all() or not lo[-1]<=n<=hi[-1]:raise RuntimeError("invalid incumbent")
        status="FEASIBLE"
    elif result.status==2:
        selected=None;counts=None;n=None;status="PROVEN_INFEASIBLE"
    else:
        selected=None;counts=None;n=None;status="INCONCLUSIVE"
    return {"status":status,"solver_status":int(result.status),"solver_message":str(result.message),
        "validation_images":n,"validation_class_counts":counts.tolist() if counts is not None else None,
        "selected_group_indices":np.flatnonzero(selected).tolist() if selected is not None else None,
        "infeasibility_proven":bool(result.status==2)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True);p.add_argument("--output",required=True)
    p.add_argument("--target",type=int,default=5000)
    p.add_argument("--total-tolerance",type=int,default=250)
    p.add_argument("--class-tolerance",type=int,default=250)
    p.add_argument("--time-limit",type=float,default=300)
    args=p.parse_args();dst=Path(args.output)
    if dst.exists():raise FileExistsError(dst)
    m=json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    groups=m["group_histograms"]
    if len(groups)!=m["state_group_count"]:raise ValueError("group count mismatch")
    h=np.asarray([g["class_histogram"] for g in groups],dtype=np.int64)
    if h.sum()!=50000:raise ValueError("expected 50k real training images")
    report=solve_feasibility(h,args.target,args.total_tolerance,args.class_tolerance,args.time_limit)
    report.update({"source_sha256":m["source_sha256"],"official_test_accessed":False,
        "selected_state_sha256":[groups[i]["state_sha256"] for i in report["selected_group_indices"]] if report["selected_group_indices"] is not None else None})
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!="selected_state_sha256"},indent=2))
if __name__=="__main__":main()
