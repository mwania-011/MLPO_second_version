"""Metrics and uncertainty intervals for per-example attack outcomes."""
from __future__ import annotations
import math
import numpy as np

def bootstrap_mean_ci(values, seed=20261017, replicates=1000, alpha=.05):
    x=np.asarray(values,dtype=float); x=x[np.isfinite(x)]
    if len(x)==0: return {"estimate":None,"ci_low":None,"ci_high":None,"n":0,"method":"percentile bootstrap over independent examples"}
    rng=np.random.default_rng(seed); means=np.empty(replicates,dtype=float)
    for i in range(replicates): means[i]=rng.choice(x,size=len(x),replace=True).mean()
    lo,hi=np.quantile(means,[alpha/2,1-alpha/2])
    return {"estimate":float(x.mean()),"ci_low":float(lo),"ci_high":float(hi),"n":int(len(x)),"method":"percentile bootstrap over independent examples"}
def binary_metrics(y_true, y_score, threshold=.5):
    y=np.asarray(y_true).astype(int); s=np.asarray(y_score,dtype=float); p=(s>=threshold).astype(int)
    tp=int(((p==1)&(y==1)).sum()); tn=int(((p==0)&(y==0)).sum()); fp=int(((p==1)&(y==0)).sum()); fn=int(((p==0)&(y==1)).sum())
    recalls=[]
    for cls in (0,1):
        denom=int((y==cls).sum()); recalls.append(float(((p==cls)&(y==cls)).sum()/denom) if denom else None)
    out={"accuracy":float((p==y).mean()) if len(y) else None,"balanced_accuracy":float(np.mean(recalls)) if all(v is not None for v in recalls) else None,"confusion":{"tn":tn,"fp":fp,"fn":fn,"tp":tp}}
    try:
        from sklearn.metrics import roc_auc_score
        out["auroc"]=float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None
    except Exception: out["auroc"]=None
    return out
def image_metrics(reference, reconstruction):
    """Inputs are NCHW floats in [0,1]. SSIM uses an 11x11 Gaussian window (sigma 1.5)."""
    import torch
    import torch.nn.functional as F
    x=reference.detach().float().clamp(0,1); y=reconstruction.detach().float().clamp(0,1)
    mse=((x-y)**2).flatten(1).mean(1)
    psnr=10*torch.log10(1.0/mse.clamp_min(1e-12))
    coords=torch.arange(11,device=x.device,dtype=x.dtype)-5
    one=torch.exp(-(coords**2)/(2*1.5**2)); one=one/one.sum()
    kernel=(one[:,None]*one[None,:]).reshape(1,1,11,11)
    channels=x.shape[1]; kernel=kernel.expand(channels,1,11,11).contiguous()
    xp=F.pad(x,(5,5,5,5),mode="reflect"); yp=F.pad(y,(5,5,5,5),mode="reflect")
    mux=F.conv2d(xp,kernel,groups=channels); muy=F.conv2d(yp,kernel,groups=channels)
    ex2=F.conv2d(F.pad(x.square(),(5,5,5,5),mode="reflect"),kernel,groups=channels)
    ey2=F.conv2d(F.pad(y.square(),(5,5,5,5),mode="reflect"),kernel,groups=channels)
    exy=F.conv2d(F.pad(x*y,(5,5,5,5),mode="reflect"),kernel,groups=channels)
    vx=(ex2-mux.square()).clamp_min(0); vy=(ey2-muy.square()).clamp_min(0); cov=exy-mux*muy
    c1=.01**2; c2=.03**2
    ssim_map=((2*mux*muy+c1)*(2*cov+c2))/((mux.square()+muy.square()+c1)*(vx+vy+c2)).clamp_min(1e-12)
    # Retain the old globally averaged proxy as a separately named diagnostic for compatibility.
    dims=(-2,-1); mx=x.mean(dims,keepdim=True); my=y.mean(dims,keepdim=True)
    vxg=((x-mx)**2).mean(dims,keepdim=True); vyg=((y-my)**2).mean(dims,keepdim=True)
    covg=((x-mx)*(y-my)).mean(dims,keepdim=True)
    global_ssim=((2*mx*my+c1)*(2*covg+c2))/((mx.square()+my.square()+c1)*(vxg+vyg+c2)).clamp_min(1e-12)
    return {"mse":mse.cpu().numpy(),"psnr":psnr.cpu().numpy(),
        "ssim":ssim_map.flatten(1).mean(1).cpu().numpy(),
        "ssim_global_approx":global_ssim.flatten(1).mean(1).cpu().numpy()}
def summary_ci(values, seed=20261017, replicates=1000):
    arr=np.asarray(values,dtype=float)
    if not len(arr): return {"mean":None,"std":None,"ci":bootstrap_mean_ci([],seed,replicates)}
    return {"mean":float(arr.mean()),"std":float(arr.std(ddof=1)) if len(arr)>1 else 0.0,"ci":bootstrap_mean_ci(arr,seed,replicates)}
