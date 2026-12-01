"""MLPO R2 attacker-only reconstruction benchmark primitives.

The caller must supply observations exported by an audited, checkpoint-compatible
pipeline. This module never trains or mutates the target classifier/checkpoint.
"""
from __future__ import annotations
import json, random
from pathlib import Path
from typing import Mapping
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

CHANNELS = ("unprotected", "v4_public", "v5_public", "v5_compromised", "receiver_logits")

class MLPDecoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim,512),nn.ReLU(),nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,3072),nn.Sigmoid())
    def forward(self,x): return self.net(x).reshape(-1,3,32,32)

class ConvDecoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc=nn.Sequential(nn.Linear(input_dim,256*4*4),nn.ReLU())
        self.net=nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1),nn.BatchNorm2d(128),nn.ReLU(),
          nn.ConvTranspose2d(128,64,4,2,1),nn.BatchNorm2d(64),nn.ReLU(),
          nn.ConvTranspose2d(64,32,4,2,1),nn.BatchNorm2d(32),nn.ReLU(),
          nn.Conv2d(32,3,3,padding=1),nn.Sigmoid())
    def forward(self,x): return self.net(self.fc(x).reshape(-1,256,4,4))

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def validate_bundle(bundle: dict, name: str):
    required={f"{s}_{k}" for s in ("train","val","test") for k in ("obs","images","ids")}
    missing=required-set(bundle)
    if missing: raise ValueError(f"{name}: missing keys {sorted(missing)}")
    for split in ("train","val","test"):
        obs=torch.as_tensor(bundle[f"{split}_obs"]); img=torch.as_tensor(bundle[f"{split}_images"]); ids=np.asarray(bundle[f"{split}_ids"])
        if obs.ndim!=2: raise ValueError(f"{name}.{split}_obs must be [N,D]")
        if img.ndim!=4 or tuple(img.shape[1:])!=(3,32,32): raise ValueError(f"{name}.{split}_images must be [N,3,32,32]")
        if len(obs)!=len(img) or len(ids)!=len(img): raise ValueError(f"{name}.{split}: observation/image/ID length mismatch")
        if len(np.unique(ids))!=len(ids): raise ValueError(f"{name}.{split}: duplicate image IDs")
        if not torch.isfinite(obs.float()).all(): raise ValueError(f"{name}.{split}: non-finite observation")
        if not torch.isfinite(img.float()).all() or img.min()<0 or img.max()>1: raise ValueError(f"{name}.{split}: raw RGB targets must be finite in [0,1]")
    id_sets=[set(np.asarray(bundle[f"{s}_ids"]).tolist()) for s in ("train","val","test")]
    if any(id_sets[i]&id_sets[j] for i,j in ((0,1),(0,2),(1,2))): raise ValueError(f"{name}: train/validation/test IDs overlap")

def image_metrics(reference: torch.Tensor, prediction: torch.Tensor) -> dict:
    """Per-image MSE, PSNR, Gaussian-window SSIM (11x11, sigma=1.5), RGB NCHW [0,1]."""
    x=reference.detach().float(); y=prediction.detach().float()
    if x.shape!=y.shape or x.ndim!=4 or tuple(x.shape[1:])!=(3,32,32): raise ValueError("metric tensors must have matching [N,3,32,32] shapes")
    x=x.clamp(0,1); y=y.clamp(0,1); mse=(x-y).square().flatten(1).mean(1)
    psnr=10*torch.log10(1.0/mse.clamp_min(1e-12))
    c=torch.arange(11,device=x.device,dtype=x.dtype)-5; g=torch.exp(-c.square()/(2*1.5**2)); g=g/g.sum()
    kernel=(g[:,None]*g[None,:]).reshape(1,1,11,11).expand(3,1,11,11).contiguous()
    def filt(t): return F.conv2d(F.pad(t,(5,5,5,5),mode="reflect"),kernel,groups=3)
    mx,my=filt(x),filt(y); vx=(filt(x*x)-mx*mx).clamp_min(0); vy=(filt(y*y)-my*my).clamp_min(0); cov=filt(x*y)-mx*my
    ssim=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2)).clamp_min(1e-12)
    return {"mse":mse.cpu().numpy(),"psnr_db":psnr.cpu().numpy(),"ssim":ssim.flatten(1).mean(1).cpu().numpy()}

def bootstrap_ci(values, seed=20261017, reps=2000, alpha=.05):
    x=np.asarray(values,dtype=float); x=x[np.isfinite(x)]
    if not len(x): return {"mean":None,"ci_low":None,"ci_high":None,"n_images":0}
    if reps<1: raise ValueError("reps must be >= 1")
    rng=np.random.default_rng(seed); means=np.empty(reps)
    for i in range(reps): means[i]=rng.choice(x,size=len(x),replace=True).mean()
    lo,hi=np.quantile(means,[alpha/2,1-alpha/2])
    return {"mean":float(x.mean()),"ci_low":float(lo),"ci_high":float(hi),"n_images":int(len(x)),"method":"percentile bootstrap; image is resampling unit"}

def train_decoder(kind, train_x, train_y, val_x, val_y, device, seed, epochs=20, batch_size=128, lr=1e-3):
    seed_everything(seed); cls={"mlp":MLPDecoder,"conv":ConvDecoder}.get(kind)
    if cls is None: raise ValueError("kind must be mlp or conv")
    model=cls(train_x.shape[1]).to(device); opt=torch.optim.Adam(model.parameters(),lr=lr)
    loader=DataLoader(TensorDataset(train_x.float(),train_y.float()),batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    best=float("inf"); best_state=None; history=[]
    for epoch in range(epochs):
        model.train(); losses=[]
        for a,b in loader:
            a,b=a.to(device),b.to(device); opt.zero_grad(set_to_none=True); loss=F.mse_loss(model(a),b); loss.backward(); opt.step(); losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad(): val=float(F.mse_loss(model(val_x.to(device).float()),val_y.to(device).float()).cpu())
        history.append({"epoch":epoch+1,"train_mse":float(np.mean(losses)),"val_mse":val})
        if val<best: best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is None: raise RuntimeError("decoder selection failed")
    model.load_state_dict(best_state); model.eval()
    return model,{"architecture":kind,"seed":int(seed),"epochs":epochs,"batch_size":batch_size,"lr":lr,"best_val_mse":best,"history":history}

def prior_baselines(train_images, train_labels=None, test_labels=None):
    """Simple pixel-mean baselines; not learned/generative image priors."""
    global_mean=train_images.float().mean(0)
    out={"image_prior_pixel_mean":global_mean}
    if train_labels is not None and test_labels is not None:
        labels=torch.as_tensor(train_labels).long(); means={}
        for cls in labels.unique().tolist(): means[int(cls)]=train_images[labels==cls].float().mean(0)
        out["class_conditional_pixel_mean_prior_ADDITIONAL"]=torch.stack([means.get(int(y),global_mean) for y in torch.as_tensor(test_labels).tolist()])
    return out

def run_r2(channels: Mapping[str,dict], output_dir, *, seeds=(20261017,20261018,20261019,20261020,20261021), epochs=20, batch_size=128, lr=1e-3, device="cuda", bootstrap_replicates=2000, lpips=True):
    """Run attacker-only GPU experiment on audited, aligned observation bundles."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available(): raise RuntimeError("R2 experiment requires an available CUDA device; refusing CPU fallback")
    if set(channels)!=set(CHANNELS): raise ValueError(f"channels must be exactly {list(CHANNELS)}")
    if len(set(seeds))<5: raise ValueError("R2 confirmatory run requires at least five distinct attacker seeds")
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=False)
    for name,b in channels.items(): validate_bundle(b,name)
    reference=channels["unprotected"]
    for name,b in channels.items():
        for split in ("train","val","test"):
            if not np.array_equal(np.asarray(b[f"{split}_ids"]),np.asarray(reference[f"{split}_ids"])): raise ValueError(f"{name}: {split} IDs differ from unprotected channel")
            if not torch.equal(torch.as_tensor(b[f"{split}_images"]),torch.as_tensor(reference[f"{split}_images"])): raise ValueError(f"{name}: target images differ from unprotected channel")
    train_images=torch.as_tensor(reference["train_images"]).float(); val_images=torch.as_tensor(reference["val_images"]).float(); test_images=torch.as_tensor(reference["test_images"]).float()
    priors=prior_baselines(train_images,reference.get("train_labels"),reference.get("test_labels"))
    result={"schema":"mlpo-reconstruction-r2-v1","status":"RUNNING","config":{"seeds":list(seeds),"epochs":epochs,"batch_size":batch_size,"lr":lr,"device":device,"target_classifier_training":False,"output_overwrite":False,"normalization":"model inputs must be generated by repository transform; metric targets raw RGB [0,1]","checkpoint_hashes":{}},"conditions":{}}
    preds_by_key={}
    for name,b in channels.items():
        result["conditions"][name]={"attacks":{}}
        for kind in ("mlp","conv"):
            tx=torch.as_tensor(b["train_obs"]).float(); vx=torch.as_tensor(b["val_obs"]).float(); ex=torch.as_tensor(b["test_obs"]).float()
            runs=[]; preds=[]
            for seed in seeds:
                model,meta=train_decoder(kind,tx,train_images,vx,val_images,device,int(seed),epochs,batch_size,lr)
                with torch.no_grad(): pred=model(ex.to(device)).cpu().clamp(0,1)
                met=image_metrics(test_images,pred)
                meta["test_metrics"]={k:bootstrap_ci(v,int(seed)+i,bootstrap_replicates) for i,(k,v) in enumerate(met.items())}
                meta["per_image_metrics"]={k:v.tolist() for k,v in met.items()}
                runs.append(meta); preds.append(pred)
            chosen=int(np.argmin([r["best_val_mse"] for r in runs])); preds_by_key[f"{name}_{kind}"]=preds[chosen]
            result["conditions"][name]["attacks"][kind]={"runs":runs,"selected_seed":runs[chosen]["seed"],"selection":"lowest validation MSE; test images never select attacker","across_seed_summary":{m:{"mean":float(np.mean([r["test_metrics"][m]["mean"] for r in runs])),"std":float(np.std([r["test_metrics"][m]["mean"] for r in runs],ddof=1))} for m in ("mse","psnr_db","ssim")}}
    prior_preds={}
    for name,pred in priors.items():
        pp=pred.unsqueeze(0).expand(len(test_images),-1,-1,-1).clone() if pred.ndim==3 else pred
        if name.startswith("class_conditional"): pp=pred
        prior_preds[name]=pp
        met=image_metrics(test_images,pp)
        result["conditions"].setdefault("image_prior",{"attacks":{}})["attacks"][name]={"description":"Pixel-mean baseline, not a learned generative prior","per_image_metrics":{k:v.tolist() for k,v in met.items()},"metrics":{k:bootstrap_ci(v,20261017+i,bootstrap_replicates) for i,(k,v) in enumerate(met.items())}}
    try:
        if lpips:
            import lpips as lpips_pkg
            metric=lpips_pkg.LPIPS(net="alex").to(device).eval()
            with torch.no_grad():
                for key,pred in preds_by_key.items():
                    vals=[]
                    for start in range(0,len(test_images),32):
                        vals.extend(metric(test_images[start:start+32].to(device)*2-1,pred[start:start+32].to(device)*2-1).flatten(1).mean(1).cpu().tolist())
                    cond,kind=key.rsplit("_",1); result["conditions"][cond]["attacks"][kind]["lpips_alex"]=bootstrap_ci(vals,20261017,bootstrap_replicates)
            result["lpips"]={"status":"PASS","backbone":"AlexNet pretrained","input_range":"[-1,1]"}
    except Exception as exc: result["lpips"]={"status":"BLOCKED","reason":f"{type(exc).__name__}: {exc}"}
    paired={}
    for name in CHANNELS[1:]:
        for kind in ("mlp","conv"):
            base=image_metrics(test_images,preds_by_key[f"unprotected_{kind}"]); cur=image_metrics(test_images,preds_by_key[f"{name}_{kind}"])
            paired[f"{name}_minus_unprotected_{kind}"]={m:bootstrap_ci(cur[m]-base[m],20261017+i,bootstrap_replicates) for i,m in enumerate(("mse","psnr_db","ssim"))}
    result["paired_protected_minus_unprotected"]=paired
    result["image_count_test"]=len(test_images)
    import matplotlib.pyplot as plt
    k=min(8,len(test_images)); rows=[("Original",test_images[:k])]+[(c,preds_by_key[f"{c}_mlp"][:k]) for c in CHANNELS]+[("Image prior",prior_preds["image_prior_pixel_mean"][:k])]
    fig,axes=plt.subplots(len(rows),k,figsize=(1.7*k,1.7*len(rows)),squeeze=False)
    for ri,(label,imgs) in enumerate(rows):
        for ci,img in enumerate(imgs):
            axes[ri,ci].imshow(img.permute(1,2,0).clamp(0,1).cpu().numpy()); axes[ri,ci].axis("off")
            if ci==0: axes[ri,ci].set_ylabel(label,rotation=0,labelpad=55,va="center")
    fig.tight_layout(); fig.savefig(out/"reconstruction_grid.png",dpi=200,bbox_inches="tight"); plt.close(fig)
    result["visual_grid"]={"status":"PASS","selection":"first eight stable test IDs"}
    np.savez_compressed(out/"per_image_metrics.npz",**{f"{c}__{a}__{m}":np.asarray(vals) for c,v in result["conditions"].items() for a,d in v.get("attacks",{}).items() for m,vals in d.get("per_image_metrics",{}).items()})
    result["status"]="PASS"
    with (out/"results.json").open("x",encoding="utf-8") as f: json.dump(result,f,indent=2)
    return result
