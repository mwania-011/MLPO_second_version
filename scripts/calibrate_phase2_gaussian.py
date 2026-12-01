"""Validation-only Gaussian feature baseline using the frozen T2 Stage-C receiver.

This script does not evaluate the official test set, train, or mutate inputs.
The empirical Gaussian sweep does NOT carry a formal differential-privacy claim.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets,transforms

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mlpo_v5.verify_receiver_equivalence import _load_frozen_model
from mlpo_v5.checkpoint_utility_t2 import verify_config
from security_evaluation.observation_export_r2 import adapter_transform
from security_evaluation.phase2_protocol import sha256,select_utility_match
from security_evaluation.phase2b import atomic_json
from training.data import MEAN,STD

EXPECTED_CHECKPOINT="8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74"

def validation_indices(split:dict,n:int=50000)->list[int]:
    if not isinstance(split,dict) or "train_indices" not in split or "val_indices" not in split:
        raise ValueError("persisted train/validation split required")
    train=list(map(int,split["train_indices"]))
    val=list(map(int,split["val_indices"]))
    if not train or not val or len(train)!=len(set(train)) or len(val)!=len(set(val)):
        raise ValueError("duplicate or empty partition")
    if set(train)&set(val) or min(train+val)<0 or max(train+val)>=n:
        raise ValueError("overlapping or out-of-range split")
    if len(train)+len(val)!=n:
        raise ValueError("incomplete CIFAR-10 training partition")
    return val

def gaussian_logits(features:torch.Tensor,receiver,noise_stds:list[float],seed:int):
    """Frozen receiver on the same validation features and independent seeded noise."""
    if features.ndim!=2 or features.shape[1]!=64 or not torch.isfinite(features).all():
        raise ValueError("expected finite 64-dimensional T2 receiver inputs")
    rows=[]
    with torch.inference_mode():
        for i,sigma in enumerate(noise_stds):
            if not math.isfinite(sigma) or sigma<0:
                raise ValueError("noise standard deviation must be nonnegative and finite")
            rng=torch.Generator(device="cpu").manual_seed(seed+1009*i)
            noise=torch.randn(features.shape,generator=rng,dtype=features.dtype)
            noisy=features+sigma*noise
            logits=receiver(noisy.to(next(receiver.parameters()).device))
            rows.append(logits.detach().cpu())
    return rows

def calibrate(checkpoint:Path,data_root:Path,split_path:Path,output:Path,
              *,noise_stds:list[float],seed:int=20261027,batch_size:int=128,device:str="cpu"):
    if output.exists():
        raise FileExistsError(output)
    if sha256(checkpoint)!=EXPECTED_CHECKPOINT:
        raise ValueError("frozen Stage C checkpoint hash mismatch")
    if not noise_stds or len(noise_stds)!=len(set(noise_stds)):
        raise ValueError("nonempty unique Gaussian noise grid required")
    split_bytes=split_path.read_bytes()
    val=validation_indices(json.loads(split_bytes))
    model,cfg,_=_load_frozen_model(checkpoint,torch.device(device))
    verify_config(cfg,model)
    ds=datasets.CIFAR10(str(data_root),train=True,download=False,
        transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)]))
    if len(ds)!=50000:
        raise ValueError("expected CIFAR-10 training partition")
    loader=DataLoader(torch.utils.data.Subset(ds,val),batch_size=batch_size,shuffle=False)
    xs=[];ys=[]
    with torch.inference_mode():
        for images,labels in loader:
            raw=model.adapter(model.encoder(images.to(device)))
            hidden=adapter_transform(raw,bound=float(cfg["adapter_bound"]),
                                     temperature=float(cfg["adapter_tanh_temperature"]))
            # Fixed-seed evaluation noise is sampled independently per image, as in T2 utility.
            # The frozen operator supplies the actual receiver-input representation.
            xs.append(hidden.detach().cpu())
            ys.append(labels)
    # Gaussian baseline is applied to T2 feature vectors before the frozen receiver.
    # This is not a calibrated DP mechanism; the existing operator is intentionally
    # not included so the comparison remains explicitly labelled as a feature baseline.
    features=torch.cat(xs)
    labels=torch.cat(ys)
    logits=gaussian_logits(features,model.receiver,noise_stds,seed)
    rows=[{"noise_std":float(s),"validation_accuracy_percent":
           float((l.argmax(1)==labels).float().mean())*100}
          for s,l in zip(noise_stds,logits)]
    selected=select_utility_match(rows)
    if sha256(checkpoint)!=EXPECTED_CHECKPOINT or split_path.read_bytes()!=split_bytes:
        raise RuntimeError("frozen input changed during calibration")
    report={"schema":"mlpo-phase2b-gaussian-feature-validation-v1",
        "status":selected["status"],"selection":selected,"candidates":rows,
        "checkpoint_sha256":EXPECTED_CHECKPOINT,
        "split_sha256":__import__("hashlib").sha256(split_bytes).hexdigest(),
        "n_validation":len(val),"seed":seed,"noise_grid":noise_stds,
        "official_test_used":False,"training_performed":False,
        "formal_dp_claim":False,
        "baseline_domain":"post-T2 adapter features (not MLPO receiver inputs)",
        "limitations":["Not an observation-domain utility-matched MLPO baseline.",
                       "No formal differential privacy guarantee.",
                       "T2 test accuracy is a reference target, not measured validation accuracy."]}
    atomic_json(output,report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--split",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--noise-stds",type=float,nargs="+",default=[0,0.05,0.1,0.2,0.4,0.8])
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch-size",type=int,default=128)
    a=p.parse_args()
    print(json.dumps(calibrate(a.checkpoint,a.data_root,a.split,a.output,
        noise_stds=a.noise_stds,device=a.device,batch_size=a.batch_size),indent=2))
if __name__=="__main__":
    main()
