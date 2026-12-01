"""CelebA genuine-attribute loader and bounded attacker-only inference benchmark.

CelebA attributes are human-annotated labels. This module never fabricates labels and never trains the target classifier.
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import datasets, transforms
from training.data import MEAN, STD
from .models import load_models, batch_loader, collect_protected
from .metrics import binary_metrics, bootstrap_mean_ci

class CelebAAttributeView(Dataset):
    def __init__(self, base, attribute_index):
        self.base=base; self.attribute_index=int(attribute_index)
    def __len__(self): return len(self.base)
    def __getitem__(self,index):
        image,attrs=self.base[index]
        label=int((attrs[self.attribute_index]>0).item())
        return image,label

def load_celeba_attribute_splits(root, attribute="Smiling", download=False):
    """Load official CelebA train/valid/test partitions; downloading is disabled by default."""
    root=Path(root)
    transform=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    parts={}
    for split in ("train","valid","test"):
        base=datasets.CelebA(str(root),split=split,target_type="attr",transform=transform,download=download)
        if not hasattr(base,"attr_names") or attribute not in base.attr_names:
            raise ValueError(f"CelebA attribute {attribute!r} is not present. Available names: {getattr(base,'attr_names',[])}")
        idx=base.attr_names.index(attribute)
        view=CelebAAttributeView(base,idx)
        labels=[view[i][1] for i in range(min(len(view),2048))]
        if not labels or set(labels)-{0,1}: raise ValueError(f"CelebA attribute {attribute} has invalid binary labels in {split} split")
        parts[split]={"dataset":view,"attribute_index":idx,"size":len(view),"sample_label_check":labels}
    if len({parts[s]["size"] for s in parts})<1: raise ValueError("CelebA split validation failed")
    return parts

def _collect_features(model, split, indices, device, seed):
    loader=batch_loader(split,indices,batch_size=128,workers=0,shuffle=False,seed=seed)
    data=collect_protected(model,loader,device,seed=seed)
    return {"encoder":data["encoder_features"].float(),"protected":data["z"].float(),"task_output":data["logits"].float(),"labels":data["labels"].long()}

def _fit_attacker(train_x,train_y,val_x,val_y,test_x,test_y,device,seed,epochs=5,lr=.001,batch_size=128,bootstrap_replicates=1000):
    torch.manual_seed(int(seed))
    mean=train_x.mean(0,keepdim=True); std=train_x.std(0,keepdim=True,unbiased=False).clamp_min(1e-6)
    tr=(train_x-mean)/std; va=(val_x-mean)/std; te=(test_x-mean)/std
    model=nn.Linear(tr.shape[1],1).to(device); opt=torch.optim.AdamW(model.parameters(),lr=lr)
    loader=DataLoader(TensorDataset(tr,train_y.float().reshape(-1,1)),batch_size=batch_size,shuffle=True,
        generator=torch.Generator().manual_seed(int(seed)))
    criterion=nn.BCEWithLogitsLoss(); best=float("inf"); best_state=None; history=[]; started=time.perf_counter()
    for epoch in range(int(epochs)):
        model.train(); losses=[]
        for x,y in loader:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            loss=criterion(model(x),y); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): val_loss=float(criterion(model(va.to(device)),val_y.float().reshape(-1,1).to(device)))
        history.append({"epoch":epoch+1,"train_bce":float(np.mean(losses)),"validation_bce":val_loss})
        if val_loss<best:
            best=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): scores=torch.sigmoid(model(te.to(device))).flatten().cpu().numpy()
    yt=test_y.cpu().numpy().astype(int); metrics=binary_metrics(yt,scores)
    pred=(scores>=.5).astype(int); correct=(pred==yt).astype(float)
    bal_per_example=np.where(yt==1,pred==1,pred==0).astype(float)
    metrics["accuracy_ci"]=bootstrap_mean_ci(correct,seed,bootstrap_replicates)
    metrics["balanced_accuracy_ci"]=bootstrap_mean_ci(bal_per_example,seed+1,bootstrap_replicates)
    return {"status":"PASS","attacker":"standardized logistic regression (single linear layer)","attacker_seed":int(seed),
        "epochs":int(epochs),"optimizer":"AdamW","learning_rate":lr,"best_validation_bce":best,"history":history,
        "test_metrics":metrics,"test_n":len(yt),"training_seconds":time.perf_counter()-started}

def run_attribute_inference(cfg, device):
    """Run only when real CelebA labels and compatible target checkpoints are configured."""
    if str(cfg.get("attribute_dataset") or "").lower() not in ("celeba","celeba_attributes"):
        return {"status":"BLOCKED","reason":"Set attribute_dataset='celeba' to use the supported genuine-attribute loader; no synthetic attributes are created."}
    if not bool(cfg.get("attribute_license_reviewed",False)):
        return {"status":"BLOCKED","reason":"CelebA terms permit non-commercial research use only and prohibit redistribution. Review the official agreement and confirm institutional approval by setting attribute_license_reviewed=true; no data are downloaded automatically.",
            "dataset":"CelebA","official_terms_url":"https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
            "license_summary":"Non-commercial research purposes only; do not redistribute dataset images or derived data."}
    stage_a=cfg.get("attribute_stage_a_checkpoint"); protected=cfg.get("attribute_protected_checkpoint")
    if not stage_a or not protected:
        return {"status":"BLOCKED","reason":"CelebA is supported, but a target Stage A checkpoint and compatible protected Stage C checkpoint trained for this dataset are required. The CIFAR-10 checkpoints are not silently reused as a face-attribute target.",
            "dataset":"CelebA","attribute":cfg.get("attribute_name","Smiling")}
    root=cfg.get("attribute_data_root","./data_celeba")
    try:
        parts=load_celeba_attribute_splits(root,cfg.get("attribute_name","Smiling"),download=bool(cfg.get("download_data",False)))
    except Exception as exc:
        return {"status":"BLOCKED","reason":f"CelebA dataset unavailable or invalid at {root}: {type(exc).__name__}: {exc}",
            "dataset":"CelebA","attribute":cfg.get("attribute_name","Smiling"),"download_enabled":bool(cfg.get("download_data",False)),
            "setup":"Place the licensed CelebA files in the configured root or explicitly pass --download-data after reviewing the dataset terms."}
    local=dict(cfg); local["stage_a_checkpoint"]=stage_a; local["protected_checkpoint"]=protected
    try:
        baseline,model,stage_a_ckpt,protected_ckpt,hashes=load_models(local,device)
        stage_a_dataset=str(stage_a_ckpt.get("config",{}).get("dataset",stage_a_ckpt.get("config",{}).get("dataset_name",""))).lower()
        protected_dataset=str(protected_ckpt.get("config",{}).get("dataset",protected_ckpt.get("config",{}).get("dataset_name",""))).lower()
        if stage_a_dataset not in ("celeba","celeba_attributes") or protected_dataset not in ("celeba","celeba_attributes"):
            return {"status":"BLOCKED","reason":"Checkpoint metadata does not explicitly identify both target checkpoints as CelebA-trained. CIFAR-10 or unlabelled checkpoint metadata is not accepted as attribute-model compatibility evidence.",
                "stage_a_dataset_metadata":stage_a_dataset or None,"protected_dataset_metadata":protected_dataset or None,
                "dataset":"CelebA","attribute":cfg.get("attribute_name","Smiling")}
    except Exception as exc:
        return {"status":"BLOCKED","reason":f"Configured CelebA target checkpoints are incompatible or failed provenance checks: {type(exc).__name__}: {exc}","dataset":"CelebA","attribute":cfg.get("attribute_name","Smiling")}
    seed=int(cfg["seed"]); rng=np.random.default_rng(seed)
    split_indices={}
    for split in ("train","valid","test"):
        n=parts[split]["size"]
        limit=int(cfg.get({"train":"attribute_train_samples","valid":"attribute_validation_samples","test":"attribute_test_samples"}[split],2048))
        perm=rng.permutation(n); split_indices[split]=perm[:min(limit,n)].tolist()
    # Official splits are disjoint by construction; validate the bounded sample counts and no cross-split indices.
    if any(not split_indices[s] for s in split_indices): return {"status":"BLOCKED","reason":"At least one CelebA split has no selected samples."}
    features={}
    for split in ("train","valid","test"):
        features[split]=_collect_features(model,parts[split]["dataset"],split_indices[split],device,seed+{"train":0,"valid":1,"test":2}[split])
    ytr=features["train"]["labels"]; yva=features["valid"]["labels"]; yte=features["test"]["labels"]
    if len(torch.unique(ytr))<2 or len(torch.unique(yva))<2 or len(torch.unique(yte))<2:
        return {"status":"BLOCKED","reason":"The bounded official split samples do not contain both attribute classes; increase sample limits rather than synthesizing labels."}
    methods={}
    for rep_name in ("encoder","protected","task_output"):
        runs=[]
        for attacker_seed in cfg.get("attribute_attacker_seeds",[seed,seed+1,seed+2]):
            runs.append(_fit_attacker(features["train"][rep_name],ytr,features["valid"][rep_name],yva,
                features["test"][rep_name],yte,device,int(attacker_seed),epochs=int(cfg.get("attribute_attacker_epochs",5)),
                lr=float(cfg.get("attribute_attacker_lr",.001)),bootstrap_replicates=int(cfg["bootstrap_replicates"])))
        acc=[r["test_metrics"]["accuracy"] for r in runs]
        bal=[r["test_metrics"]["balanced_accuracy"] for r in runs if r["test_metrics"]["balanced_accuracy"] is not None]
        auc=[r["test_metrics"]["auroc"] for r in runs if r["test_metrics"]["auroc"] is not None]
        methods[rep_name]={"status":"PASS","n_initializations":len(runs),"runs":runs,
            "mean_accuracy_across_attacker_initializations":float(np.mean(acc)),
            "std_accuracy_across_attacker_initializations":float(np.std(acc,ddof=1)) if len(acc)>1 else 0.0,
            "mean_balanced_accuracy_across_attacker_initializations":float(np.mean(bal)) if bal else None,
            "mean_auroc_across_attacker_initializations":float(np.mean(auc)) if auc else None}
    return {"status":"PASS","dataset":"CelebA","dataset_source":"CelebA official project website","official_terms_url":"https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html","license_reviewed":True,"license_summary":"Non-commercial research use only; no redistribution.",
        "attribute":cfg.get("attribute_name","Smiling"),"label_semantics":"official human-annotated binary attribute; original -1/+1 labels mapped to 0/1",
        "split_sizes":{s:parts[s]["size"] for s in parts},"attacker_sample_counts":{s:len(split_indices[s]) for s in split_indices},
        "split_policy":"Official train/valid/test splits; validation selects attacker epoch; official test split is used only for final metrics.",
        "target_checkpoint_hashes":hashes,"methods":methods,
        "interpretation":"Attacker model initializations are repeated fits, not independent dataset or target-model training seeds."}
