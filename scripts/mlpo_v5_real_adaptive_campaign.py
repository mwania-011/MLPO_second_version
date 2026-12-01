"""Train adaptive reconstruction on frozen real multirelease observations.

Historical stratified validation is the only model-selection split.
State-disjoint metrics are diagnostic and exclude historical training IDs.
"""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from scripts.mlpo_v5_balanced_repartition import SOURCE_SHA,EXPECTED_C
from scripts.mlpo_v5_real_multirelease import state_keys
from security_evaluation.reconstruction_r4_diagnostics import build_r4_decoder
from security_evaluation.models import file_sha256

RELEASES=(1,2,5,10,20,50,100)

def features(seq,n):
    if seq.ndim!=3 or not 1<=n<=seq.shape[1]:raise ValueError("expected [images,releases,features]")
    x=seq[:,:n].float()
    return torch.cat((x.mean(1),x.std(1,unbiased=False),x[:,0]),dim=1).contiguous()

def partitions(ids,states,tr,va):
    if len(ids)!=50000 or len(set(ids))!=50000:raise ValueError("expected 50k unique IDs")
    parsed=[]
    for item in ids:
        prefix,sep,number=str(item).partition(":")
        if prefix!="cifar10_train" or not sep or not number.isdecimal():raise ValueError("invalid CIFAR train ID")
        parsed.append(int(number))
    if set(parsed)!=set(range(50000)):raise ValueError("missing CIFAR train ID")
    tr=list(map(int,tr));va=list(map(int,va))
    if len(tr)!=45000 or len(va)!=5000 or set(tr)&set(va) or set(tr)|set(va)!=set(range(50000)):
        raise ValueError("invalid historical split")
    keys=state_keys(states);train_keys={keys[i] for i in tr}
    return tr,va,[i for i in va if keys[i] in train_keys],[i for i in va if keys[i] not in train_keys]

def per_image_mse(model,x,y,indices,device,batch_size):
    model.eval();out=[]
    with torch.inference_mode():
        for start in range(0,len(indices),batch_size):
            idx=indices[start:start+batch_size]
            pred=model(x[idx].to(device)).float()
            out.extend((pred-y[idx].to(device).float()).square().flatten(1).mean(1).cpu().tolist())
    return out

def fit(x,y,tr,va,architecture,seed,epochs,batch_size,device):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    model=build_r4_decoder(architecture,x.shape[1]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    loader=DataLoader(TensorDataset(x[tr],y[tr]),batch_size=batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    best=float("inf");best_state=None;best_epoch=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.;count=0
        for xb,yb in loader:
            xb=xb.to(device);yb=yb.to(device)
            opt.zero_grad(set_to_none=True);loss=F.mse_loss(model(xb),yb)
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite training loss")
            loss.backward();opt.step()
            total+=float(loss.detach())*len(xb);count+=len(xb)
        errors=per_image_mse(model,x,y,va,device,batch_size)
        score=float(np.mean(errors));history.append({"epoch":epoch,"train_mse":total/count,"validation_mse":score})
        if score<best:
            best=score;best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model,{"best_epoch":best_epoch,"validation_mse":best,"history":history}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--architecture",choices=("conv","residual_mlp","observation_unet","fullres_film"),default="conv")
    p.add_argument("--condition",choices=("v5_public","known_mask"),default="v5_public")
    p.add_argument("--releases",type=int,choices=RELEASES,default=10)
    p.add_argument("--seed",type=int,default=20261017)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--device",default="cuda");p.add_argument("--expected-sha",default=SOURCE_SHA)
    a=p.parse_args()
    if not 1<=a.epochs<=40 or a.batch_size<1:raise ValueError("invalid training settings")
    root=Path(a.output_dir);stem=f"{a.architecture}_{a.condition}_N{a.releases}_seed{a.seed}"
    ckpt=root/(stem+".pt");report_path=root/(stem+".json")
    if ckpt.exists() or report_path.exists():raise FileExistsError("job output exists")
    sha=file_sha256(a.source).lower()
    if sha!=a.expected_sha.lower():raise RuntimeError("frozen observation hash mismatch")
    bundle=torch.load(a.source,map_location="cpu",weights_only=False)
    if bundle.get("schema")!="mlpo-v5-real-multirelease-v1" or bundle.get("official_test_accessed") is not False:
        raise ValueError("expected real train-only export")
    if bundle["checkpoint_sha256"]["stage_c"].lower()!=EXPECTED_C:raise ValueError("frozen checkpoint hash mismatch")
    channels=bundle["channels"];ids=list(channels["train"]["ids"])+list(channels["val"]["ids"])
    states=torch.cat((channels["train"]["states"],channels["val"]["states"]))
    images=torch.cat((channels["train"]["images"],channels["val"]["images"])).float()
    observations=torch.cat((channels["train"][a.condition],channels["val"][a.condition]))
    x=features(observations,a.releases)
    manifest=json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if manifest["source_sha256"].lower()!=sha:raise ValueError("manifest source hash mismatch")
    indices=manifest["indices"]
    tr,va,seen,unseen=partitions(ids,states,indices["historical_train"],indices["historical_validation"])
    strict=list(map(int,indices["state_disjoint_validation"]))
    strict_train=list(map(int,indices["state_disjoint_train"]))
    keys=state_keys(states)
    if {keys[i] for i in strict}&{keys[i] for i in strict_train}:raise ValueError("strict state overlap")
    train_set=set(tr);strict_heldout=[i for i in strict if i not in train_set]
    model,training=fit(x,images,tr,va,a.architecture,a.seed,a.epochs,a.batch_size,a.device)
    metrics={}
    prior=images[tr].mean(dim=0,keepdim=True)
    for label,idx in (("historical_all",va),("historical_seen_state",seen),
                      ("historical_unseen_state",unseen),("strict_disjoint_heldout_only",strict_heldout)):
        errors=per_image_mse(model,x,images,idx,a.device,a.batch_size) if idx else []
        metrics[label]={"count":len(idx),"mse":float(np.mean(errors)) if errors else None,
                        "per_image_mse":errors,"ids":[ids[i] for i in idx],
                        "mean_image_baseline_mse":float((images[idx]-prior).square().mean()) if idx else None}
    root.mkdir(parents=True,exist_ok=True)
    with ckpt.open("xb") as f:torch.save({"schema":"mlpo-v5-real-adaptive-v1","state_dict":model.cpu().state_dict(),
        "source_sha256":sha,"architecture":a.architecture,"condition":a.condition,
        "releases":a.releases,"seed":a.seed},f)
    report={"schema":"mlpo-v5-real-adaptive-report-v1","source_sha256":sha,
            "checkpoint_sha256":file_sha256(ckpt),"job":stem,"fit":training,"metrics":metrics,
            "strict_disjoint_overlap_with_historical_training":len(strict)-len(strict_heldout),
            "strict_disjoint_heldout_only_is_not_a_fully_independent_split":True,
            "model_selected_only_on_historical_stratified_validation":True,
            "official_test_accessed":False}
    with report_path.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps({"checkpoint":str(ckpt),"report":str(report_path),
        "best_epoch":training["best_epoch"],"mse":{k:v["mse"] for k,v in metrics.items()}},indent=2))
if __name__=="__main__":main()
