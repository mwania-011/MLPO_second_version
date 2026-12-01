"""Release-aware DeepSets/attention reconstruction on frozen real V5 observations.

Each individual release is encoded before aggregation; no precomputed mean/std/first
statistics are supplied. Model selection uses historical stratified validation only.
"""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from scripts.mlpo_v5_real_adaptive_campaign import partitions,per_image_mse
from scripts.mlpo_v5_balanced_repartition import SOURCE_SHA,EXPECTED_C
from scripts.mlpo_v5_real_multirelease import state_keys
from security_evaluation.reconstruction_r3 import ConvDecoder
from security_evaluation.models import file_sha256

class ReleaseAwareDecoder(nn.Module):
    """Permutation-invariant nonlinear per-release encoding plus learned attention."""
    def __init__(self,observation_dim,hidden=128):
        super().__init__()
        self.observation_dim=int(observation_dim)
        self.encoder=nn.Sequential(nn.Linear(observation_dim,hidden),nn.LayerNorm(hidden),
                                   nn.GELU(),nn.Linear(hidden,hidden),nn.GELU())
        self.score=nn.Sequential(nn.Linear(hidden,hidden//2),nn.Tanh(),
                                 nn.Linear(hidden//2,1))
        self.decoder=ConvDecoder(hidden*2)
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.observation_dim or x.shape[1]<1:
            raise ValueError("expected [batch,releases,observation_dim]")
        z=self.encoder(x.float())
        weights=self.score(z).softmax(dim=1)
        pooled=torch.cat((z.mean(dim=1),(z*weights).sum(dim=1)),dim=-1)
        return self.decoder(pooled)

def train_model(x,y,tr,va,seed,epochs,batch_size,device,hidden=128,lr=1e-3):
    if not 1<=epochs<=40 or batch_size<1:raise ValueError("invalid training settings")
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    model=ReleaseAwareDecoder(x.shape[-1],hidden).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    loader=DataLoader(TensorDataset(x[tr],y[tr]),batch_size=batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    best=float("inf");best_epoch=0;best_weights=None;history=[]
    for epoch in range(1,epochs+1):
        model.train();total=0.;seen=0
        for xb,yb in loader:
            xb=xb.to(device);yb=yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=F.mse_loss(model(xb),yb)
            if not torch.isfinite(loss):raise FloatingPointError("nonfinite loss")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError("nonfinite gradient")
            optimizer.step();total+=float(loss.detach())*len(xb);seen+=len(xb)
        errors=per_image_mse(model,x,y,va,device,batch_size)
        val=float(np.mean(errors))
        history.append({"epoch":epoch,"train_mse":total/seen,"validation_mse":val})
        if val<best:
            best=val;best_epoch=epoch
            best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_weights);model.eval()
    return model,{"best_epoch":best_epoch,"validation_mse":best,"history":history,
                  "parameter_count":sum(p.numel() for p in model.parameters())}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True);p.add_argument("--manifest",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--condition",choices=("v5_public","known_mask"),default="v5_public")
    p.add_argument("--releases",type=int,choices=(1,2,5,10,20,50,100),default=10)
    p.add_argument("--seed",type=int,default=20261017)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--hidden",type=int,default=128)
    p.add_argument("--device",default="cuda")
    p.add_argument("--expected-sha",default=SOURCE_SHA)
    a=p.parse_args()
    if a.hidden<16 or a.hidden>512 or not 1<=a.epochs<=40 or a.batch_size<1:raise ValueError("invalid settings")
    stem=f"release_aware_{a.condition}_N{a.releases}_H{a.hidden}_seed{a.seed}"
    root=Path(a.output_dir);ckpt=root/(stem+".pt");report=root/(stem+".json")
    if ckpt.exists() or report.exists():raise FileExistsError("refusing to overwrite output")
    source_sha=file_sha256(a.source).lower()
    if source_sha!=a.expected_sha.lower():raise RuntimeError("frozen observation SHA mismatch")
    bundle=torch.load(a.source,map_location="cpu",weights_only=False)
    if bundle.get("schema")!="mlpo-v5-real-multirelease-v1" or bundle.get("official_test_accessed") is not False:
        raise ValueError("invalid real train-only observation bundle")
    if bundle["checkpoint_sha256"]["stage_c"].lower()!=EXPECTED_C:raise ValueError("stage C hash mismatch")
    channels=bundle["channels"]
    ids=list(channels["train"]["ids"])+list(channels["val"]["ids"])
    states=torch.cat((channels["train"]["states"],channels["val"]["states"]))
    images=torch.cat((channels["train"]["images"],channels["val"]["images"])).float()
    x=torch.cat((channels["train"][a.condition][:,:a.releases],
                 channels["val"][a.condition][:,:a.releases])).float().contiguous()
    if x.ndim!=3 or x.shape[1]!=a.releases or len(x)!=len(images) or not torch.isfinite(x).all():
        raise ValueError("invalid observation shape or values")
    if images.shape!=(50000,3,32,32) or not torch.isfinite(images).all() or images.min()<0 or images.max()>1:
        raise ValueError("invalid raw RGB targets")
    manifest=json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if manifest["source_sha256"].lower()!=source_sha:raise ValueError("manifest/source mismatch")
    idx=manifest["indices"]
    tr,va,seen,unseen=partitions(ids,states,idx["historical_train"],idx["historical_validation"])
    strict=list(map(int,idx["state_disjoint_validation"]))
    strict_train=list(map(int,idx["state_disjoint_train"]))
    keys=state_keys(states)
    if {keys[i] for i in strict}&{keys[i] for i in strict_train}:raise ValueError("state overlap")
    heldout=[i for i in strict if i not in set(tr)]
    model,training=train_model(x,images,tr,va,a.seed,a.epochs,a.batch_size,a.device,a.hidden)
    prior=images[tr].mean(0,keepdim=True);metrics={}
    for name,indices in (("historical_all",va),("historical_seen_state",seen),
                         ("historical_unseen_state",unseen),("strict_disjoint_heldout_only",heldout)):
        errors=per_image_mse(model,x,images,indices,a.device,a.batch_size) if indices else []
        metrics[name]={"count":len(indices),"mse":float(np.mean(errors)) if errors else None,
                       "mean_image_baseline_mse":float((images[indices]-prior).square().mean()) if indices else None,
                       "per_image_mse":errors,"ids":[ids[i] for i in indices]}
    root.mkdir(parents=True,exist_ok=True)
    with ckpt.open("xb") as f:torch.save({"schema":"mlpo-v5-release-aware-v1",
        "source_sha256":source_sha,"state_dict":model.cpu().state_dict(),
        "observation_dim":x.shape[-1],"hidden":a.hidden,"condition":a.condition,
        "releases":a.releases,"seed":a.seed},f)
    result={"schema":"mlpo-v5-release-aware-report-v1","source_sha256":source_sha,
            "checkpoint_sha256":file_sha256(ckpt),"job":stem,"fit":training,"metrics":metrics,
            "feature_policy":"individual releases encoded nonlinearly; attention + mean pooling",
            "permutation_invariant":True,"model_selected_only_on_historical_stratified_validation":True,
            "strict_disjoint_heldout_only_is_not_a_fully_independent_split":True,
            "strict_disjoint_overlap_with_historical_training":len(strict)-len(heldout),
            "official_test_accessed":False}
    with report.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps({"checkpoint":str(ckpt),"report":str(report),
        "best_epoch":training["best_epoch"],
        "mse":{k:v["mse"] for k,v in metrics.items()}},indent=2))
if __name__=="__main__":main()
