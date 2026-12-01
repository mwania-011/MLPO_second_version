"""Matched reconstruction audit for six frozen Stage-C operator variants.

Independent observation-to-image attackers; no receiver predictions or test tuning.
V4-style operator observations, NOT V5 keyed public-channel observations.
Targets and MSE are in RGB [0,1]. PSNR uses per-image MSE, MAX=1.
"""
import argparse, csv, hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import run_full_mlpo_recovery as full
import run_resnet_ablation as base
from training.data import MEAN, STD

VARIANTS = ("full64", "no_mod64", "identity64", "projection16", "projection32", "projection128")
ATTACKERS = ("residual_mlp", "conv_decoder", "conditional_unet")

class ResidualMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.input = nn.Linear(dim, 1024)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(1024,1024),nn.GELU(),
                         nn.Linear(1024,1024)) for _ in range(2)])
        self.output = nn.Linear(1024,3072)
    def forward(self,x):
        h=F.gelu(self.input(x))
        for b in self.blocks: h=F.gelu(h+b(h))
        return torch.sigmoid(self.output(h).reshape(-1,3,32,32))

class ConvDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc=nn.Linear(dim,256*4*4)
        self.net=nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1),nn.GELU(),
          nn.ConvTranspose2d(128,64,4,2,1),nn.GELU(),
          nn.ConvTranspose2d(64,32,4,2,1),nn.GELU(),nn.Conv2d(32,3,3,padding=1))
    def forward(self,x):
        return torch.sigmoid(self.net(self.fc(x).reshape(-1,256,4,4)))

class ConditionalUNet(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.fc=nn.Linear(dim,64*8*8)
        self.enc1=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GELU())
        self.down=nn.Sequential(nn.Conv2d(64,128,3,stride=2,padding=1),nn.GELU())
        self.mid=nn.Sequential(nn.Conv2d(128,128,3,padding=1),nn.GELU())
        self.up=nn.Sequential(nn.ConvTranspose2d(128,64,4,stride=2,padding=1),nn.GELU())
        self.out=nn.Sequential(nn.ConvTranspose2d(128,64,4,stride=2,padding=1),nn.GELU(),
                    nn.ConvTranspose2d(64,32,4,stride=2,padding=1),nn.GELU(),
                    nn.Conv2d(32,3,3,padding=1))
    def forward(self,x):
        h=self.fc(x).reshape(-1,64,8,8)
        a=self.enc1(h)
        b=self.mid(self.down(a))
        c=self.up(b)
        return torch.sigmoid(self.out(torch.cat([a,c],dim=1)))

ARCH={"residual_mlp":ResidualMLP,"conv_decoder":ConvDecoder,"conditional_unet":ConditionalUNet}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def extract(model, loader, variant, noise_seed, device):
    gen=torch.Generator(device="cpu").manual_seed(noise_seed)
    matrix=base.make_matrix(variant,model.operator.A.detach().cpu())
    observations=[]; targets=[]
    mean=torch.tensor(MEAN,device=device).view(1,3,1,1)
    std=torch.tensor(STD,device=device).view(1,3,1,1)
    with torch.inference_mode():
        for images,_ in loader:
            images=images.to(device)
            h=torch.tanh(model.adapter(model.encoder(images))/2.0)
            observations.append(base.channel(h,matrix,variant,model.operator,gen))
            targets.append((images*std+mean).clamp(0,1).cpu())
    return torch.cat(observations),torch.cat(targets)

def score(net, features, targets, batch, device):
    net.eval(); sum_squared=0.; sum_psnr=0.; n=0
    with torch.inference_mode():
        for i in range(0,len(features),batch):
            pred=net(features[i:i+batch].to(device))
            target=targets[i:i+batch].to(device)
            mse=(pred-target).square().flatten(1).mean(1)
            sum_squared+=float(mse.sum())
            sum_psnr+=float((-10*torch.log10(mse.clamp_min(1e-12))).sum())
            n+=len(mse)
    return {"mse":sum_squared/n,"psnr_db":sum_psnr/n,"images":n}

def train_attack(arch, seed, tr_x,tr_y,val_x,val_y, args,device,folder):
    seed_all(seed)
    net=ARCH[arch](tr_x.shape[1]).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4)
    best=float("inf"); best_state=None; best_epoch=None; history=[]
    for epoch in range(1,args.epochs+1):
        net.train()
        order=torch.randperm(len(tr_x),generator=torch.Generator().manual_seed(seed+epoch-1))
        for indices in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            pred=net(tr_x[indices].to(device))
            loss=F.mse_loss(pred,tr_y[indices].to(device))
            loss.backward()
            optimizer.step()
        metrics=score(net,val_x,val_y,args.batch_size,device)
        history.append({"epoch":epoch,**metrics})
        if metrics["mse"]<best:
            best=metrics["mse"];best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        print(f"{folder.parent.name} {folder.name} epoch={epoch}/{args.epochs} val_mse={metrics['mse']:.7f}",flush=True)
    (folder/"history.json").write_text(json.dumps(history,indent=2))
    torch.save({"attacker":best_state,"architecture":arch,"seed":seed,
       "best_epoch":best_epoch,"best_validation_mse":best,
       "source_checkpoint_sha256":base.EXPECTED_SHA},folder/"best_attacker.pt")
    return {"architecture":arch,"seed":seed,"best_epoch":best_epoch,"validation_mse":best}

def main():
    p=argparse.ArgumentParser()
    for arg in ("checkpoint","data-root","split-file","output"):p.add_argument("--"+arg,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--feature-batch-size",type=int,default=256)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--seeds",nargs="+",type=int,default=[20261017,20261018,20261019])
    p.add_argument("--noise-seed",type=int,default=20261025)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.feature_batch_size)<=0 or args.lr<=0 or len(set(args.seeds))!=len(args.seeds):
        p.error("Invalid hyperparameters or duplicate seeds")
    ckpt=Path(args.checkpoint).resolve();root=Path(args.data_root).resolve();out=Path(args.output).resolve()
    if out.exists():raise FileExistsError(f"Refusing overwrite: {out}")
    if base.sha(ckpt)!=base.EXPECTED_SHA:raise RuntimeError("Frozen checkpoint SHA mismatch")
    if args.device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    device=torch.device(args.device)
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    train=datasets.CIFAR10(str(root),train=True,download=False,transform=transform)
    tr_idx,val_idx,split=full.load_split(root,train.targets,20261017,args.split_file)
    if args.smoke:tr_idx,val_idx=tr_idx[:128],val_idx[:64]
    model,_=full.load_model(ckpt,device)
    def loader(ds,idx):
        return DataLoader(Subset(ds,idx),batch_size=args.feature_batch_size,shuffle=False,num_workers=0)
    train_loader=loader(train,tr_idx);val_loader=loader(train,val_idx)
    out.mkdir(parents=True)
    (out/"protocol.json").write_text(json.dumps({
      "args":vars(args),"source_checkpoint_sha256":base.EXPECTED_SHA,"split":split,
      "scope":"V4-style operator observations; not V5 keyed public masking",
      "target":"RGB image [0,1]","metric":"pixel MSE and mean per-image PSNR MAX=1",
      "attacker_selection":"lowest validation MSE; test is never loaded in training",
      "variants":VARIANTS,"attackers":ATTACKERS},indent=2))
    results=[]
    for variant in VARIANTS:
        tr_x,tr_y=extract(model,train_loader,variant,args.noise_seed,device)
        val_x,val_y=extract(model,val_loader,variant,args.noise_seed+100003,device)
        for arch in ATTACKERS:
            for seed in args.seeds[:1] if args.smoke else args.seeds:
                folder=out/variant/arch/f"seed_{seed}"
                folder.mkdir(parents=True)
                row={"variant":variant,**train_attack(arch,seed,tr_x,tr_y,val_x,val_y,args,device,folder)}
                results.append(row)
                (out/"results.json").write_text(json.dumps({"status":"IN_PROGRESS","rows":results},indent=2))
        del tr_x,tr_y,val_x,val_y
        if device.type=="cuda":torch.cuda.empty_cache()
    if base.sha(ckpt)!=base.EXPECTED_SHA:raise RuntimeError("Checkpoint changed")
    status="SMOKE_COMPLETE" if args.smoke else "VALIDATION_SELECTION_COMPLETE"
    (out/"results.json").write_text(json.dumps({"status":status,"rows":results},indent=2))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    print(f"{status}: {out}",flush=True)

if __name__=="__main__":main()
