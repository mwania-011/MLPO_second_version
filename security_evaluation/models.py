"""Checkpoint-compatible model and CIFAR-10 loading; protected math stays in models.mlpo_operator."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.train_stage_c_bounded import ProtectedModel
from training.data import MEAN, STD

def file_sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def load_checkpoint(path, device):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f"Required checkpoint is missing: {path}")
    return torch.load(path,map_location=device,weights_only=False)

def load_models(cfg, device):
    stage_a_path=Path(cfg["stage_a_checkpoint"]); protected_path=Path(cfg["protected_checkpoint"])
    stage_a=load_checkpoint(stage_a_path,device); protected=load_checkpoint(protected_path,device)
    if not isinstance(stage_a.get("model"),dict): raise RuntimeError(f"Stage A checkpoint lacks model state: {stage_a_path}")
    if not isinstance(protected.get("model"),dict): raise RuntimeError(f"Protected Stage C checkpoint lacks model state: {protected_path}")
    if int(stage_a.get("config",{}).get("seed",-1)) != int(cfg["seed"]): raise RuntimeError("Stage A checkpoint seed does not match security configuration")
    pcfg=protected.get("config",{})
    if int(pcfg.get("seed",-1)) != int(cfg["seed"]): raise RuntimeError("Protected checkpoint seed does not match security configuration")
    matrix_seed=int(pcfg.get("matrix_seed",-1))
    if matrix_seed != int(cfg["matrix_seed"]): raise RuntimeError(f"Protected checkpoint matrix_seed={matrix_seed}, expected {cfg['matrix_seed']}")
    baseline=make_resnet18().to(device); baseline.load_state_dict(stage_a["model"],strict=True); baseline.eval()
    encoder=encoder_from_classifier(make_resnet18()).to(device)
    adapter=RepresentationAdapter().to(device)
    operator=MLPOOperator(matrix_seed=int(cfg["matrix_seed"]),q=int(cfg["q"]),gamma=int(cfg["gamma"]),sigma=float(cfg["sigma"]),bound=int(cfg["noise_bound"]),beta=float(cfg["beta"])).to(device)
    receiver=Receiver(hidden=int(pcfg.get("receiver_hidden",512))).to(device)
    model=ProtectedModel(encoder,adapter,operator,receiver).to(device)
    model.load_state_dict(protected["model"],strict=True)
    expected_operator=MLPOOperator(matrix_seed=int(cfg["matrix_seed"]),q=int(cfg["q"]),gamma=int(cfg["gamma"]),sigma=float(cfg["sigma"]),bound=int(cfg["noise_bound"]),beta=float(cfg["beta"])).to(device)
    if not torch.equal(model.operator.A.detach().cpu(),expected_operator.A.detach().cpu()): raise RuntimeError("Loaded protected checkpoint projection matrix does not match deterministic matrix for configured matrix_seed.")
    if (model.operator.q,model.operator.gamma,model.operator.sigma,model.operator.bound,model.operator.beta)!=(int(cfg["q"]),int(cfg["gamma"]),float(cfg["sigma"]),int(cfg["noise_bound"]),float(cfg["beta"])): raise RuntimeError("Loaded protected operator parameters do not match the fixed MLPO protocol.")
    model.adapter_bound=float(pcfg.get("adapter_bound",cfg["adapter_bound"]))
    model.adapter_tanh_temperature=float(pcfg.get("adapter_tanh_temperature",cfg["temperature"]))
    if abs(model.adapter_tanh_temperature-float(cfg["temperature"]))>1e-9:
        raise RuntimeError(f"Protected checkpoint temperature {model.adapter_tanh_temperature} != configured {cfg['temperature']}")
    model.eval()
    hashes={"stage_a_checkpoint_sha256":file_sha256(stage_a_path),"protected_checkpoint_sha256":file_sha256(protected_path)}
    return baseline,model,stage_a,protected,hashes

def cifar_datasets(data_root, download=False):
    root=Path(data_root)
    if not root.exists() and not download: raise FileNotFoundError(f"CIFAR-10 data root does not exist: {root}; run with --download-data only if permitted.")
    clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    train=datasets.CIFAR10(str(root),train=True,download=download,transform=clean)
    test=datasets.CIFAR10(str(root),train=False,download=download,transform=clean)
    return train,test

def batch_loader(dataset, indices, batch_size=128, workers=0, shuffle=False, seed=20261017):
    subset=Subset(dataset,list(map(int,indices)))
    generator=torch.Generator().manual_seed(int(seed))
    return DataLoader(subset,batch_size=batch_size,shuffle=shuffle,num_workers=workers,generator=generator if shuffle else None,pin_memory=torch.cuda.is_available())

@torch.no_grad()
def collect_protected(model, loader, device, seed=20261017, keep_images=False):
    zs=[]; states=[]; noiseless=[]; hs=[]; logits=[]; labels=[]; indices=[]; images=[]
    # Explicit CPU generator gives reproducible independent noise without modifying operator code.
    gen=torch.Generator(device="cpu").manual_seed(int(seed))
    model.eval()
    for batch in loader:
        if len(batch)==3: x,y,idx=batch
        else: x,y=batch; idx=None
        x=x.to(device); y=y.to(device)
        h=model.adapter(model.encoder(x))
        bound=float(getattr(model,"adapter_bound",1.0)); temp=float(getattr(model,"adapter_tanh_temperature",1.0))
        h=bound*torch.tanh(h/(bound*temp))
        t=torch.floor(model.operator.gamma*h+0.5).to(torch.int64)
        state=torch.remainder(t,model.operator.q)
        u=torch.remainder(torch.matmul(state.cpu(),model.operator.A.T.cpu()),model.operator.q)
        z=model.operator(h,generator=gen)
        out=model.receiver(z)
        zs.append(z.cpu()); states.append(state.cpu()); noiseless.append(u.cpu()); hs.append(model.encoder(x).cpu()); logits.append(out.cpu()); labels.append(y.cpu())
        if idx is not None: indices.append(torch.as_tensor(idx).cpu())
        if keep_images: images.append(x.cpu())
    result={"z":torch.cat(zs),"quantized_state":torch.cat(states),"noiseless_projection":torch.cat(noiseless),"encoder_features":torch.cat(hs),"logits":torch.cat(logits),"labels":torch.cat(labels)}
    if indices: result["indices"]=torch.cat(indices)
    if images: result["normalized_images"]=torch.cat(images)
    return result

@torch.no_grad()
def collect_candidate_states(model, loader, device):
    all_states=[]; all_u=[]; all_labels=[]
    model.eval()
    for x,y in loader:
        x=x.to(device)
        h=model.adapter(model.encoder(x))
        b=float(getattr(model,"adapter_bound",1.0)); t=float(getattr(model,"adapter_tanh_temperature",1.0))
        h=b*torch.tanh(h/(b*t))
        state=torch.remainder(torch.floor(model.operator.gamma*h+0.5).to(torch.int64),model.operator.q)
        u=torch.remainder(torch.matmul(state.cpu(),model.operator.A.T.cpu()),model.operator.q)
        all_states.append(state.cpu()); all_u.append(u.cpu()); all_labels.append(torch.as_tensor(y).cpu())
    return {"states":torch.cat(all_states),"u":torch.cat(all_u),"labels":torch.cat(all_labels)}

@torch.no_grad()
def collect_baseline_logits(model, loader, device):
    out=[]; ys=[]
    model.eval()
    for x,y in loader:
        logits=model(x.to(device)); out.append(logits.cpu()); ys.append(torch.as_tensor(y).cpu())
    return {"logits":torch.cat(out),"labels":torch.cat(ys)}
