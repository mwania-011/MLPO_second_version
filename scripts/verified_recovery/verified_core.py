"""Fail-closed dataset and artifact utilities for independent MLPO-v5 recovery runs."""
from __future__ import annotations
import hashlib, json, os, random, subprocess
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

DATASET_SIZES = {'cifar10': (50000, 10000), 'svhn': (73257, 26032), 'cifar100': (50000, 10000)}

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf8') as f: json.dump(value, f, indent=2, allow_nan=False)
    os.replace(tmp, path)

def git_sha():
    try: return subprocess.check_output(['git','rev-parse','HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return 'unknown'

def make_datasets(name, root, seed, val_fraction=0.1, download=False):
    """Same train indices for augmented and non-augmented views; official test untouched."""
    import torchvision
    from torchvision import transforms as T
    if name not in DATASET_SIZES: raise ValueError('Unsupported dataset: '+name)
    norms = {
        'cifar10': ((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
        'cifar100': ((0.5071,0.4867,0.4408),(0.2675,0.2565,0.2761)),
        'svhn': ((0.4377,0.4438,0.4728),(0.1980,0.2010,0.1970)),
    }
    norm = norms[name]
    plain = T.Compose([T.ToTensor(), T.Normalize(*norm)])
    aug_ops = [T.RandomCrop(32,padding=4)]
    if name in ('cifar10', 'cifar100'): aug_ops.append(T.RandomHorizontalFlip())
    train_transform = T.Compose(aug_ops + [T.ToTensor(), T.Normalize(*norm)])
    if name=='cifar10':
        make = lambda train, transform: torchvision.datasets.CIFAR10(root=root,train=train,download=download,transform=transform)
        full_train = make(True, train_transform)
        clean_train = make(True, plain)
        test = make(False, plain)
    elif name == 'cifar100':
        make = lambda train, transform: torchvision.datasets.CIFAR100(
            root=root, train=train, download=download, transform=transform
        )
        full_train = make(True, train_transform)
        clean_train = make(True, plain)
        test = make(False, plain)
    else:
        make = lambda split, transform: torchvision.datasets.SVHN(root=root,split=split,download=download,transform=transform)
        full_train = make('train',train_transform)
        clean_train = make('train',plain)
        test = make('test',plain)
    exp_train, exp_test = DATASET_SIZES[name]
    if len(full_train)!=exp_train or len(clean_train)!=exp_train or len(test)!=exp_test:
        raise RuntimeError(f'DATASET IDENTITY FAILED {name}: {len(full_train)}, {len(test)}')
    if name=='svhn' and (type(full_train).__name__!='SVHN' or type(test).__name__!='SVHN'):
        raise RuntimeError('SVHN requested but non-SVHN class loaded')
    if name=='cifar10' and (type(full_train).__name__!='CIFAR10' or type(test).__name__!='CIFAR10'):
        raise RuntimeError('CIFAR10 requested but wrong dataset class loaded')
    if name == 'cifar100' and (
        type(full_train).__name__ != 'CIFAR100'
        or type(test).__name__ != 'CIFAR100'
    ):
        raise RuntimeError('CIFAR100 requested but wrong dataset class loaded')
    rng=np.random.default_rng(seed)
    indices=rng.permutation(exp_train)
    nval=int(exp_train*val_fraction)
    train_indices=indices[nval:].tolist(); val_indices=indices[:nval].tolist()
    fingerprint=hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest()
    return (Subset(full_train,train_indices),Subset(clean_train,val_indices),test,
            {'dataset':name,'raw_train_count':exp_train,'train_count':len(train_indices),
             'validation_count':nval,'official_test_count':exp_test,'split_seed':seed,
             'split_index_sha256':fingerprint,'normalization':norm})

def loaders(name,root,seed,batch_size,workers=0,download=False):
    train,val,test,meta=make_datasets(name,root,seed,download=download)
    generator=torch.Generator().manual_seed(seed)
    opts={'batch_size':batch_size,'num_workers':workers,'pin_memory':torch.cuda.is_available()}
    return (DataLoader(train,shuffle=True,generator=generator,**opts),
            DataLoader(val,shuffle=False,**opts),DataLoader(test,shuffle=False,**opts),meta)

class ClassificationModel(torch.nn.Module):
    """Real measured reference/fixed-transform controls; NOT an MLPO implementation."""
    def __init__(self,architecture,method):
        super().__init__()
        import torchvision
        self.method=method
        if architecture=='efficientnet_b0':
            self.encoder=torchvision.models.efficientnet_b0(weights=None)
            dim=self.encoder.classifier[1].in_features
            self.encoder.classifier=torch.nn.Identity()
        elif architecture=='resnet18':
            self.encoder=torchvision.models.resnet18(weights=None)
            dim=self.encoder.fc.in_features
            self.encoder.fc=torch.nn.Identity()
        else: raise ValueError('Unknown architecture')
        if method not in ('unprotected','gaussian','quantization','fixed_tanh'):
            raise ValueError('MLPO requires the original verified keyed-release/receiver implementation')
        self.classifier=torch.nn.Linear(dim,10)
        self.dim=dim
    def observe(self,x):
        f=self.encoder(x)
        if self.method=='gaussian': return f + torch.randn_like(f)*0.1
        if self.method=='quantization': return torch.round(f*4)/4
        if self.method=='fixed_tanh': return torch.tanh(f*0.5)
        return f
    def forward(self,x):
        observations=self.observe(x)
        return self.classifier(observations),observations

def evaluate(model,loader,device):
    model.eval(); correct=total=0; total_loss=0.
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            logits,_=model(x)
            total_loss+=torch.nn.functional.cross_entropy(logits,y,reduction='sum').item()
            correct+=(logits.argmax(1)==y).sum().item(); total+=y.numel()
    if total!=len(loader.dataset): raise RuntimeError('Incomplete evaluation')
    return {'accuracy_pct':100*correct/total,'cross_entropy':total_loss/total,'evaluated_images':total}
