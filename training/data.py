"""CIFAR-10 data protocol with persisted stratified train/validation indices."""
from pathlib import Path
import json, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms

MEAN=(0.4914,0.4822,0.4465); STD=(0.2470,0.2435,0.2616)
class TransformSubset(Dataset):
    def __init__(self, base, indices, transform): self.base=base; self.indices=list(map(int,indices)); self.transform=transform
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        image,label=self.base.data[self.indices[i]],int(self.base.targets[self.indices[i]])
        from PIL import Image
        image=Image.fromarray(image)
        return self.transform(image),label

def stratified_indices(targets, seed, val_fraction=0.1):
    rng=np.random.default_rng(seed); targets=np.asarray(targets); train=[]; val=[]
    for cls in np.unique(targets):
        idx=np.where(targets==cls)[0]; rng.shuffle(idx); nval=round(len(idx)*val_fraction)
        val.extend(idx[:nval].tolist()); train.extend(idx[nval:].tolist())
    rng.shuffle(train); rng.shuffle(val)
    return train,val

def build_loaders(data_root, seed, batch_size=128, num_workers=4, val_fraction=0.1, split_dir=None, download=True):
    root=Path(data_root); root.mkdir(parents=True,exist_ok=True)
    aug=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    base_train=datasets.CIFAR10(str(root),train=True,download=download,transform=None)
    base_test=datasets.CIFAR10(str(root),train=False,download=download,transform=clean)
    split_path=Path(split_dir or root/'splits')/f'seed_{seed}.json'; split_path.parent.mkdir(parents=True,exist_ok=True)
    if split_path.exists():
        data=json.loads(split_path.read_text()); tr=data['train_indices']; va=data['val_indices']
    else:
        tr,va=stratified_indices(base_train.targets,seed,val_fraction)
        split_path.write_text(json.dumps({'seed':seed,'val_fraction':val_fraction,'train_indices':tr,'val_indices':va},indent=2))
    train_ds=TransformSubset(base_train,tr,aug); val_ds=TransformSubset(base_train,va,clean)
    pin=torch.cuda.is_available()
    kwargs=dict(batch_size=batch_size,num_workers=num_workers,pin_memory=pin,persistent_workers=num_workers>0)
    train_loader=DataLoader(train_ds,shuffle=True, generator=torch.Generator().manual_seed(seed), **kwargs)
    val_loader=DataLoader(val_ds,shuffle=False,**kwargs); test_loader=DataLoader(base_test,shuffle=False,**kwargs)
    return train_loader,val_loader,test_loader
