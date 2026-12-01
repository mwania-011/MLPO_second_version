"""Frozen-backbone MLPO operator ablations; receiver-only retraining.
Run from MLPO-v5 repo root. No original checkpoints/artifacts modified.
"""
import argparse, copy, csv, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, transforms
from mlpo_v5.issue4_generalization import MobileNetMLPO
from mlpo_v5.keyed_release import center_modular

MEAN=(.4914,.4822,.4465); STD=(.2470,.2435,.2616)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def channel(h, A, kind, noise):
    # h [B,64], A [m,64], noise [B,m] integer, shared across variants by row.
    q=17
    s=torch.remainder(torch.floor(4*h+0.5).long(),q)
    if kind=='no_mod':
        # Explicit non-modular comparator: centered integer projection,
        # no modular wrap; same discrete noise. Not keyed / not receiver-equivalent.
        centered=center_modular(s,q).float()
        return (centered @ center_modular(A,q).float().T + noise.float())/q
    z=torch.remainder(s @ A.T + noise,q)
    return center_modular(z,q).float()/q

def matrix(kind,dim,seed):
    if kind=='no_projection':
        return torch.eye(64,dtype=torch.int64)
    g=torch.Generator().manual_seed(seed)
    return torch.randint(0,17,(dim,64),generator=g,dtype=torch.int64)

def extract(model,loader,device):
    hs=[];ys=[]
    model.eval()
    with torch.no_grad():
        for x,y in loader:
            hs.append(model.hidden(x.to(device)).cpu())
            ys.append(y.cpu())
    return torch.cat(hs),torch.cat(ys)

def evaluate(net,x,y,batch):
    net.eval(); correct=0;loss=0.
    with torch.no_grad():
        for i in range(0,len(x),batch):
            logits=net(x[i:i+batch])
            correct+=int((logits.argmax(1)==y[i:i+batch]).sum())
            loss+=float(F.cross_entropy(logits,y[i:i+batch],reduction='sum'))
    return {'accuracy':correct/len(y),'loss':loss/len(y),'n':len(y)}

def fit_receiver(train,val,seed,epochs,batch,device):
    set_seed(seed)
    net=nn.Sequential(nn.Linear(train[0].shape[1],512),nn.ReLU(),nn.Linear(512,10)).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    best=math.inf;best_state=None;best_epoch=None
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(1,epochs+1):
        net.train()
        for idx in torch.randperm(len(train[1]),generator=generator).split(batch):
            x=train[0][idx].to(device);y=train[1][idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x),y);loss.backward();opt.step()
        metrics=evaluate(net,val[0].to(device),val[1].to(device),batch)
        if metrics['loss']<best:
            best=metrics['loss'];best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net,best_epoch,best

def observations(h,A,kind,seed):
    # Noise sampled once per example per condition with reproducible generator.
    gen=torch.Generator().manual_seed(seed)
    vals=torch.arange(-2,3,dtype=torch.float64)
    probs=torch.exp(-vals.square()/2);probs/=probs.sum()
    idx=torch.multinomial(probs,len(h)*len(A),replacement=True,generator=gen)
    noise=vals.long()[idx].reshape(len(h),len(A))
    return channel(h,A,kind,noise)

def public_state_id(h,A,seed):
    # A diagnostic, not a reconstruction or attribute-inference benchmark.
    # Independent uniform masks per observation; label matching over unique states.
    gen=torch.Generator().manual_seed(seed)
    state=torch.remainder(torch.floor(4*h+0.5).long(),17)
    unique=torch.unique(state,dim=0)
    if len(unique)<2:return {'unique_states':len(unique),'top1':None,'chance':None}
    if len(unique)>512:unique=unique[:512]
    p=torch.remainder(unique @ A.T,17)
    noise=torch.zeros_like(p)
    mask1=torch.randint(0,17,p.shape,generator=gen)
    mask2=torch.randint(0,17,p.shape,generator=gen)
    g=center_modular(torch.remainder(p+mask1+noise,17),17).float()
    q=center_modular(torch.remainder(p+mask2+noise,17),17).float()
    pred=torch.cdist(q,g).argmin(1)
    return {'unique_states':len(unique),'top1':float((pred==torch.arange(len(unique))).float().mean()),'chance':1/len(unique)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True,help='Issue4 selected MobileNet best_epoch_XXXX.pt')
    ap.add_argument('--data-root',required=True)
    ap.add_argument('--split-json',required=True,help='Original seed_YYYY.json split indices')
    ap.add_argument('--output',required=True)
    ap.add_argument('--seeds',nargs='+',type=int,default=[20261018,20261019,20261020])
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--batch',type=int,default=256)
    ap.add_argument('--matrix-seed',type=int,default=71017)
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    if args.epochs<1 or args.batch<1:raise ValueError('epochs/batch must be positive')
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    checkpoint=Path(args.checkpoint); split=Path(args.split_json)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if 'model' not in state:raise ValueError('Expected Issue4 checkpoint with model state')
    split_data=json.loads(split.read_text())
    train_ids=split_data['train_indices'];val_ids=split_data['val_indices']
    if set(train_ids)&set(val_ids):raise ValueError('train/validation overlap')
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    train_ds=datasets.CIFAR10(args.data_root,train=True,download=False,transform=tf)
    test_ds=datasets.CIFAR10(args.data_root,train=False,download=False,transform=tf)
    from torch.utils.data import DataLoader,Subset
    loader=lambda ds:DataLoader(ds,batch_size=args.batch,shuffle=False,num_workers=0)
    device=torch.device(args.device)
    model=MobileNetMLPO(args.matrix_seed).to(device)
    model.load_state_dict(state['model'],strict=True)
    for p in model.parameters():p.requires_grad_(False)
    tr=extract(model,loader(Subset(train_ds,train_ids)),device)
    va=extract(model,loader(Subset(train_ds,val_ids)),device)
    te=extract(model,loader(test_ds),device)
    variants=[('full_64','mod',64),('without_modular','no_mod',64),
              ('without_projection','no_projection',64),
              ('projection_16','mod',16),('projection_32','mod',32),
              ('projection_128','mod',128)]
    rows=[]
    for name,kind,dim in variants:
        A=matrix(kind,dim,args.matrix_seed)
        for seed in args.seeds:
            xtr=observations(tr[0],A,kind,seed+100)
            xva=observations(va[0],A,kind,seed+200)
            xte=observations(te[0],A,kind,seed+300)
            net,epoch,vloss=fit_receiver((xtr,tr[1]),(xva,va[1]),seed,args.epochs,args.batch,device)
            score=evaluate(net,xte.to(device),te[1].to(device),args.batch)
            record={'variant':name,'seed':seed,'dimension':dim,
                    'test_accuracy':score['accuracy'],'test_n':score['n'],
                    'best_epoch':epoch,'validation_loss':vloss,
                    'receiver_only_retrained':True,
                    'public_state_identification':None}
            if kind!='no_mod':
                record['public_state_identification']=public_state_id(te[0],A,seed+400)
            rows.append(record)
            print(json.dumps(record),flush=True)
    provenance={'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':digest(checkpoint),
                'split':str(split.resolve()),'split_sha256':digest(split),
                'model':'MobileNetMLPO','encoder_adapter_frozen':True,
                'protocol':'clean frozen hidden features; receiver-only retraining',
                'limitations':['Not an image reconstruction or attribute inference evaluation',
                  'No-modular comparator changes observation scale and removes modular-key semantics',
                  'Receiver-only adaptation changes classification head',
                  'Public state-identification is a diagnostic with independent masks, not an attack-resistance claim']}
    (out/'results.json').write_text(json.dumps({'provenance':provenance,'results':rows},indent=2))
    with (out/'results.csv').open('w',newline='') as f:
        fields=['variant','seed','dimension','test_accuracy','test_n','best_epoch','validation_loss']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:r[k] for k in fields})
    print('COMPLETE',out)

if __name__=='__main__':main()
