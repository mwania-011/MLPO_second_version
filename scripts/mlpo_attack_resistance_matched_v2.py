"""MLPO attack resistance: conditional GAN, gradient inversion with learned surrogate, attribute probes.
No official-test claims. Frozen train/validation real-release bundle only.
"""
import argparse, csv, json, random, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from scripts.mlpo_v5_real_adaptive_campaign import partitions
from scripts.mlpo_v5_real_multirelease import state_keys

class ReleaseEncoder(nn.Module):
    def __init__(self,d,h=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,h),nn.GELU())
    def forward(self,x):return self.net(x.float()).mean(1)
class Generator(nn.Module):
    def __init__(self,h=128):
        super().__init__(); self.fc=nn.Linear(h,256*4*4);self.net=nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1),nn.GELU(),nn.ConvTranspose2d(128,64,4,2,1),nn.GELU(),nn.ConvTranspose2d(64,3,4,2,1),nn.Sigmoid())
    def forward(self,z):return self.net(self.fc(z).reshape(-1,256,4,4))
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(3,64,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(64,128,4,2,1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(128*8*8,1))
    def forward(self,x):return self.net(x).flatten()
class ForwardSurrogate(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(3,32,3,2,1),nn.GELU(),nn.Conv2d(32,64,3,2,1),nn.GELU(),nn.Flatten(),nn.Linear(64*8*8,256),nn.GELU(),nn.Linear(256,d))
    def forward(self,x):return self.net(x)
class Probe(nn.Module):
    def __init__(self,d,k):super().__init__();self.net=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,k))
    def forward(self,x):return self.net(x)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def loader(x,y,indices,batch,seed):return DataLoader(TensorDataset(x[indices],y[indices]),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
@torch.no_grad()
def reconstruction_metrics(model,x,y,indices,device,batch):
    model.eval();errs=[]
    for i in range(0,len(indices),batch):
        ix=indices[i:i+batch]; pred=model(x[ix].to(device)).clamp(0,1);err=(pred-y[ix].to(device)).square().flatten(1).mean(1);errs.extend(err.cpu().tolist())
    return {'count':len(errs),'mse':float(np.mean(errs)) if errs else None,'per_image_mse':errs}
def train_gan(x,y,tr,va,device,epochs,batch,seed,adv_weight):
    enc=ReleaseEncoder(x.shape[-1]).to(device);gen=Generator().to(device);disc=Discriminator().to(device)
    optg=torch.optim.Adam(list(enc.parameters())+list(gen.parameters()),lr=2e-4,betas=(.5,.999));optd=torch.optim.Adam(disc.parameters(),lr=2e-4,betas=(.5,.999))
    bce=nn.BCEWithLogitsLoss();best=float('inf');weights=None;history=[]
    class Combined(nn.Module):
        def __init__(self,e,g):super().__init__();self.e=e;self.g=g
        def forward(self,x):return self.g(self.e(x))
    model=Combined(enc,gen)
    for epoch in range(1,epochs+1):
        model.train();disc.train()
        for xb,yb in loader(x,y,tr,batch,seed+epoch):
            xb=xb.to(device);yb=yb.to(device)
            fake=model(xb)
            optd.zero_grad(set_to_none=True)
            ld=(bce(disc(yb),torch.ones(len(yb),device=device))+bce(disc(fake.detach()),torch.zeros(len(yb),device=device)))*.5
            ld.backward();optd.step()
            optg.zero_grad(set_to_none=True)
            fake=model(xb);lg=F.mse_loss(fake,yb)+adv_weight*bce(disc(fake),torch.ones(len(yb),device=device));lg.backward();optg.step()
        score=reconstruction_metrics(model,x,y,va,device,batch)['mse'];history.append({'epoch':epoch,'validation_mse':score})
        if score<best:best=score;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f'GAN epoch {epoch}/{epochs} validation MSE {score:.6f}',flush=True)
    model.load_state_dict(weights);return model,{'best_validation_mse':best,'history':history}
def train_surrogate(x,y,tr,va,device,epochs,batch,seed):
    # Predict mean public observation from image. This is a learned surrogate, NOT the secret MLPO operator.
    target=x.mean(1);model=ForwardSurrogate(target.shape[-1]).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    best=float('inf');weights=None
    for epoch in range(1,epochs+1):
        model.train()
        for xb,zb in loader(y,target,tr,batch,seed+epoch):
            xb=xb.to(device);zb=zb.to(device);opt.zero_grad(set_to_none=True);loss=F.mse_loss(model(xb),zb);loss.backward();opt.step()
        model.eval();err=[]
        with torch.no_grad():
            for i in range(0,len(va),batch):
                ix=va[i:i+batch];err.append(F.mse_loss(model(y[ix].to(device)),target[ix].to(device)).item())
        score=float(np.mean(err))
        if score<best:best=score;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f'Surrogate epoch {epoch}/{epochs} validation feature MSE {score:.6f}',flush=True)
    model.load_state_dict(weights);model.eval();return model,{'best_validation_feature_mse':best}
def invert_surrogate(model,x,y,indices,device,steps,lr,batch):
    errors=[];target=x.mean(1)
    for i in range(0,len(indices),batch):
        ix=indices[i:i+batch];z=target[ix].to(device);reference=y[ix].to(device)
        # Optimize pixels using differentiable surrogate. No access to reference during optimization.
        raw=torch.zeros_like(reference,requires_grad=True);opt=torch.optim.Adam([raw],lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True);im=raw.sigmoid();loss=F.mse_loss(model(im),z)+.0001*(im[:,:,:-1]-im[:,:,1:]).square().mean()+.0001*(im[:,:,:,:-1]-im[:,:,:,1:]).square().mean();loss.backward();opt.step()
        pred=raw.sigmoid().detach();errors.extend((pred-reference).square().flatten(1).mean(1).cpu().tolist())
    return {'count':len(errors),'mse':float(np.mean(errors)),'per_image_mse':errors}
def load_attribute_csv(path,ids):
    with open(path,newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if not rows or 'id' not in rows[0]:raise ValueError('attribute CSV requires id column')
    attrs=[k for k in rows[0] if k!='id'];lookup={str(r['id']):r for r in rows}
    if not attrs:raise ValueError('CSV requires attribute columns')
    missing=[str(i) for i in ids if str(i) not in lookup]
    if missing:raise ValueError(f'missing labels for {len(missing)} IDs, e.g. {missing[:3]}')
    labels=np.array([[int(lookup[str(i)][k]) for k in attrs] for i in ids],dtype=np.float32)
    if not np.isin(labels,[0,1]).all():raise ValueError('attributes must be binary 0/1')
    return attrs,torch.from_numpy(labels)
def train_attributes(x,labels,tr,va,device,epochs,batch,seed):
    # Each attribute is a separate binary probe; report balanced accuracy and majority baseline.
    feats=x.mean(1);model=Probe(feats.shape[-1],labels.shape[-1]).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    counts=labels[tr].sum(0);posweight=((len(tr)-counts)/(counts.clamp(min=1))).to(device)
    best=float('inf');weights=None
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader(feats,labels,tr,batch,seed+epoch):
            xb=xb.to(device);yb=yb.to(device);opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(model(xb),yb,pos_weight=posweight);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():score=F.binary_cross_entropy_with_logits(model(feats[va].to(device)),labels[va].to(device)).item()
        if score<best:best=score;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights);model.eval()
    with torch.no_grad():prob=model(feats[va].to(device)).sigmoid().cpu();truth=labels[va];pred=(prob>=.5).float()
    results=[]
    for j in range(labels.shape[1]):
        t=truth[:,j];p=pred[:,j];n1=int((t==1).sum());n0=int((t==0).sum());tp=int(((p==1)&(t==1)).sum());tn=int(((p==0)&(t==0)).sum())
        results.append({'n_positive':n1,'n_negative':n0,'balanced_accuracy':(tp/n1+tn/n0)/2 if n1 and n0 else None,'accuracy':float((p==t).float().mean()),'majority_baseline':max(n1,n0)/len(t)})
    return model,results

def main():
    p=argparse.ArgumentParser();p.add_argument('--unprotected-sidecar');p.add_argument('--source',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--condition',choices=['v5_public','known_mask','unprotected'],default='v5_public');p.add_argument('--releases',type=int,default=10);p.add_argument('--attack',choices=['gan','gradient','attribute'],required=True);p.add_argument('--attributes-csv');p.add_argument('--seed',type=int,default=20261018);p.add_argument('--epochs',type=int,default=20);p.add_argument('--steps',type=int,default=150);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--max-eval',type=int,default=512);p.add_argument('--adv-weight',type=float,default=.01);p.add_argument('--device',default='cuda');a=p.parse_args()
    if not 1<=a.epochs<=100 or a.releases<1 or a.steps<1 or a.max_eval<1:raise ValueError('invalid settings')
    seed_all(a.seed);source=Path(a.source);manifest=Path(a.manifest);root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    stem=f'{a.attack}_{a.condition}_N{a.releases}_seed{a.seed}';out=root/(stem+'.json');ck=root/(stem+'.pt')
    if out.exists() or ck.exists():raise FileExistsError('refusing to overwrite existing experiment')
    source_sha=hashlib.sha256(source.read_bytes()).hexdigest() if source.stat().st_size<100_000_000 else None
    # For multi-GB files, stream hash to avoid copying into RAM.
    if source_sha is None:
        h=hashlib.sha256()
        with source.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        source_sha=h.hexdigest()
    m=json.loads(manifest.read_text(encoding='utf-8-sig'))
    if m['source_sha256'].lower()!=source_sha:raise ValueError('manifest/source SHA mismatch')
    b=torch.load(source,map_location='cpu',weights_only=False)
    if b.get('schema')!='mlpo-v5-real-multirelease-v1' or b.get('official_test_accessed') is not False:raise ValueError('unsupported source schema')
    c=b['channels'];ids=list(c['train']['ids'])+list(c['val']['ids']);states=torch.cat([c['train']['states'],c['val']['states']]);y=torch.cat([c['train']['images'],c['val']['images']]).float();
    if a.condition=='unprotected':
        if not a.unprotected_sidecar:raise ValueError('Unprotected sidecar required')
        side=torch.load(a.unprotected_sidecar,map_location='cpu',weights_only=True)
        if side.get('schema')!='mlpo-unprotected-sidecar-v3' or side.get('source_sha256')!=source_sha or side.get('checkpoint_sha256')!=b.get('checkpoint_sha256'):
            raise ValueError('Unprotected sidecar provenance mismatch')
        for split in ('train','val'):
            if side['channels'][split]['ids']!=c[split]['ids']:raise ValueError('Unprotected sidecar ID/order mismatch')
        x=torch.cat([side['channels']['train']['features'],side['channels']['val']['features']]).float().unsqueeze(1)
    else:
        if a.condition not in c['train'] or a.condition not in c['val']:
            raise ValueError(f'Missing {a.condition!r} channel')
        x=torch.cat([c['train'][a.condition][:,:a.releases],c['val'][a.condition][:,:a.releases]]).float()
    if a.condition!='unprotected' and x.shape[1] < a.releases: raise ValueError('Insufficient releases for requested N')
    if x.ndim!=3 or y.shape!=(50000,3,32,32) or not torch.isfinite(x).all() or not torch.isfinite(y).all() or y.min()<0 or y.max()>1:raise ValueError('invalid tensors')
    idx=m['indices'];tr,va,seen,unseen=partitions(ids,states,idx['historical_train'],idx['historical_validation']);tr=list(tr);va=list(va);ev=va[:a.max_eval]
    if set(tr)&set(va):raise ValueError('training/validation overlap')
    if a.attack=='gan':model,fit=train_gan(x,y,tr,va,a.device,a.epochs,a.batch_size,a.seed,a.adv_weight);metrics=reconstruction_metrics(model,x,y,ev,a.device,a.batch_size)
    elif a.attack=='gradient':model,fit=train_surrogate(x,y,tr,va,a.device,a.epochs,a.batch_size,a.seed);metrics=invert_surrogate(model,x,y,ev,a.device,a.steps,.05,min(a.batch_size,16))
    else:
        if not a.attributes_csv:raise ValueError('attribute inference requires independent labels via --attributes-csv')
        attrs,labels=load_attribute_csv(a.attributes_csv,ids);model,res=train_attributes(x,labels,tr,va,a.device,a.epochs,a.batch_size,a.seed);metrics=dict(zip(attrs,res));fit={'attributes':attrs}
    with ck.open('xb') as f:torch.save({'state_dict':model.cpu().state_dict(),'source_sha256':source_sha,'attack':a.attack,'condition':a.condition,'seed':a.seed},f)
    report={'schema':'mlpo-attack-resistance-v1','attack':a.attack,'attack_description':{'gan':'conditional GAN trained on image/release pairs','gradient':'pixel optimization through independently learned differentiable release surrogate (not white-box MLPO)','attribute':'supervised inference from releases using externally supplied binary attributes'}[a.attack],'condition':a.condition,'seed':a.seed,'releases':a.releases,'source_sha256':source_sha,'official_test_accessed':False,'evaluation':'historical validation only; common first max_eval indices','unprotected_observation_count':1 if a.condition=='unprotected' else None,'training_examples':len(tr),'validation_examples':len(va),'evaluated_examples':len(ev) if a.attack!='attribute' else len(va),'fit':fit,'metrics':metrics,'checkpoint':str(ck)}
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps({'report':str(out),'metrics':{k:v for k,v in metrics.items() if k!='per_image_mse'}},indent=2))
if __name__=='__main__':main()
