"""MLPO-v7 empirical attack engines. No synthetic fallback in full mode."""
import argparse, hashlib, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS=(20261018,20261019,20261020)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_r2_channel(spec, require_images=True):
    """Read the authentic R2 bundle, selecting one named observation channel."""
    raw_path, channel = spec.rsplit('::', 1)
    allowed = {'unprotected','v4_public','v5_public','v5_compromised','receiver_logits'}
    if channel not in allowed:
        raise ValueError(f'Unknown R2 channel {channel!r}; choose from {sorted(allowed)}')
    # R2 exports NumPy arrays and string IDs. Keep restricted deserialization.
    from numpy._core.multiarray import _reconstruct
    safe = [_reconstruct, np.ndarray, np.dtype]
    safe += [type(np.dtype(t)) for t in ('float32','float64','int64','uint8','str','bool')]
    with torch.serialization.safe_globals(safe):
        obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if not isinstance(obj, dict) or not isinstance(obj.get('channels'), dict):
        raise ValueError('Not an R2 observations bundle')
    if channel not in obj['channels']:
        raise ValueError(f'R2 bundle missing channel {channel}')
    source = obj['channels'][channel]
    needed = {f'{split}_{suffix}' for split in ('train','val','test') for suffix in ('obs','ids')}
    if require_images:
        needed |= {f'{split}_images' for split in ('train','val','test')}
    if not needed.issubset(source):
        raise ValueError(f'R2 channel missing fields {sorted(needed-set(source))}')
    d = {}
    for key in needed:
        val = source[key]
        d[key] = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
    return validate_bundle_data(d, require_images)

def validate_bundle_data(d, require_images):
    for split in ('train','val','test'):
        o = d[f'{split}_obs']; ids = d[f'{split}_ids']
        if o.ndim not in (2,3) or len(o) != len(ids):
            raise ValueError(f'{split}: invalid observations or IDs')
        if len(set(ids.tolist())) != len(ids) or not np.isfinite(o).all():
            raise ValueError(f'{split}: duplicate IDs or nonfinite observations')
        if require_images:
            im=d[f'{split}_images']
            if im.ndim!=4 or im.shape[1:]!=(3,32,32) or len(im)!=len(ids):
                raise ValueError(f'{split}: expected RGB 32x32 image targets')
            if not np.isfinite(im).all() or im.min()<0 or im.max()>1:
                raise ValueError(f'{split}: images must be finite in [0,1]')
    sets=[set(d[f'{s}_ids'].tolist()) for s in ('train','val','test')]
    if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('Cross-split ID leakage')
    return d

def load_bundle(path, require_images=True):
    if "::" in str(path):
        return load_r2_channel(str(path), require_images)
    # Explicit, auditable contract. No guessing channel semantics.
    with np.load(path,allow_pickle=False) as z:
        names=set(z.files)
        needed={'train_obs','val_obs','test_obs','train_ids','val_ids','test_ids'}
        if require_images: needed|={'train_images','val_images','test_images'}
        missing=needed-names
        if missing: raise ValueError(f'Missing NPZ keys: {sorted(missing)}; available: {sorted(names)}')
        d={k:np.asarray(z[k]).copy() for k in names}
    for split in ('train','val','test'):
        o=d[f'{split}_obs']; ids=d[f'{split}_ids']
        if o.ndim not in (2,3): raise ValueError(f'{split}_obs must be [B,D] or [B,N,D]')
        if len(o)!=len(ids) or len(set(ids.tolist()))!=len(ids): raise ValueError(f'{split}: invalid or duplicate ids')
        if not np.isfinite(o).all(): raise ValueError(f'{split}: nonfinite observations')
        if require_images:
            im=d[f'{split}_images']
            if im.ndim!=4 or im.shape[1]!=3 or im.shape[2:]!=(32,32): raise ValueError('Expected RGB 32x32 CHW targets; do not resize silently')
            if len(im)!=len(ids) or not np.isfinite(im).all() or im.min()<0 or im.max()>1: raise ValueError(f'{split}: invalid image targets')
    sets=[set(d[f'{s}_ids'].tolist()) for s in ('train','val','test')]
    if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))): raise ValueError('Image identity leakage across splits')
    return d

def flatten_obs(x): return x.reshape(x.shape[0],-1)

class ConvDecoder(nn.Module):
    def __init__(self,d):
        super().__init__(); self.fc=nn.Sequential(nn.Linear(d,256*4*4),nn.GELU()); self.net=nn.Sequential(
            nn.Unflatten(1,(256,4,4)),nn.ConvTranspose2d(256,128,4,2,1),nn.GroupNorm(8,128),nn.GELU(),
            nn.ConvTranspose2d(128,64,4,2,1),nn.GroupNorm(8,64),nn.GELU(),
            nn.ConvTranspose2d(64,32,4,2,1),nn.GELU(),nn.Conv2d(32,3,3,padding=1),nn.Sigmoid())
    def forward(self,x):return self.net(self.fc(flatten_obs(x)))

class UNetDecoder(nn.Module):
    # Observation-conditioned multi-scale decoder with skip connections.
    def __init__(self,d):
        super().__init__(); self.fc=nn.Linear(d,128*4*4)
        self.up1=nn.ConvTranspose2d(128,96,4,2,1); self.up2=nn.ConvTranspose2d(96,64,4,2,1)
        self.up3=nn.ConvTranspose2d(64,32,4,2,1)
        self.skip1=nn.Conv2d(128,96,1); self.skip2=nn.Conv2d(96,64,1)
        self.out=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.GELU(),nn.Conv2d(32,3,3,padding=1),nn.Sigmoid())
    def forward(self,x):
        z=self.fc(flatten_obs(x)).reshape(-1,128,4,4)
        a=F.gelu(self.up1(z)+F.interpolate(self.skip1(z),scale_factor=2,mode='nearest'))
        b=F.gelu(self.up2(a)+F.interpolate(self.skip2(a),scale_factor=2,mode='nearest'))
        return self.out(F.gelu(self.up3(b)))

class Discriminator(nn.Module):
    def __init__(self,d):
        super().__init__(); self.c=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(64,128,4,2,1),nn.LeakyReLU(.2),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(128*4*4+d,128),nn.LeakyReLU(.2),nn.Linear(128,1))
    def forward(self,img,obs):return self.head(torch.cat((self.c(img),flatten_obs(obs)),1)).flatten()

def batches(x,y,batch,shuffle=False):
    ix=torch.randperm(len(x),device=x.device) if shuffle else torch.arange(len(x),device=x.device)
    for ids in ix.split(batch): yield x[ids],y[ids]

def mse_per_image(p,y):return ((p-y)**2).flatten(1).mean(1)

def evaluate_reconstruction(model,x,y,batch):
    model.eval(); errors=[]; psnr=[]
    with torch.no_grad():
        for a,b in batches(x,y,batch):
            p=model(a).clamp(0,1); e=mse_per_image(p,b); errors.extend(e.cpu().tolist()); psnr.extend((-10*torch.log10(e.clamp_min(1e-12))).cpu().tolist())
    return {'mse':float(np.mean(errors)),'psnr':float(np.mean(psnr)),'per_image_mse':errors,'per_image_psnr':psnr}

def train_reconstruction(args,d,kind):
    device=torch.device(args.device); X={s:torch.tensor(d[f'{s}_obs'],dtype=torch.float32,device=device) for s in ('train','val','test')}
    Y={s:torch.tensor(d[f'{s}_images'],dtype=torch.float32,device=device) for s in ('train','val','test')}
    dim=int(np.prod(X['train'].shape[1:])); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    records=[]
    for seed in args.seeds:
        seed_all(seed); gen=(UNetDecoder(dim) if kind in ('unet','gan') else ConvDecoder(dim)).to(device)
        disc=Discriminator(dim).to(device) if kind=='gan' else None
        go=torch.optim.Adam(gen.parameters(),lr=args.lr); do=torch.optim.Adam(disc.parameters(),lr=args.lr) if disc else None
        best=float('inf'); best_epoch=0; history=[]; checkpoint=out/f'{kind}_seed{seed}.pt'
        for epoch in range(1,args.epochs+1):
            gen.train(); disc.train() if disc else None; total=0.; n=0
            for a,b in batches(X['train'],Y['train'],args.batch,True):
                if disc:
                    with torch.no_grad(): fake=gen(a)
                    do.zero_grad(set_to_none=True)
                    dl=F.softplus(-disc(b,a)).mean()+F.softplus(disc(fake,a)).mean();dl.backward();do.step()
                go.zero_grad(set_to_none=True); pred=gen(a)
                loss=F.mse_loss(pred,b)
                if disc: loss=loss+args.adv_weight*F.softplus(-disc(pred,a)).mean()
                loss.backward();go.step();total+=float(loss.item())*len(a);n+=len(a)
            val=evaluate_reconstruction(gen,X['val'],Y['val'],args.batch)['mse']
            history.append({'epoch':epoch,'train_loss':total/n,'validation_mse':val})
            print(f'{kind} seed={seed} epoch={epoch}/{args.epochs} val_mse={val:.6f}',flush=True)
            if val<best:
                best=val;best_epoch=epoch;torch.save({'state_dict':gen.state_dict(),'epoch':epoch,'validation_mse':val},checkpoint)
        state=torch.load(checkpoint,map_location=device,weights_only=True);gen.load_state_dict(state['state_dict'])
        result=evaluate_reconstruction(gen,X['test'],Y['test'],args.batch)
        np.savez_compressed(out/f'{kind}_seed{seed}_per_image.npz',ids=d['test_ids'],mse=np.array(result.pop('per_image_mse')),psnr=np.array(result.pop('per_image_psnr')))
        records.append({'seed':seed,'best_epoch':best_epoch,'validation_mse':best,'test':result,'history':history,'checkpoint_sha256':digest(checkpoint)})
    (out/'report.json').write_text(json.dumps({'attack':kind,'source_sha256':digest(args.bundle.split('::')[0]),'results':records},indent=2))
    print('COMPLETE',out)

def auc_rank(y,score):
    # Tie-aware Mann-Whitney ROC-AUC, no sklearn dependency.
    y=np.asarray(y,dtype=np.int64); score=np.asarray(score,dtype=float)
    pos=int(y.sum()); neg=len(y)-pos
    if not pos or not neg:return None
    order=np.argsort(score,kind='mergesort'); sorted_s=score[order]; ranks=np.empty(len(y),float)
    i=0
    while i<len(y):
        j=i+1
        while j<len(y) and sorted_s[j]==sorted_s[i]:j+=1
        ranks[order[i:j]]=(i+j+1)/2.;i=j
    return float((ranks[y==1].sum()-pos*(pos+1)/2)/(pos*neg))

class AttributeMLP(nn.Module):
    def __init__(self,d,k):super().__init__();self.net=nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,k))
    def forward(self,x):return self.net(flatten_obs(x))

def attr_metrics(y,prob,threshold):
    ans=[]
    for j in range(y.shape[1]):
        t=y[:,j].astype(int); p=prob[:,j]; pred=p>=threshold[j]
        tp=np.sum(pred&(t==1));fn=np.sum(~pred&(t==1));tn=np.sum(~pred&(t==0));fp=np.sum(pred&(t==0))
        ba=float((tp/(tp+fn)+tn/(tn+fp))/2) if tp+fn and tn+fp else None
        ans.append({'attribute':j,'prevalence':float(t.mean()),'auc':auc_rank(t,p),'balanced_accuracy':ba})
    return ans

def train_attributes(args,d,kind):
    for s in ('train','val','test'):
        k=f'{s}_attributes'
        if k not in d:raise ValueError(f'{k} missing: independent private attribute labels required')
        a=d[k]
        if a.ndim!=2 or len(a)!=len(d[f'{s}_ids']) or not np.isin(a,[0,1]).all():raise ValueError(f'{k} must be binary [B,K]')
    if not (d['train_attributes'].shape[1]==d['val_attributes'].shape[1]==d['test_attributes'].shape[1]):raise ValueError('Attribute dimension mismatch')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False); device=torch.device(args.device)
    X={s:torch.tensor(d[f'{s}_obs'],dtype=torch.float32,device=device) for s in ('train','val','test')}
    Y={s:torch.tensor(d[f'{s}_attributes'],dtype=torch.float32,device=device) for s in ('train','val','test')}
    dim=int(np.prod(X['train'].shape[1:])); k=Y['train'].shape[1]; reports=[]
    for seed in args.seeds:
        seed_all(seed)
        if kind=='linear': model=nn.Linear(dim,k).to(device)
        else:model=AttributeMLP(dim,k).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=args.lr);best=float('inf'); checkpoint=out/f'{kind}_seed{seed}.pt';best_epoch=0
        for epoch in range(1,args.epochs+1):
            model.train()
            for a,b in batches(X['train'],Y['train'],args.batch,True):
                opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(model(flatten_obs(a) if kind=='linear' else a),b);loss.backward();opt.step()
            model.eval()
            with torch.no_grad():
                v=F.binary_cross_entropy_with_logits(model(flatten_obs(X['val']) if kind=='linear' else X['val']),Y['val']).item()
            if v<best:best=v;best_epoch=epoch;torch.save({'state_dict':model.state_dict(),'epoch':epoch},checkpoint)
            print(f'{kind} seed={seed} epoch={epoch}/{args.epochs} val_bce={v:.5f}',flush=True)
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['state_dict']);model.eval()
        with torch.no_grad():
            pv=torch.sigmoid(model(flatten_obs(X['val']) if kind=='linear' else X['val'])).cpu().numpy()
            pt=torch.sigmoid(model(flatten_obs(X['test']) if kind=='linear' else X['test'])).cpu().numpy()
        yt=d['val_attributes']; thresholds=[]
        for j in range(k):
            choices=np.linspace(.05,.95,19); scores=[]
            for th in choices:
                pred=pv[:,j]>=th; t=yt[:,j]==1
                scores.append((float((pred[t].mean()+(~pred[~t]).mean())/2) if t.any() and (~t).any() else -1))
            thresholds.append(float(choices[int(np.argmax(scores))]))
        metrics=attr_metrics(d['test_attributes'],pt,thresholds)
        np.savez_compressed(out/f'{kind}_seed{seed}_per_image.npz',ids=d['test_ids'],probabilities=pt,targets=d['test_attributes'])
        reports.append({'seed':seed,'best_epoch':best_epoch,'validation_bce':best,'thresholds':thresholds,'test_metrics':metrics,'checkpoint_sha256':digest(checkpoint)})
    (out/'report.json').write_text(json.dumps({'attack':kind,'source_sha256':digest(args.bundle.split('::')[0]),'results':reports},indent=2));print('COMPLETE',out)

def gradient_invert(args,d):
    # Explicit differentiable surrogate contract: TorchScript maps [B,3,32,32] -> observation [B,...].
    if not args.forward_model:raise ValueError('Gradient inversion requires --forward-model: audited frozen differentiable TorchScript observation surrogate')
    device=torch.device(args.device); forward=torch.jit.load(args.forward_model,map_location=device).eval()
    for p in forward.parameters():p.requires_grad_(False)
    obs=torch.tensor(d['test_obs'],dtype=torch.float32,device=device)
    images=torch.tensor(d['test_images'],dtype=torch.float32,device=device)
    if args.limit<=0:raise ValueError('--limit must be positive')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False); results=[]
    for idx in range(min(args.limit,len(obs))):
        target=obs[idx:idx+1]; best_loss=float('inf');best_image=None
        for restart in range(args.restarts):
            seed_all(args.seeds[0]+idx*1000+restart)
            z=torch.randn((1,3,32,32),device=device,requires_grad=True);opt=torch.optim.Adam([z],lr=args.lr)
            for step in range(args.steps):
                opt.zero_grad(set_to_none=True); x=torch.sigmoid(z);pred=forward(x)
                if isinstance(pred,(tuple,list)):raise ValueError('Forward surrogate must return only attacker-observable tensor')
                if pred.shape!=target.shape:raise ValueError(f'Surrogate shape {tuple(pred.shape)} != observation {tuple(target.shape)}')
                loss=F.mse_loss(pred,target)+args.tv_weight*((x[:,:,:,1:]-x[:,:,:,:-1]).abs().mean()+(x[:,:,1:,:]-x[:,:,:-1,:]).abs().mean())
                loss.backward();opt.step()
            with torch.no_grad():
                candidate=torch.sigmoid(z);fit=F.mse_loss(forward(candidate),target).item()
                if fit<best_loss:best_loss=fit;best_image=candidate.detach().clone()
        err=mse_per_image(best_image,images[idx:idx+1]).item()
        results.append({'id':str(d['test_ids'][idx]),'observation_fit':best_loss,'mse':err,'psnr':-10*math.log10(max(err,1e-12))})
        print(f'gradient image={idx+1} mse={err:.6f} obs_fit={best_loss:.6f}',flush=True)
    (out/'report.json').write_text(json.dumps({'attack':'gradient','source_sha256':digest(args.bundle.split('::')[0]),'surrogate_sha256':digest(args.forward_model),'note':'Surrogate-gradient inversion; verify surrogate fidelity against exact frozen observations separately','results':results},indent=2));print('COMPLETE',out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--attack',choices=['conv','unet','gan','linear','mlp','gradient'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--epochs',type=int,default=40);p.add_argument('--batch',type=int,default=128);p.add_argument('--lr',type=float,default=.0003);p.add_argument('--adv-weight',type=float,default=.01)
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--forward-model');p.add_argument('--steps',type=int,default=500);p.add_argument('--restarts',type=int,default=5);p.add_argument('--limit',type=int,default=100);p.add_argument('--tv-weight',type=float,default=.0001)
    a=p.parse_args()
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA required but unavailable; no silent CPU fallback')
    if Path(a.output).exists():raise FileExistsError(f'Refusing to overwrite existing output: {a.output}')
    if a.epochs<1 or a.batch<1 or a.steps<1 or a.restarts<1:raise ValueError('Positive epochs/batch/steps/restarts required')
    d=load_bundle(a.bundle,require_images=a.attack not in ('linear','mlp'))
    if a.attack in ('conv','unet','gan'):train_reconstruction(a,d,a.attack)
    elif a.attack in ('linear','mlp'):train_attributes(a,d,a.attack)
    else:gradient_invert(a,d)
if __name__=='__main__':main()
