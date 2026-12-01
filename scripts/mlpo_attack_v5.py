"""MLPO v5 independent-evaluation reconstruction benchmark. No official-test access."""
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.mlpo_v5_real_multirelease import state_keys
from scripts.mlpo_attack_resistance_matched_v2 import Generator, ReleaseEncoder

class DeepSets(nn.Module):
    def __init__(self,d,hidden=128):
        super().__init__(); self.phi=nn.Sequential(nn.Linear(d,hidden),nn.GELU(),nn.Linear(hidden,hidden),nn.GELU());self.rho=nn.Sequential(nn.Linear(hidden*2,hidden),nn.GELU())
    def forward(self,x):
        z=self.phi(x.float());return self.rho(torch.cat((z.mean(1),z.amax(1)),dim=-1))
class Attention(nn.Module):
    def __init__(self,d,hidden=128):
        super().__init__();self.phi=nn.Sequential(nn.Linear(d,hidden),nn.GELU());self.score=nn.Linear(hidden,1);self.rho=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU())
    def forward(self,x):
        z=self.phi(x.float());w=self.score(z).softmax(1);return self.rho((z*w).sum(1))
class Decoder(nn.Module):
    def __init__(self,d,aggregation='deepsets'):
        super().__init__();self.encoder={'mean':ReleaseEncoder,'deepsets':DeepSets,'attention':Attention}[aggregation](d);self.decoder=Generator()
    def forward(self,x):return self.decoder(self.encoder(x))

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def seed_everything(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)

def strict_split(train_states, val_states, seed):
    """Deterministic, state-disjoint diagnostic partition."""
    import hashlib

    train_keys = set(state_keys(train_states))
    keys = state_keys(val_states)

    if train_keys.intersection(keys):
        raise RuntimeError("Training/validation state overlap")

    groups = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)

    if len(groups) < 2:
        raise RuntimeError("Insufficient validation states")

    def tie_break(key):
        return hashlib.sha256(
            (str(seed) + ":" + repr(key)).encode("utf-8")
        ).hexdigest()

    ordered = sorted(
        groups,
        key=lambda key: (-len(groups[key]), tie_break(key))
    )

    # Dominant state is reserved for checkpoint selection.
    selection = list(groups[ordered[0]])

    # Remaining states form an independent evaluation subset.
    evaluation = [
        index
        for key in ordered[1:]
        for index in groups[key]
    ]

    if len(selection) < 32 or len(evaluation) < 32:
        raise RuntimeError(
            "State-disjoint partitions cannot satisfy "
            "the 32-image minimum"
        )

    selection_keys = {keys[i] for i in selection}
    evaluation_keys = {keys[i] for i in evaluation}

    if not selection_keys.isdisjoint(evaluation_keys):
        raise RuntimeError("Selection/evaluation state overlap")

    if not set(selection).isdisjoint(evaluation):
        raise RuntimeError("Selection/evaluation image overlap")

    if len(selection) + len(evaluation) != len(keys):
        raise RuntimeError("Incomplete validation partition")

    return selection, evaluation, len(groups)

def load_data(source,sidecar,condition,releases):
    # Local, frozen, trusted research artifacts only.
    b=torch.load(source,map_location='cpu',weights_only=True)
    if b.get('official_test_accessed') is not False:raise RuntimeError('Source must be train-only')
    c=b['channels']; tr=c['train'];va=c['val']
    for part in (tr,va):
        if len(part['ids'])!=len(part['images']) or len(set(part['ids']))!=len(part['ids']):raise RuntimeError('Invalid IDs')
    if set(tr['ids'])&set(va['ids']):raise RuntimeError('Train/validation image ID overlap')
    if condition in ('unprotected','encoder512'):
        s=torch.load(sidecar,map_location='cpu',weights_only=True)
        if s['source_sha256']!=sha(source) or s['checkpoint_sha256']!=b['checkpoint_sha256']:raise RuntimeError('Sidecar provenance mismatch')
        for split in ('train','val'):
            if s['channels'][split]['ids']!=c[split]['ids']:raise RuntimeError('Sidecar ID mismatch')
        key='features' if condition=='unprotected' else 'encoder_features_512'
        xt=s['channels']['train'][key].float().unsqueeze(1);xv=s['channels']['val'][key].float().unsqueeze(1)
    else:
        for part in (tr,va):
            if condition not in part or part[condition].shape[1]<releases:raise RuntimeError('Insufficient releases')
        xt=tr[condition][:,:releases].float();xv=va[condition][:,:releases].float()
    yt=tr['images'].float();yv=va['images'].float()
    if yt.max()>1:yt=yt/255.
    if yv.max()>1:yv=yv/255.
    for x in (xt,xv,yt,yv):
        if not torch.isfinite(x).all():raise RuntimeError('Nonfinite input')
    if yt.min()<0 or yt.max()>1 or yv.min()<0 or yv.max()>1:raise RuntimeError('Invalid RGB range')
    if xt.ndim!=3 or xv.ndim!=3 or yt.shape[1:]!=(3,32,32):raise RuntimeError('Unexpected shapes')
    return b,xt,xv,yt,yv

@torch.no_grad()
def measure(model,x,y,indices,device,batch):
    model.eval();allerr=[]
    for chunk in torch.as_tensor(indices,dtype=torch.long).split(batch):
        pred=model(x[chunk].to(device));truth=y[chunk].to(device)
        allerr.extend(((pred-truth).square().flatten(1).mean(1)).cpu().tolist())
    return allerr

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--sidecar',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--condition',choices=['unprotected','encoder512','v5_public','known_mask'],required=True);p.add_argument('--releases',type=int,default=10);p.add_argument('--aggregation',choices=['mean','deepsets','attention'],default='deepsets');p.add_argument('--seed',type=int,default=20261018);p.add_argument('--split-seed',type=int,default=71017);p.add_argument('--epochs',type=int,default=40);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--train-limit',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.releases<1:raise ValueError('Invalid configuration')
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    seed_everything(a.seed)
    b,xt,xv,yt,yv=load_data(a.source,a.sidecar,a.condition,a.releases)
    selection,evaluation,ngroups=strict_split(b['channels']['train']['states'],b['channels']['val']['states'],a.split_seed)
    if len(evaluation)<32 or len(selection)<32:raise RuntimeError('Independent state-disjoint subsets too small for evaluation')
    tr_idx=torch.arange(len(xt))
    if a.train_limit:tr_idx=tr_idx[:a.train_limit]
    if len(tr_idx)<16:raise RuntimeError('Too few training samples')
    info={'train':len(tr_idx),'checkpoint_selection':len(selection),'untouched_evaluation':len(evaluation),'validation_unique_states':ngroups,'condition':a.condition,'observation_shape':list(xt.shape[1:]),'source_sha256':sha(a.source),'sidecar_sha256':sha(a.sidecar),'official_test_accessed':False,'selection_and_evaluation_state_disjoint':True,'note':'State-group split may be highly imbalanced; inspect counts before training'}
    print(json.dumps(info,indent=2),flush=True)
    if a.preflight:return
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    stem=f'supervised_{a.aggregation}_{a.condition}_N{a.releases}_seed{a.seed}'
    result=out/(stem+'.json');checkpoint=out/(stem+'.pt')
    if result.exists() or checkpoint.exists():raise FileExistsError('Existing experiment; refusing overwrite')
    model=Decoder(xt.shape[-1],a.aggregation).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=0.0001)
    best=float('inf');weights=None;history=[]
    # Evaluation partition is not accessed during training or checkpoint selection.
    for epoch in range(1,a.epochs+1):
        model.train();order=tr_idx[torch.randperm(len(tr_idx),generator=torch.Generator().manual_seed(a.seed*1009+epoch))];loss_sum=0.
        for ids in order.split(a.batch_size):
            z=xt[ids].to(a.device);target=yt[ids].to(a.device);optimizer.zero_grad(set_to_none=True)
            loss=F.mse_loss(model(z),target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();optimizer.step();loss_sum+=loss.item()*len(ids)
        selection_mse=float(np.mean(measure(model,xv,yv,selection,a.device,a.batch_size)))
        history.append({'epoch':epoch,'train_mse':loss_sum/len(tr_idx),'selection_mse':selection_mse})
        print(f'{stem} epoch {epoch}/{a.epochs} train={loss_sum/len(tr_idx):.6f} selection={selection_mse:.6f}',flush=True)
        if selection_mse<best:
            best=selection_mse;best_epoch=epoch;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights)
    errors=measure(model,xv,yv,evaluation,a.device,a.batch_size)
    mean_image=yt.mean(0,keepdim=True)
    baseline=((yv[evaluation]-mean_image)**2).flatten(1).mean(1).tolist()
    payload={'schema':'mlpo-v5-independent-reconstruction-v1','protocol':info,'attack':'supervised_convolutional_decoder','aggregation':a.aggregation,'seed':a.seed,'best_epoch':best_epoch,'selection_mse':best,'evaluation_mse':float(np.mean(errors)),'uninformed_mean_image_mse':float(np.mean(baseline)),'attacker_beats_mean_image':float(np.mean(errors))<float(np.mean(baseline)),'evaluation_ids':[b['channels']['val']['ids'][i] for i in evaluation],'per_image_mse':errors,'per_image_uninformed_mse':baseline,'history':history}
    with checkpoint.open('xb') as f:torch.save({'state_dict':weights,'protocol':info,'best_epoch':best_epoch},f)
    with result.open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2)
    print(json.dumps({'report':str(result),'evaluation_mse':payload['evaluation_mse'],'uninformed_mean_image_mse':payload['uninformed_mean_image_mse'],'attacker_beats_mean_image':payload['attacker_beats_mean_image']},indent=2))
if __name__=='__main__':main()
