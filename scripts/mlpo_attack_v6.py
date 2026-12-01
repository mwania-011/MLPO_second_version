"""Matched image-disjoint reconstruction evaluation; state-disjoint stress test separate."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scripts.mlpo_attack_v5 import Decoder, load_data, measure, seed_everything, sha
from scripts.mlpo_v5_real_multirelease import state_keys

def split_indices(train_states, val_states, protocol, seed=71017, min_size=32):
    train_keys=set(state_keys(train_states)); keys=state_keys(val_states)
    if train_keys.intersection(keys):
        raise RuntimeError('Train/validation state collision')
    groups={}
    for i,k in enumerate(keys): groups.setdefault(k,[]).append(i)
    if protocol=='matched':
        # Stratify by state; identical image IDs for all channels and attack seeds.
        rng=np.random.default_rng(seed); a=[];b=[]
        for k in sorted(groups, key=repr):
            g=np.asarray(groups[k],dtype=int);rng.shuffle(g)
            if len(g)==1:
                # Singleton groups cannot be shared; allocate deterministically.
                (a if len(a)<=len(b) else b).extend(g.tolist())
            else:
                cut=len(g)//2
                a.extend(g[:cut].tolist());b.extend(g[cut:].tolist())
        state_disjoint=False
    elif protocol=='state_stress':
        ordered=sorted(groups,key=lambda k:(-len(groups[k]),hashlib.sha256((str(seed)+repr(k)).encode()).hexdigest()))
        a=list(groups[ordered[0]]);b=[i for k in ordered[1:] for i in groups[k]]
        state_disjoint=True
    else:raise ValueError(protocol)
    a.sort();b.sort()
    if len(a)<min_size or len(b)<min_size:raise RuntimeError('Too few independent samples')
    if set(a)&set(b) or set(a)|set(b)!=set(range(len(keys))):raise RuntimeError('Image partition invalid')
    sa={keys[i] for i in a};sb={keys[i] for i in b}
    if state_disjoint and sa&sb:raise RuntimeError('State leakage')
    return a,b,{'protocol':protocol,'selection_count':len(a),'evaluation_count':len(b),'validation_unique_states':len(groups),'selection_unique_states':len(sa),'evaluation_unique_states':len(sb),'selection_evaluation_state_disjoint':state_disjoint,'dominant_validation_state_count':max(map(len,groups.values())),'split_seed':seed}

def train(args):
    seed_everything(args.seed)
    source=Path(args.source);sidecar=Path(args.sidecar)
    b,xt,xv,yt,yv=load_data(source,sidecar,args.condition,args.releases)
    selection,evaluation,split=split_indices(b['channels']['train']['states'],b['channels']['val']['states'],args.protocol,args.split_seed)
    val_ids=b['channels']['val']['ids']; train_ids=b['channels']['train']['ids']
    selection_ids=[val_ids[i] for i in selection];eval_ids=[val_ids[i] for i in evaluation]
    if set(selection_ids)&set(eval_ids) or set(train_ids)&set(eval_ids):raise RuntimeError('ID leakage')
    if args.condition=='unprotected' and xv.shape[1]!=1:raise RuntimeError('Unprotected control must have exactly one observation')
    if args.condition!='unprotected' and xv.shape[1]!=args.releases:raise RuntimeError('Release count mismatch')
    if args.condition=='unprotected' and xv.shape[-1]!=64:raise RuntimeError('Unprotected features must be 64D')
    info={**split,'condition':args.condition,'releases':1 if args.condition=='unprotected' else args.releases,'aggregation':args.aggregation,'seed':args.seed,'train_count':len(xt),'source_sha256':sha(source),'sidecar_sha256':sha(sidecar),'official_test_accessed':False,'evaluation_ids_sha256':hashlib.sha256(json.dumps(eval_ids,sort_keys=True,default=str).encode()).hexdigest(),'selection_ids_sha256':hashlib.sha256(json.dumps(selection_ids,sort_keys=True,default=str).encode()).hexdigest()}
    print(json.dumps(info,indent=2),flush=True)
    if args.preflight:return
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    stem=f'{args.protocol}_{args.aggregation}_{args.condition}_N{args.releases}_seed{args.seed}'
    result=out/(stem+'.json'); checkpoint=out/(stem+'.pt')
    if result.exists() or checkpoint.exists():raise FileExistsError(f'Refusing overwrite: {stem}')
    device=torch.device(args.device); model=Decoder(xt.shape[-1],args.aggregation).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=0.0001)
    train_idx=torch.arange(len(xt))
    if args.train_limit:train_idx=train_idx[:args.train_limit]
    if len(train_idx)<16:raise RuntimeError('Insufficient training data')
    best=float('inf');weights=None;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();gen=torch.Generator().manual_seed(args.seed*1009+epoch)
        order=train_idx[torch.randperm(len(train_idx),generator=gen)]
        total=0.
        for ids in order.split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(model(xt[ids].to(device)),yt[ids].to(device))
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();opt.step();total+=float(loss.item())*len(ids)
        selection_mse=float(np.mean(measure(model,xv,yv,selection,device,args.batch_size)))
        history.append({'epoch':epoch,'train_mse':total/len(train_idx),'selection_mse':selection_mse})
        print(f'{stem} epoch {epoch}/{args.epochs}: train={total/len(train_idx):.6f} selection={selection_mse:.6f}',flush=True)
        if selection_mse<best:
            best=selection_mse;best_epoch=epoch;weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights)
    errors=measure(model,xv,yv,evaluation,device,args.batch_size)
    mean_image=yt[train_idx].mean(0,keepdim=True)
    baseline=((yv[evaluation]-mean_image)**2).flatten(1).mean(1).tolist()
    payload={'schema':'mlpo-v6-matched-reconstruction-v1','protocol':info,'best_epoch':best_epoch,'selection_mse':best,'evaluation_mse':float(np.mean(errors)),'uninformed_mean_image_mse':float(np.mean(baseline)),'attacker_beats_mean_image':float(np.mean(errors))<float(np.mean(baseline)),'evaluation_ids':eval_ids,'per_image_mse':errors,'per_image_uninformed_mse':baseline,'history':history,'warning':'State-disjoint stress results are distribution-shift diagnostics, not primary privacy estimates' if args.protocol=='state_stress' else 'Image-disjoint; validation states may overlap between selection and evaluation'}
    # Atomic no-overwrite artifacts; preflight refuses existing files.
    with checkpoint.open('xb') as f:torch.save({'state_dict':weights,'protocol':info,'best_epoch':best_epoch},f)
    with result.open('x',encoding='utf-8') as f:json.dump(payload,f,indent=2)
    print(json.dumps({'report':str(result),'evaluation_mse':payload['evaluation_mse'],'baseline_mse':payload['uninformed_mean_image_mse']},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    for key in ('source','sidecar','output-dir','condition'):p.add_argument('--'+key,required=True)
    p.add_argument('--protocol',choices=['matched','state_stress'],default='matched')
    p.add_argument('--aggregation',choices=['mean','deepsets','attention'],default='deepsets')
    p.add_argument('--releases',type=int,default=10);p.add_argument('--seed',type=int,default=20261018)
    p.add_argument('--split-seed',type=int,default=71017);p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=128);p.add_argument('--train-limit',type=int,default=0)
    p.add_argument('--device',default='cuda');p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    if a.condition not in ('unprotected','v5_public','known_mask'):p.error('Unknown condition')
    if min(a.epochs,a.batch_size,a.releases)<1:p.error('Invalid numeric argument')
    if a.device.startswith('cuda') and not torch.cuda.is_available():p.error('CUDA unavailable')
    train(a)
if __name__=='__main__':main()
