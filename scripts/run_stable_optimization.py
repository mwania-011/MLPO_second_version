"""Validation-only MLPO stability search; never selects on official test."""
import argparse, copy, csv, hashlib, json, math, random, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
from training.data import build_loaders
from training.train_stage_c_bounded import (ProtectedModel, module_gradient_norms,
    representation_diagnostics, isolated_diagnostic_rng)
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from mlpo_v5.checkpoint_utility_t2 import verify_config

HASH='8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def load(path,device):
 ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config']
 m=ProtectedModel(encoder_from_classifier(make_resnet18()),RepresentationAdapter(),
   MLPOOperator(matrix_seed=int(cfg['matrix_seed'])),Receiver(hidden=int(cfg.get('receiver_hidden',512))))
 m.adapter_bound=float(cfg['adapter_bound']);m.adapter_tanh_temperature=float(cfg['adapter_tanh_temperature'])
 m.load_state_dict(ck['model'],strict=True);m.to(device);verify_config(cfg,m)
 if abs(m.adapter_tanh_temperature-2)>1e-8:raise RuntimeError('T=2 expected')
 return m,cfg

def evaluation(model,loader,device,seed,releases):
 model.eval();n=ok=0;loss=0.
 with isolated_diagnostic_rng(device):
  with torch.no_grad():
   for r in range(releases):
    g=torch.Generator(device='cpu').manual_seed(seed+1009*r)
    for x,y in loader:
     x=x.to(device);y=y.to(device);logits=model(x,noise_generator=g)
     loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
     ok+=int((logits.argmax(1)==y).sum());n+=len(y)
 return {'accuracy':ok/n,'loss':loss/n,'observations':n,'releases':releases}

def step_epoch(m,loader,optimizer,device,clip,probe):
 m.train();m.encoder.eval()
 for layer in m.encoder.modules():
  if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
 n=steps=clipped=0;loss_total=0.;grads={'adapter':0.,'receiver':0.};sat=0.;pre_rms=0.
 for x,y in loader:
  x=x.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
  with torch.no_grad():features=m.encoder(x)
  raw=m.adapter(features)
  h=m.adapter_bound*torch.tanh(raw/(m.adapter_bound*m.adapter_tanh_temperature))
  logits=m.receiver(m.operator(h)) # fresh exact noise, backward-only surrogate
  loss=nn.functional.cross_entropy(logits,y)
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
  loss.backward();norms=module_gradient_norms(m)
  for k in grads:grads[k]+=norms[k]
  active=[p for p in m.parameters() if p.grad is not None]
  norm=float(nn.utils.clip_grad_norm_(active,clip,error_if_nonfinite=True))
  clipped+=norm>clip;optimizer.step()
  n+=len(y);steps+=1;loss_total+=loss.detach().item()*len(y)
  with torch.no_grad():
   small=raw[:min(8,len(raw))].detach();scaled=small/(m.adapter_bound*m.adapter_tanh_temperature)
   sat+=(torch.tanh(scaled).abs()>=.95).float().mean().item()
   pre_rms+=scaled.square().mean().sqrt().item()
 return {'train_loss':loss_total/n,'clip_fraction':clipped/steps,
         'adapter_grad_norm':grads['adapter']/steps,'receiver_grad_norm':grads['receiver']/steps,
         'saturation_fraction':sat/steps,'normalized_pre_tanh_rms':pre_rms/steps}

def run_phase(m,tr,va,device,out,seed,args,mode,start_state):
 m.load_state_dict(start_state,strict=True)
 for p in m.encoder.parameters():p.requires_grad_(False)
 for p in m.adapter.parameters():p.requires_grad_(mode!='control')
 for p in m.receiver.parameters():p.requires_grad_(True)
 if mode=='control':a_lr=0.
 elif mode=='lr1e-6' or mode=='gradual':a_lr=1e-6
 elif mode=='lr1e-7':a_lr=1e-7
 else:raise ValueError(mode)
 opt=torch.optim.AdamW([{'params':m.receiver.parameters(),'lr':args.finetune_receiver_lr},
   {'params':m.adapter.parameters(),'lr':a_lr}],weight_decay=args.weight_decay)
 best=(-1.,float('inf'));bad=0;history=[];best_epoch=0
 for epoch in range(1,args.finetune_epochs+1):
  factor=min(1.,epoch/max(1,args.transition_warmup))*(.05+.95*.5*(1+math.cos(math.pi*(epoch-1)/args.finetune_epochs)))
  for group,base in zip(opt.param_groups,[args.finetune_receiver_lr,a_lr]):group['lr']=base*factor
  # Gradual unfreezing: freeze first adapter Linear layer for first 10 fine-tuning epochs.
  if mode=='gradual':
   for name,p in m.adapter.named_parameters():
    p.requires_grad_(not (epoch<=10 and ('net.0.' in name or 'layers.0.' in name)))
  stats=step_epoch(m,tr,opt,device,args.clip,None)
  v=evaluation(m,va,device,seed+800000,args.val_releases)
  improved=v['accuracy']>best[0]+1e-12 or (abs(v['accuracy']-best[0])<1e-12 and v['loss']<best[1])
  if improved:
   best=(v['accuracy'],v['loss']);bad=0;best_epoch=epoch
   torch.save({'model':copy.deepcopy(m.state_dict()),'validation':v,'phase':mode,
      'epoch':epoch,'source_sha256':HASH},out/'best.pt')
  else:bad+=1
  row={'epoch':epoch,'mode':mode,**stats,'validation':v,
       'lr_receiver':opt.param_groups[0]['lr'],'lr_adapter':opt.param_groups[1]['lr']}
  history.append(row);write(out/'history.json',history)
  print(json.dumps({'phase':mode,'seed':seed,'best_epoch':best_epoch,**row}),flush=True)
  if bad>=args.patience:break
 return {'mode':mode,'best_epoch':best_epoch,'validation_accuracy':best[0],
         'validation_loss':best[1],'epochs_run':len(history)}

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--checkpoint',required=True);p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
 p.add_argument('--device',default='cuda');p.add_argument('--split-seed',type=int,default=20261017)
 p.add_argument('--training-seeds',type=int,nargs='+',default=[20261017,20261018,20261019])
 p.add_argument('--batch-size',type=int,default=128);p.add_argument('--workers',type=int,default=0)
 p.add_argument('--receiver-epochs',type=int,default=10);p.add_argument('--finetune-epochs',type=int,default=90)
 p.add_argument('--transition-warmup',type=int,default=10);p.add_argument('--patience',type=int,default=20)
 p.add_argument('--receiver-lr',type=float,default=1e-4);p.add_argument('--finetune-receiver-lr',type=float,default=1e-5)
 p.add_argument('--weight-decay',type=float,default=5e-4);p.add_argument('--clip',type=float,default=1.)
 p.add_argument('--val-releases',type=int,default=3);p.add_argument('--test-releases',type=int,default=3)
 p.add_argument('--smoke',action='store_true');p.add_argument('--audit-only',action='store_true')
 args=p.parse_args()
 if sha(args.checkpoint)!=HASH:raise RuntimeError('Frozen source SHA256 mismatch')
 if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if args.smoke:args.receiver_epochs=1;args.finetune_epochs=2;args.training_seeds=args.training_seeds[:1]
 root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
 dev=torch.device(args.device)
 revision=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
 write(root/'manifest.json',{'args':vars(args),'source_sha256':HASH,'git_revision':revision,
    'split_seed_fixed_across_runs':True,'official_test_selection_prohibited':True})
 # Gradient audit on the exact surrogate, not an invalid finite difference through modular rounding.
 seed_all(args.training_seeds[0]);model,cfg=load(args.checkpoint,dev)
 h=torch.randn(2,64,device=dev,requires_grad=True)
 z=model.operator(h);z.sum().backward()
 expected=model.operator.beta*model.operator.gamma*model.operator.M.T.to(dev)
 if not torch.isfinite(h.grad).all() or not torch.allclose(h.grad,expected.sum(dim=1).expand_as(h),atol=1e-5):
  raise RuntimeError('Operator STE gradient audit failed')
 write(root/'gradient_audit.json',{'passed':True,'note':'Exact forward is discrete; surrogate backward checked analytically.'})
 if args.audit_only:return
 all_rows=[]
 for seed in args.training_seeds:
  seed_all(seed);out=root/f'seed_{seed}';out.mkdir()
  m,cfg=load(args.checkpoint,dev)
  tr,va,te=build_loaders(args.data_root,args.split_seed,args.batch_size,args.workers,
                         split_dir=out/'splits',download=False)
  for p in m.encoder.parameters():p.requires_grad_(False)
  for p in m.adapter.parameters():p.requires_grad_(False)
  opt=torch.optim.AdamW(m.receiver.parameters(),lr=args.receiver_lr,weight_decay=args.weight_decay)
  warm_best=(-1.,float('inf'));warm_state=None;warm_epoch=0;warm_history=[]
  for epoch in range(1,args.receiver_epochs+1):
   opt.param_groups[0]['lr']=args.receiver_lr*min(1.,epoch/min(5,args.receiver_epochs))
   stats=step_epoch(m,tr,opt,dev,args.clip,None)
   v=evaluation(m,va,dev,seed+700000,args.val_releases)
   if v['accuracy']>warm_best[0]+1e-12 or (abs(v['accuracy']-warm_best[0])<1e-12 and v['loss']<warm_best[1]):
    warm_best=(v['accuracy'],v['loss']);warm_state=copy.deepcopy(m.state_dict());warm_epoch=epoch
   warm_history.append({'epoch':epoch,**stats,'validation':v})
   print(json.dumps({'seed':seed,'phase':'receiver_warmup','epoch':epoch,**stats,'validation':v}),flush=True)
  torch.save({'model':warm_state,'best_epoch':warm_epoch,'validation_accuracy':warm_best[0]},out/'receiver_warmup_best.pt')
  write(out/'receiver_warmup_history.json',warm_history)
  candidates=[]
  for mode in ['control','lr1e-6','lr1e-7','gradual']:
   d=out/mode;d.mkdir()
   seed_all(seed+100) # matched stochastic schedule for variants
   tr.generator.manual_seed(seed+100) # reset DataLoader shuffle order for every variant
   result=run_phase(m,tr,va,dev,d,seed,args,mode,warm_state)
   candidates.append(result)
  chosen=max(candidates,key=lambda x:(x['validation_accuracy'],-x['validation_loss']))
  selected=out/chosen['mode']/'best.pt';state=torch.load(selected,map_location='cpu',weights_only=False)['model']
  m.load_state_dict(state,strict=True)
  # Official test is called only here, after validation-only selection.
  test=evaluation(m,te,dev,seed+5000,args.test_releases)
  result={'seed':seed,'split_seed':args.split_seed,'selected':chosen,'candidates':candidates,
          'official_test':test,'selected_checkpoint':str(selected)}
  write(out/'result.json',result)
  all_rows.append({'seed':seed,'split_seed':args.split_seed,'chosen':chosen['mode'],
                   'best_epoch':chosen['best_epoch'],'val_accuracy':chosen['validation_accuracy'],
                   'test_accuracy':test['accuracy'],'selected_checkpoint':str(selected)})
  write(root/'summary.json',all_rows)
 with (root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
 if sha(args.checkpoint)!=HASH:raise RuntimeError('Frozen checkpoint modified')
 print(json.dumps({'status':'UTILITY_COMPLETE','source_unchanged':True,'summary':all_rows},indent=2),flush=True)
if __name__=='__main__':main()
