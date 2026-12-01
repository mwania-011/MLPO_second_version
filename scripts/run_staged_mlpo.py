"""Auditable staged T2 fine-tuning with validation-only selection and optional matched public-channel reconstruction."""
import argparse, copy, csv, hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from training.data import build_loaders, MEAN, STD
from training.train_stage_c_bounded import ProtectedModel
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from mlpo_v5.checkpoint_utility_t2 import verify_config
from security_evaluation.observation_export_r2 import release_triplet

EXPECTED='8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74'
def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def seed_all(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def evaluate(model,loader,device,seed,releases):
 model.eval();n=correct=0;loss=0.
 with torch.no_grad():
  for r in range(releases):
   gen=torch.Generator(device='cpu').manual_seed(seed+1009*r)
   for x,y in loader:
    x=x.to(device);y=y.to(device);pred=model(x,noise_generator=gen)
    loss+=nn.functional.cross_entropy(pred,y,reduction='sum').item();correct+=(pred.argmax(1)==y).sum().item();n+=len(y)
 return {'accuracy':correct/n,'loss':loss/n,'n':n,'releases':releases}
def load_stage_c_t2(path,device):
 ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config']
 enc=encoder_from_classifier(make_resnet18());adapter=RepresentationAdapter()
 op=MLPOOperator(matrix_seed=int(cfg['matrix_seed']))
 receiver=Receiver(hidden=int(cfg.get('receiver_hidden',512)))
 model=ProtectedModel(enc,adapter,op,receiver)
 model.adapter_bound=float(cfg['adapter_bound'])
 model.adapter_tanh_temperature=float(cfg['adapter_tanh_temperature'])
 model.load_state_dict(ck['model'],strict=True)
 model.to(device).eval();verify_config(cfg,model)
 return model,cfg

def train(args,seed,out,device):
 seed_all(seed)
 model,cfg=load_stage_c_t2(args.checkpoint,device)
 train_loader,val_loader,test_loader=build_loaders(args.data_root,seed,args.batch_size,args.workers,split_dir=out/'splits',download=False)
 for p in model.encoder.parameters():p.requires_grad_(False)
 for p in model.adapter.parameters():p.requires_grad_(False)
 for p in model.receiver.parameters():p.requires_grad_(True)
 opt=torch.optim.AdamW([{'params':model.receiver.parameters(),'lr':args.receiver_lr},{'params':model.adapter.parameters(),'lr':args.adapter_lr}],weight_decay=5e-4)
 best_acc=-1.;best_loss=float('inf');best_epoch=0;bad=0;history=[]
 for epoch in range(1,args.epochs+1):
  adapter_active=epoch>args.receiver_only_epochs
  for p in model.adapter.parameters():p.requires_grad_(adapter_active)
  warm=min(1.,epoch/args.warmup_epochs);decay=.05+.95*.5*(1+math.cos(math.pi*(epoch-1)/args.epochs))
  for g,base in zip(opt.param_groups,(args.receiver_lr,args.adapter_lr)):g['lr']=base*warm*decay
  model.train();model.encoder.eval()
  total=seen=clipped=steps=0; saturation=0.;grad_sum=0.
  for x,y in train_loader:
   x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True)
   # Model.forward invokes exact integer MLPO operator with new noise each batch.
   logits=model(x);loss=nn.functional.cross_entropy(logits,y)
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
   loss.backward();params=[p for p in model.parameters() if p.grad is not None]
   gn=float(torch.nn.utils.clip_grad_norm_(params,args.clip,error_if_nonfinite=True));grad_sum+=gn;clipped+=int(gn>args.clip)
   opt.step();total+=float(loss.detach())*len(y);seen+=len(y);steps+=1
   with torch.no_grad():
    raw=model.adapter(model.encoder(x[:8]));sat=(torch.tanh(raw/(float(model.adapter_bound)*2)).abs()>=.95).float().mean().item();saturation+=sat
  v=evaluate(model,val_loader,device,seed+700000,args.val_releases)
  improved=v['accuracy']>best_acc+1e-12 or (abs(v['accuracy']-best_acc)<1e-12 and v['loss']<best_loss)
  if improved:
   best_acc=v['accuracy'];best_loss=v['loss'];best_epoch=epoch;bad=0
   torch.save({'model':model.state_dict(),'epoch':epoch,'validation':v,'source_sha256':EXPECTED,'config':cfg},out/'best.pt')
  else:bad+=1
  row={'epoch':epoch,'train_loss':total/seen,'val_accuracy':v['accuracy'],'val_loss':v['loss'],'adapter_unfrozen':adapter_active,'clip_fraction':clipped/steps,'gradient_norm_mean_preclip':grad_sum/steps,'tanh_saturation_fraction':saturation/steps,'lr_receiver':opt.param_groups[0]['lr'],'lr_adapter':opt.param_groups[1]['lr'],'best_epoch':best_epoch}
  history.append(row);write(out/'history.json',history);print(json.dumps({'seed':seed,**row}),flush=True)
  if bad>=args.patience and adapter_active:break
 best=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(best['model']);model.eval()
 result={'seed':seed,'best_epoch':best_epoch,'best_validation_accuracy':best_acc,'official_test':evaluate(model,test_loader,device,seed+5000,args.test_releases)}
 write(out/'utility.json',result)
 return model,result,train_loader,val_loader,test_loader

class Decoder(nn.Module):
 def __init__(self):
  super().__init__();self.layers=nn.Sequential(nn.Linear(64,512),nn.ReLU(),nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,3072),nn.Sigmoid())
 def forward(self,z):return self.layers(z).view(-1,3,32,32)

def observe(model,loader,device,seed,limit):
 model.eval();obs={'v4_public':[],'v5_public':[]};targets=[];gen=torch.Generator(device='cpu').manual_seed(seed)
 mean=torch.tensor(MEAN).view(1,3,1,1);std=torch.tensor(STD).view(1,3,1,1)
 with torch.no_grad():
  for x,_ in loader:
   x=x.to(device);raw=model.adapter(model.encoder(x));h=float(model.adapter_bound)*torch.tanh(raw/(float(model.adapter_bound)*2))
   for i in range(len(x)):
    if len(targets)>=limit:break
    triplet=release_triplet(h[i],model.operator,gen)
    for k in obs:obs[k].append(triplet[k].cpu())
    targets.append((x[i].cpu()*std[0]+mean[0]).clamp(0,1))
   if len(targets)>=limit:break
 return {k:torch.stack(v) for k,v in obs.items()},torch.stack(targets)

def attack(ztr,ytr,zva,yva,zte,yte,seed,args,device):
 seed_all(seed);net=Decoder().to(device);opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
 ds=torch.utils.data.TensorDataset(ztr,ytr);loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
 best=float('inf');best_state=None;best_epoch=0
 def mse(z,y):
  net.eval();s=0.
  with torch.no_grad():
   for i in range(0,len(z),args.batch_size):s+=nn.functional.mse_loss(net(z[i:i+args.batch_size].to(device)),y[i:i+args.batch_size].to(device),reduction='sum').item()
  return s/y.numel()
 for epoch in range(1,args.attack_epochs+1):
  net.train()
  for z,y in loader:
   opt.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(net(z.to(device)),y.to(device));loss.backward();opt.step()
  val=mse(zva,yva)
  if val<best:best=val;best_epoch=epoch;best_state=copy.deepcopy(net.state_dict())
 net.load_state_dict(best_state);test=mse(zte,yte)
 return {'test_mse':test,'test_psnr_db':-10*math.log10(test),'best_val_mse':best,'best_epoch':best_epoch},net

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',required=True);p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
 p.add_argument('--seeds',type=int,nargs='+',default=[20261017,20261018,20261019]);p.add_argument('--epochs',type=int,default=100);p.add_argument('--receiver-only-epochs',type=int,default=10);p.add_argument('--warmup-epochs',type=int,default=5);p.add_argument('--patience',type=int,default=20)
 p.add_argument('--receiver-lr',type=float,default=1e-4);p.add_argument('--adapter-lr',type=float,default=1e-5);p.add_argument('--clip',type=float,default=1.0);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--workers',type=int,default=0);p.add_argument('--val-releases',type=int,default=3);p.add_argument('--test-releases',type=int,default=3)
 p.add_argument('--attack-epochs',type=int,default=30);p.add_argument('--attack-seeds',type=int,nargs='+',default=[101,102,103]);p.add_argument('--attack-train',type=int,default=12000);p.add_argument('--attack-val',type=int,default=2000);p.add_argument('--attack-test',type=int,default=2000);p.add_argument('--skip-privacy',action='store_true')
 args=p.parse_args()
 if digest(args.checkpoint)!=EXPECTED:raise RuntimeError('Original Stage-C checkpoint SHA256 mismatch')
 if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 if not(0<args.receiver_only_epochs<args.epochs and args.warmup_epochs>0 and args.patience>0):raise ValueError('Invalid training schedule')
 root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False);device=torch.device(args.device);summary=[]
 for seed in args.seeds:
  out=root/f'seed_{seed}';out.mkdir(parents=True,exist_ok=False)
  model,result,tr,va,te=train(args,seed,out,device)
  row={'seed':seed,'best_epoch':result['best_epoch'],'accuracy':result['official_test']['accuracy']}
  if not args.skip_privacy:
   clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
   tr.dataset.transform=clean
   tr_clean=DataLoader(tr.dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
   va_clean=DataLoader(va.dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
   ztr,ytr=observe(model,tr_clean,device,seed+30000,args.attack_train);zva,yva=observe(model,va_clean,device,seed+40000,args.attack_val);zte,yte=observe(model,te,device,seed+50000,args.attack_test)
   privacy={'scope':'paired V4 public and V5 masked public, single release per image; MLP reconstruction attacker','train_images':len(ytr),'val_images':len(yva),'test_images':len(yte),'channels':{}}
   for channel in ('v4_public','v5_public'):
    privacy['channels'][channel]=[]
    for attacker_seed in args.attack_seeds:
     stats,net=attack(ztr[channel],ytr,zva[channel],yva,zte[channel],yte,attacker_seed,args,device)
     torch.save({'model':net.state_dict(),'channel':channel,'attacker_seed':attacker_seed},out/f'decoder_{channel}_{attacker_seed}.pt')
     privacy['channels'][channel].append({'attacker_seed':attacker_seed,**stats});print(json.dumps({'seed':seed,'channel':channel,'attacker_seed':attacker_seed,**stats}),flush=True)
    row[f'{channel}_mse_mean']=float(np.mean([x['test_mse'] for x in privacy['channels'][channel]]))
   write(out/'privacy.json',privacy)
  summary.append(row);write(root/'summary.json',summary)
 with (root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
 if digest(args.checkpoint)!=EXPECTED:raise RuntimeError('Original Stage-C checkpoint changed')
 print(json.dumps({'status':'COMPLETE','checkpoint_unchanged':True,'summary':summary},indent=2))
if __name__=='__main__':main()
