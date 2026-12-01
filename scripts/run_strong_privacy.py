"""Independent matched V4/V5 public reconstruction audit; never selects utility model."""
import argparse, copy, csv, json, math, hashlib, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from training.data import build_loaders, MEAN, STD
from security_evaluation.observation_export_r2 import release_triplet
from run_stable_optimization import load, seed_all, sha, write, HASH

CHANNELS=('v4_public','v5_public','v5_compromised')
class ResidualMLP(nn.Module):
 def __init__(self):
  super().__init__();self.stem=nn.Sequential(nn.Linear(64,512),nn.ReLU())
  self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Linear(512,512)) for _ in range(3)])
  self.head=nn.Sequential(nn.ReLU(),nn.Linear(512,3072),nn.Sigmoid())
 def forward(self,z):
  x=self.stem(z)
  for block in self.blocks:x=x+0.2*block(x)
  return self.head(x).reshape(-1,3,32,32)
class ConvDecoder(nn.Module):
 def __init__(self):
  super().__init__();self.fc=nn.Sequential(nn.Linear(64,256*4*4),nn.ReLU())
  self.net=nn.Sequential(nn.Upsample(scale_factor=2),nn.Conv2d(256,128,3,padding=1),nn.ReLU(),
    nn.Upsample(scale_factor=2),nn.Conv2d(128,64,3,padding=1),nn.ReLU(),
    nn.Upsample(scale_factor=2),nn.Conv2d(64,32,3,padding=1),nn.ReLU(),
    nn.Conv2d(32,3,3,padding=1),nn.Sigmoid())
 def forward(self,z):return self.net(self.fc(z).reshape(-1,256,4,4))
class UNetConditioned(nn.Module):
 """Observation-conditioned multiscale decoder with skip connections; not image-input U-Net."""
 def __init__(self):
  super().__init__();self.fc=nn.Linear(64,256*4*4)
  self.up1=nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1),nn.ReLU())
  self.up2=nn.Sequential(nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU())
  self.up3=nn.Sequential(nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU())
  self.skip8=nn.Conv2d(128,64,1);self.skip4=nn.Conv2d(256,32,1)
  self.head=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,3,1),nn.Sigmoid())
 def forward(self,z):
  a=self.fc(z).reshape(-1,256,4,4);b=self.up1(a);c=self.up2(b)
  d=self.up3(c)+nn.functional.interpolate(self.skip8(b),size=(32,32),mode='bilinear',align_corners=False)[:,:32]
  d=d+nn.functional.interpolate(self.skip4(a),size=(32,32),mode='bilinear',align_corners=False)
  return self.head(d)

def observations(model,loader,device,seed,limit):
 model.eval();gen=torch.Generator(device='cpu').manual_seed(seed)
 obs={c:[] for c in CHANNELS};images=[]
 mean=torch.tensor(MEAN).view(3,1,1);std=torch.tensor(STD).view(3,1,1)
 with torch.no_grad():
  for x,_ in loader:
   x=x.to(device)
   raw=model.adapter(model.encoder(x))
   h=model.adapter_bound*torch.tanh(raw/(model.adapter_bound*model.adapter_tanh_temperature))
   for i in range(len(x)):
    if len(images)>=limit:break
    release=release_triplet(h[i],model.operator,gen)
    for c in CHANNELS:obs[c].append(release[c].cpu())
    images.append((x[i].cpu()*std+mean).clamp(0,1))
   if len(images)>=limit:break
 if not images:raise RuntimeError('No observations collected')
 return {c:torch.stack(v) for c,v in obs.items()},torch.stack(images)

def metrics(pred,truth):
 mse=nn.functional.mse_loss(pred,truth,reduction='mean').item()
 psnr=-10*math.log10(max(mse,1e-12))
 # Global SSIM is not equivalent to image-level SSIM; compute per-image windowed SSIM.
 from skimage.metrics import structural_similarity
 p=pred.detach().cpu().numpy().transpose(0,2,3,1)
 t=truth.detach().cpu().numpy().transpose(0,2,3,1)
 ssim=float(np.mean([structural_similarity(t[i],p[i],channel_axis=2,data_range=1.0)
                     for i in range(len(p))]))
 return {'mse':mse,'psnr_db':psnr,'ssim':ssim}

def evaluate(model,z,y,device,batch):
 model.eval();pred=[]
 with torch.no_grad():
  for i in range(0,len(z),batch):pred.append(model(z[i:i+batch].to(device)).cpu())
 return torch.cat(pred)

def train_attack(name,ztr,ytr,zva,yva,zte,yte,seed,args,device,out):
 seed_all(seed);network={'residual_mlp':ResidualMLP,'conv':ConvDecoder,'conditioned_unet':UNetConditioned}[name]().to(device)
 opt=torch.optim.AdamW(network.parameters(),lr=args.lr)
 dl=DataLoader(torch.utils.data.TensorDataset(ztr,ytr),batch_size=args.batch_size,
               shuffle=True,generator=torch.Generator().manual_seed(seed))
 best=float('inf');best_state=None;best_epoch=0;bad=0
 for epoch in range(1,args.attack_epochs+1):
  network.train()
  for z,y in dl:
   z=z.to(device);y=y.to(device);opt.zero_grad(set_to_none=True)
   loss=nn.functional.mse_loss(network(z),y)
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite attack loss')
   loss.backward();nn.utils.clip_grad_norm_(network.parameters(),1.);opt.step()
  pv=evaluate(network,zva,yva,device,args.batch_size)
  val=nn.functional.mse_loss(pv,yva).item()
  if val<best-1e-8:best=val;best_state=copy.deepcopy(network.state_dict());best_epoch=epoch;bad=0
  else:bad+=1
  if bad>=args.attack_patience:break
 network.load_state_dict(best_state)
 pt=evaluate(network,zte,yte,device,args.batch_size)
 result={'attacker':name,'seed':seed,'best_epoch':best_epoch,'best_val_mse':best,**metrics(pt,yte)}
 torch.save({'model':best_state,'architecture':name,'attacker_seed':seed,'best_val_mse':best},out)
 return result

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--checkpoint',required=True);p.add_argument('--data-root',required=True)
 p.add_argument('--source-checkpoint',required=True);p.add_argument('--output',required=True)
 p.add_argument('--device',default='cuda');p.add_argument('--split-seed',type=int,default=20261017)
 p.add_argument('--batch-size',type=int,default=128);p.add_argument('--attack-epochs',type=int,default=60)
 p.add_argument('--attack-patience',type=int,default=15);p.add_argument('--lr',type=float,default=0.0003)
 p.add_argument('--attacker-seeds',type=int,nargs='+',default=[101,102,103])
 p.add_argument('--attack-train',type=int,default=12000);p.add_argument('--attack-val',type=int,default=2000)
 p.add_argument('--attack-test',type=int,default=2000);p.add_argument('--smoke',action='store_true')
 args=p.parse_args()
 if sha(args.source_checkpoint)!=HASH:raise RuntimeError('Original source checkpoint changed')
 if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=False)
 if args.smoke:args.attack_epochs=2;args.attack_train=128;args.attack_val=64;args.attack_test=64;args.attacker_seeds=[101]
 device=torch.device(args.device)
 model,cfg=load(args.source_checkpoint,device)
 ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
 if ck.get('source_sha256')!=HASH:raise RuntimeError('Selected checkpoint provenance mismatch')
 model.load_state_dict(ck['model'],strict=True);model.eval()
 tr,va,te=build_loaders(args.data_root,args.split_seed,args.batch_size,0,
                         split_dir=root/'splits',download=False)
 clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
 tr.dataset.transform=clean
 tr=DataLoader(tr.dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
 va=DataLoader(va.dataset,batch_size=args.batch_size,shuffle=False,num_workers=0)
 ztr,ytr=observations(model,tr,device,10001,args.attack_train)
 zva,yva=observations(model,va,device,20001,args.attack_val)
 zte,yte=observations(model,te,device,30001,args.attack_test)
 mean_image=ytr.mean(0,keepdim=True)
 mean_result=metrics(mean_image.expand_as(yte),yte)
 write(root/'mean_image_baseline.json',mean_result)
 rows=[]
 for channel in CHANNELS:
  for architecture in ['residual_mlp','conv','conditioned_unet']:
   for attacker_seed in args.attacker_seeds:
    out=root/f'{channel}_{architecture}_{attacker_seed}.pt'
    stats=train_attack(architecture,ztr[channel],ytr,zva[channel],yva,
                       zte[channel],yte,attacker_seed,args,device,out)
    row={'channel':channel,**stats};rows.append(row)
    write(root/'results.json',{'mean_image':mean_result,'attacks':rows})
    print(json.dumps(row),flush=True)
 with (root/'attacks.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Worst-case defender outcome = strongest (lowest MSE) attacker for each channel.
 strongest={c:min((r for r in rows if r['channel']==c),key=lambda r:r['mse']) for c in CHANNELS}
 write(root/'summary.json',{'scope':'single-release paired V4/V5 and compromised-mask image reconstruction',
    'mean_image':mean_result,'strongest_attacker_by_channel':strongest,
    'training_images':len(ytr),'validation_images':len(yva),'test_images':len(yte),
    'warning':'This is not repeated-release security, attribute inference, or formal privacy proof.'})
 if sha(args.source_checkpoint)!=HASH:raise RuntimeError('Frozen source checkpoint modified')
 print(json.dumps({'status':'PRIVACY_COMPLETE','strongest':strongest},indent=2),flush=True)
if __name__=='__main__':main()
