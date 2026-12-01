"""Fresh five-method receiver-observation diagnostic exporter.

NOT a public-channel privacy test. Requires the authentic MLPO repository and
verified frozen v6 checkpoint. Never modifies checkpoints or original sources.
"""
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, adapter_representation
from scripts.verified_recovery.verified_core import make_datasets

V6_SHA = 'a8df06c25f20cf48617f53cb562d72c512b2b176c78a308c39a8c37288e72591'
SPLIT_SHA = '5948d697f8c118c3f6bb66eb5fb289d9613dc387e17beb177d09cf8d8258166c'
METHODS = ('unprotected','gaussian','learned_obfuscation','quantization_only','mlpo_v6')
MEAN=(.4914,.4822,.4465); STD=(.247,.2435,.2616)

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

class Obfuscator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,64))
    def forward(self,h): return torch.tanh(h+self.net(h)*.2)

class ProbeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(64,512),nn.ReLU(),nn.Linear(512,3*32*32),nn.Sigmoid())
    def forward(self,h): return self.net(h).reshape(-1,3,32,32)

def clean_dataset(root, train):
    return datasets.CIFAR10(root=root,train=train,download=False,
                            transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)]))

def raw_pixels(x,device):
    mean=torch.tensor(MEAN,device=device).view(1,3,1,1)
    std=torch.tensor(STD,device=device).view(1,3,1,1)
    return (x*std+mean).clamp(0,1)

def train_obfuscator(model,loader,device,epochs,seed,out):
    """Explicitly trained adversarial feature obfuscation; exploratory baseline.
    Teacher utility distillation + adversarial image reconstruction objective.
    Fixed hyperparameters, no official test data, no test-set model selection.
    """
    ob=Obfuscator().to(device); adv=ProbeDecoder().to(device)
    oo=torch.optim.AdamW(ob.parameters(),lr=2e-4)
    ao=torch.optim.AdamW(adv.parameters(),lr=5e-4)
    history=[]
    for ep in range(epochs):
        ob.train();adv.train(); tot=0.; n=0
        for x,_ in loader:
            x=x.to(device)
            with torch.no_grad():
                h=adapter_representation(model,x)
                teacher=model.receiver(h)
                target=raw_pixels(x,device)
            # Fit adaptive reconstruction adversary.
            for p in adv.parameters():p.requires_grad_(True)
            ao.zero_grad(set_to_none=True)
            loss_adv=F.mse_loss(adv(ob(h).detach()),target)
            loss_adv.backward();ao.step()
            # Train obfuscator to preserve receiver logits while impairing reconstruction.
            for p in adv.parameters():p.requires_grad_(False)
            oo.zero_grad(set_to_none=True)
            z=ob(h)
            utility=F.mse_loss(model.receiver(z),teacher)
            privacy=F.mse_loss(adv(z),target)
            reg=F.mse_loss(z,h)
            loss=utility + .05*reg - .1*privacy
            loss.backward();oo.step()
            tot+=float(loss.detach())*len(x);n+=len(x)
        history.append({'epoch':ep+1,'objective':tot/n})
        print('obfuscator epoch',ep+1,'objective',tot/n,flush=True)
    torch.save({'model':ob.state_dict(),'seed':seed,'epochs':epochs,
                'objective':'MSE teacher logits + 0.05 feature distortion - 0.1 attacker image MSE',
                'history':history},out/'learned_obfuscator.pt')
    return ob.eval(),history

def features(method,h,model,ob,gen,gaussian_sigma,quant_step):
    if method=='unprotected': return h
    if method=='gaussian': return h+gaussian_sigma*torch.randn(h.shape,device=h.device,dtype=h.dtype,generator=gen)
    if method=='learned_obfuscation': return ob(h)
    if method=='quantization_only': return torch.round(h/quant_step)*quant_step
    if method=='mlpo_v6': return model.operator(h,generator=gen)
    raise ValueError(method)

def evaluate_split(loader,model,ob,method,device,seed,sigma,step):
    gen=torch.Generator(device='cpu').manual_seed(seed) if method=='mlpo_v6' else torch.Generator(device=device.type).manual_seed(seed)
    result={'features':[],'images':[],'ids':[]};correct=total=0;ce=0.
    with torch.inference_mode():
        for x,y,idx in loader:
            x=x.to(device);y=y.to(device)
            h=adapter_representation(model,x)
            f=features(method,h,model,ob,gen,sigma,step)
            logits=model.receiver(f)
            correct+=int((logits.argmax(1)==y).sum());total+=len(y)
            ce+=float(F.cross_entropy(logits,y,reduction='sum'))
            result['features'].append(f.detach().cpu().numpy().astype(np.float32))
            result['images'].append(raw_pixels(x,device).cpu().numpy().astype(np.float32))
            result['ids'].append(idx.numpy().astype(np.int64))
    return {k:np.concatenate(v) for k,v in result.items()}, {'accuracy_pct':100*correct/total,'cross_entropy':ce/total,'n':total}

class IndexedSubset(torch.utils.data.Dataset):
    def __init__(self,base,indices,offset):self.base=base;self.indices=list(map(int,indices));self.offset=offset
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        x,y=self.base[self.indices[i]]
        return x,y,self.indices[i]+self.offset

def bench(model,ob,method,device,sigma,step,batch,repeats,warmup):
    x=torch.zeros(batch,3,32,32,device=device)
    gen=torch.Generator(device='cpu').manual_seed(7721) if method=='mlpo_v6' else torch.Generator(device=device.type).manual_seed(7721)
    def run():
        h=adapter_representation(model,x)
        f=features(method,h,model,ob,gen,sigma,step)
        return model.receiver(f)
    with torch.inference_mode():
        for _ in range(warmup):run()
        if device.type=='cuda':torch.cuda.synchronize()
        samples=[]
        for _ in range(repeats):
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter();run()
            if device.type=='cuda':torch.cuda.synchronize()
            samples.append(1000*(time.perf_counter()-t))
    return {'median_ms_per_batch':float(np.median(samples)),'mean_ms_per_batch':float(np.mean(samples)),
            'batch_size':batch,'warmup':warmup,'repeats':repeats,'timing':'synchronized end-to-end forward wall clock'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output-dir',required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--train-images',type=int,default=8000)
    p.add_argument('--val-images',type=int,default=1000)
    p.add_argument('--eval-split',choices=['test','validation'],default='test')
    p.add_argument('--obfuscator-epochs',type=int,default=5)
    p.add_argument('--gaussian-sigma',type=float,default=.1)
    p.add_argument('--quant-step',type=float,default=.25)
    p.add_argument('--benchmark-repeats',type=int,default=100)
    a=p.parse_args()
    if a.train_images<1 or not 0<a.val_images<5000 or a.batch_size<1 or a.obfuscator_epochs<1 or a.gaussian_sigma<0 or a.quant_step<=0: p.error('invalid configuration')
    out=Path(a.output_dir)
    if out.exists():p.error('refusing overwrite of output directory')
    ck=Path(a.checkpoint)
    if digest(ck)!=V6_SHA:p.error('v6 checkpoint hash mismatch')
    random.seed(20261017);np.random.seed(20261017);torch.manual_seed(20261017)
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    tr,va,te,meta=make_datasets('cifar10',a.data_root,20261017,download=False)
    if meta['split_index_sha256']!=SPLIT_SHA:p.error('split fingerprint mismatch')
    if a.train_images>len(tr):p.error('train-images exceeds train split')
    model=build_authentic_mlpo().to(device)
    state=torch.load(ck,map_location='cpu',weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get('state_dict'), dict):
        p.error('v6 checkpoint must contain a state_dict mapping')
    model.load_state_dict(state['state_dict'], strict=True)
    model.eval()
    for param in model.parameters():param.requires_grad_(False)
    train_base=clean_dataset(a.data_root,True);test_base=clean_dataset(a.data_root,False)
    train_ids=tr.indices[:a.train_images];val_ids=va.indices[:a.val_images]
    eval_ids=(np.arange(10000) if a.eval_split=='test' else va.indices[a.val_images:])
    train_loader=DataLoader(IndexedSubset(train_base,train_ids,0),batch_size=a.batch_size,shuffle=False)
    val_loader=DataLoader(IndexedSubset(train_base,val_ids,0),batch_size=a.batch_size,shuffle=False)
    eval_loader=DataLoader(IndexedSubset(test_base if a.eval_split=='test' else train_base,eval_ids,50000 if a.eval_split=='test' else 0),batch_size=a.batch_size,shuffle=False)
    out.mkdir(parents=True)
    ob,history=train_obfuscator(model,DataLoader(Subset(train_base,train_ids),batch_size=a.batch_size,shuffle=True),device,a.obfuscator_epochs,20261017,out)
    manifest={};report={'status':'measured_receiver_observation_diagnostic','threat_model':'trusted receiver observation disclosed to attacker; NOT public MLPO channel',
        'checkpoint_sha256':V6_SHA,'split_sha256':SPLIT_SHA,'eval_split':a.eval_split,
        'gaussian_sigma':a.gaussian_sigma,'quant_step':a.quant_step,
        'learned_obfuscator_checkpoint_sha256':digest(out/'learned_obfuscator.pt'),
        'learned_obfuscator_training_history':history,'methods':{}}
    for method in METHODS:
        splits={};acc={}
        for name,loader in [('train',train_loader),('val',val_loader),('eval',eval_loader)]:
            data,metrics=evaluate_split(loader,model,ob,method,device,20261017+{'train':0,'val':100,'eval':200}[name],a.gaussian_sigma,a.quant_step)
            for k,v in data.items():splits[name+'_'+k]=v
            acc[name]=metrics
        path=out/(method+'.npz')
        np.savez(path,**splits)
        manifest[method]=str(path.resolve())
        report['methods'][method]={'classification':acc,'feature_file_sha256':digest(path),
             'latency':bench(model,ob,method,device,a.gaussian_sigma,a.quant_step,a.batch_size,a.benchmark_repeats,20)}
        print(method,acc['eval'],flush=True)
    base=report['methods']['unprotected']['latency']['median_ms_per_batch']
    for record in report['methods'].values():record['overhead_x']=record['latency']['median_ms_per_batch']/base
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (out/'export_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    if digest(ck)!=V6_SHA:raise RuntimeError('source checkpoint changed')
    print('DONE',out/'manifest.json',out/'export_report.json')

if __name__=='__main__':main()