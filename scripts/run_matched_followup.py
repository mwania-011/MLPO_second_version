"""Matched receiver and V4-style observation reconstruction follow-up.
No checkpoint modification; never uses official test for model selection.
Run alongside scripts/run_resnet_ablation.py from repository root.
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_resnet_ablation as base
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.data import MEAN, STD, stratified_indices
from training.train_stage_c_bounded import ProtectedModel

class Decoder(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,512),nn.ReLU(),nn.Linear(512,1024),nn.ReLU(),nn.Linear(1024,3072),nn.Sigmoid())
    def forward(self,x):return self.net(x).view(-1,3,32,32)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--data-root',required=True)
    p.add_argument('--previous-results',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=20261017)
    p.add_argument('--noise-seed',type=int,default=20261025);p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--receiver-epochs',type=int,default=20);p.add_argument('--attack-epochs',type=int,default=20)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--attack-lr',type=float,default=.001)
    p.add_argument('--skip-privacy',action='store_true')
    args=p.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if args.receiver_epochs<1 or args.attack_epochs<1 or args.batch_size<1:raise ValueError('Epochs and batch size must be positive')
    ckpath=Path(args.checkpoint).resolve(); prior=Path(args.previous_results).resolve(); out=Path(args.output).resolve()
    if out.exists():raise FileExistsError(f'Refusing overwrite: {out}')
    if base.sha(ckpath)!=base.EXPECTED_SHA:raise RuntimeError('Frozen checkpoint hash mismatch')
    previous=json.loads((prior/'results.json').read_text(encoding='utf-8'))
    if set(previous['rows'])!=set(base.ROWS):raise RuntimeError('Previous six-row result missing')
    cfg0=previous.get('config',{})
    for k in ('seed','noise_seed','batch_size'):
        if k in cfg0 and cfg0[k]!=getattr(args,k):raise RuntimeError(f'Protocol mismatch: {k}')
    if cfg0.get('temperature',2.)!=2.:raise RuntimeError('Prior temperature is not T=2')
    torch.manual_seed(args.seed);device=torch.device(args.device)
    ck=torch.load(ckpath,map_location='cpu',weights_only=False);cfg=ck.get('config',{})
    if cfg.get('stage')!='C' or float(cfg.get('adapter_tanh_temperature',-1))!=2. or float(cfg.get('adapter_bound',-1))!=1. or int(cfg.get('matrix_seed',-1))!=71017:raise RuntimeError('Invalid Stage-C T2 metadata')
    model=ProtectedModel(encoder_from_classifier(make_resnet18()),RepresentationAdapter(),MLPOOperator(),Receiver(hidden=int(cfg.get('receiver_hidden',512))))
    model.load_state_dict(ck['model'],strict=True);model.adapter_bound=1.;model.adapter_tanh_temperature=2.;model.to(device).eval()
    for param in model.parameters():param.requires_grad_(False)
    clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    raw=transforms.ToTensor();root=str(Path(args.data_root).resolve())
    train=datasets.CIFAR10(root,train=True,download=False,transform=clean)
    test=datasets.CIFAR10(root,train=False,download=False,transform=clean)
    if len(test)!=10000:raise RuntimeError('Expected official 10k test set')
    splitfile=Path(root)/'splits'/f'seed_{args.seed}.json'
    if splitfile.exists():
        split=json.loads(splitfile.read_text(encoding='utf-8-sig'))
        tr=list(map(int,split['train_indices']));va=list(map(int,split['val_indices']))
    else:tr,va=stratified_indices(train.targets,args.seed)
    if set(tr)&set(va) or sorted(tr+va)!=list(range(50000)):raise RuntimeError('Invalid split')
    rawtrain=datasets.CIFAR10(root,train=True,download=False,transform=raw)
    rawtest=datasets.CIFAR10(root,train=False,download=False,transform=raw)
    idxs={'train':tr,'val':va,'test':list(range(10000))}
    ds={'train':train,'val':train,'test':test}
    rawds={'train':rawtrain,'val':rawtrain,'test':rawtest}
    A=model.operator.A.detach().cpu()
    out.mkdir(parents=True)
    report={'status':'IN_PROGRESS','source_results':str(prior),'checkpoint_sha256':base.EXPECTED_SHA,'privacy_scope':'V4-style operator observations; NOT V5 masked public channel','config':vars(args),'rows':{}}
    def save():
        (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        with (out/'matched_table.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['configuration','accuracy_percent','reconstruction_mse','psnr_db','inference_overhead','privacy_scope'])
            for name,r in report['rows'].items():w.writerow([name,r.get('matched_accuracy_percent',''),r.get('reconstruction_mse',''),r.get('psnr_db',''),'NOT_MEASURED',report['privacy_scope']])
    save()
    def extract(name,split,need_rgb):
        # Deterministic, fixed noisy release per image. Recomputed identically for each configuration.
        gen=torch.Generator(device='cpu').manual_seed(args.noise_seed+{'train':0,'val':100003,'test':200006}[split])
        matrix=base.make_matrix(name,A)
        obs=[];labels=[];rgb=[]
        dl=DataLoader(Subset(ds[split],idxs[split]),batch_size=args.batch_size,shuffle=False,num_workers=0)
        rdl=iter(DataLoader(Subset(rawds[split],idxs[split]),batch_size=args.batch_size,shuffle=False,num_workers=0)) if need_rgb else None
        with torch.inference_mode():
            for x,y in dl:
                h=torch.tanh(model.adapter(model.encoder(x.to(device)))/2.)
                obs.append(base.channel(h,matrix,name,model.operator,gen));labels.append(y)
                if need_rgb:
                    rx,ry=next(rdl)
                    if not torch.equal(y,ry):raise RuntimeError('RGB target misalignment')
                    rgb.append(rx)
        return torch.cat(obs),torch.cat(labels),torch.cat(rgb) if need_rgb else None
    def train_head(name,xx,yy,xv,yv):
        torch.manual_seed(args.seed)
        head=Receiver(in_features=xx.shape[1],hidden=int(cfg.get('receiver_hidden',512))).to(device)
        opt=torch.optim.AdamW(head.parameters(),lr=args.lr)
        best=float('inf');state=None;bestepoch=None
        for epoch in range(args.receiver_epochs):
            head.train();perm=torch.randperm(len(yy),generator=torch.Generator().manual_seed(args.seed+epoch))
            for ids in perm.split(args.batch_size):
                opt.zero_grad(set_to_none=True);loss=F.cross_entropy(head(xx[ids].to(device)),yy[ids].to(device));loss.backward();opt.step()
            head.eval();val=0.
            with torch.inference_mode():
                for ids in torch.arange(len(yv)).split(args.batch_size):val+=float(F.cross_entropy(head(xv[ids].to(device)),yv[ids].to(device),reduction='sum'))
            if val<best:best=val;bestepoch=epoch+1;state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        head.load_state_dict(state);torch.save({'receiver':state,'configuration':name,'checkpoint_sha256':base.EXPECTED_SHA,'validation_epoch':bestepoch},out/f'{name}_matched_receiver.pt')
        return head,bestepoch
    def evaluate_head(head,x,y):
        head.eval();correct=0
        with torch.inference_mode():
            for ids in torch.arange(len(y)).split(args.batch_size):correct+=int((head(x[ids].to(device)).argmax(1).cpu()==y[ids]).sum())
        return correct/len(y)
    def attack(name,xtr,imtr,xv,imv,xt,imt):
        torch.manual_seed(args.seed+777)
        dec=Decoder(xtr.shape[1]).to(device);opt=torch.optim.Adam(dec.parameters(),lr=args.attack_lr)
        best=float('inf');state=None;epochbest=None
        for epoch in range(args.attack_epochs):
            dec.train();perm=torch.randperm(len(xtr),generator=torch.Generator().manual_seed(args.seed+1000+epoch))
            for ids in perm.split(args.batch_size):
                opt.zero_grad(set_to_none=True);loss=F.mse_loss(dec(xtr[ids].to(device)),imtr[ids].to(device));loss.backward();opt.step()
            dec.eval();total=0
            with torch.inference_mode():
                for ids in torch.arange(len(xv)).split(args.batch_size):
                    pred=dec(xv[ids].to(device));total+=float(F.mse_loss(pred,imv[ids].to(device),reduction='sum'))
            val=total/(len(xv)*3072)
            if val<best:best=val;state={k:v.detach().cpu().clone() for k,v in dec.state_dict().items()};epochbest=epoch+1
            print(f'{name} attack epoch {epoch+1}/{args.attack_epochs} val_MSE={val:.6f}',flush=True)
        dec.load_state_dict(state);dec.eval();total=0
        with torch.inference_mode():
            for ids in torch.arange(len(xt)).split(args.batch_size):total+=float(F.mse_loss(dec(xt[ids].to(device)),imt[ids].to(device),reduction='sum'))
        mse=total/(len(xt)*3072)
        torch.save({'decoder':state,'configuration':name,'checkpoint_sha256':base.EXPECTED_SHA,'best_validation_epoch':epochbest},out/f'{name}_decoder.pt')
        return {'reconstruction_mse':mse,'psnr_db':-10*torch.log10(torch.tensor(mse)).item(),'attack_best_validation_epoch':epochbest}
    for name in base.ROWS:
        print('START',name,flush=True);t0=time.perf_counter()
        xtr,ytr,imtr=extract(name,'train',not args.skip_privacy)
        xv,yv,imv=extract(name,'val',not args.skip_privacy)
        if name=='full64':
            head,epochbest=train_head(name,xtr,ytr,xv,yv)
        else:
            # Existing trained heads have identical receiver budget and validation selection.
            path=prior/f'{name}_receiver.pt'
            if not path.exists():raise FileNotFoundError(path)
            obj=torch.load(path,map_location='cpu',weights_only=False)
            if obj.get('source_checkpoint_sha256')!=base.EXPECTED_SHA:raise RuntimeError('Head provenance mismatch')
            head=Receiver(in_features=xtr.shape[1],hidden=int(cfg.get('receiver_hidden',512))).to(device)
            head.load_state_dict(obj['receiver'],strict=True);epochbest='from_previous_run'
        xt,yt,imt=extract(name,'test',not args.skip_privacy)
        accuracy=evaluate_head(head,xt,yt)
        report['rows'][name]={'matched_accuracy_percent':accuracy*100,'correct':round(accuracy*len(yt)),'n':len(yt),'receiver_selection_epoch':epochbest,'previous_accuracy_percent':previous['rows'][name]['accuracy']*100,'reconstruction_mse':None,'psnr_db':None}
        if not args.skip_privacy:report['rows'][name].update(attack(name,xtr,imtr,xv,imv,xt,imt))
        report['rows'][name]['wall_seconds']=time.perf_counter()-t0
        save();print('COMPLETE',name,report['rows'][name],flush=True)
        del xtr,ytr,imtr,xv,yv,imv,xt,yt,imt,head
        if device.type=='cuda':torch.cuda.empty_cache()
    if base.sha(ckpath)!=base.EXPECTED_SHA:raise RuntimeError('Frozen checkpoint modified')
    report['status']='MATCHED_RECEIVER_AND_V4_OBSERVATION_PRIVACY_COMPLETE' if not args.skip_privacy else 'MATCHED_RECEIVER_COMPLETE'
    save();print(json.dumps({'status':report['status'],'output':str(out),'full64_accuracy_percent':report['rows']['full64']['matched_accuracy_percent']},indent=2))
if __name__=='__main__':main()
