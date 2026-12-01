"""ResNet-18 MLPO controlled receiver-only projection ablations.
Run from repository root. No test-set selection; never writes original checkpoints.
Privacy and timing results are separate follow-on protocols, not invented here.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from models.resnet_cifar import make_resnet18, encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.data import MEAN, STD, stratified_indices

EXPECTED_SHA='8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74'
ROWS=['full64','no_mod64','identity64','projection16','projection32','projection128']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def make_matrix(name,original):
    if name=='full64' or name=='no_mod64':return original.clone()
    if name=='identity64':return torch.eye(64,dtype=torch.int64)
    m=int(name.replace('projection',''))
    # Prefix-coupled projection matrices: original 64 rows preserved for 16/32/64.
    # 128 adds deterministic additional rows, preserving all original 64 rows.
    if m<=64:return original[:m].clone()
    gen=torch.Generator(device='cpu').manual_seed(71017)
    expanded=torch.randint(0,17,(128,64),generator=gen,dtype=torch.int64)
    assert torch.equal(expanded[:64],original)
    return expanded

def channel(h,A,name,op,gen):
    q=17
    s=torch.remainder(torch.floor(4*h.detach().cpu()+0.5).to(torch.int64),q)
    projected=s@A.T
    e=op.sample_noise((len(h),len(A)),torch.device('cpu'),generator=gen)
    if name=='no_mod64':
        # Unwrapped signed integer projection; scale by 17, no centering modulo q.
        z=(projected+e).float()/17
    else:
        z=(torch.remainder(projected+e+8,q)-8).float()/q
    return z

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--data-root',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--seed',type=int,default=20261017)
    ap.add_argument('--noise-seed',type=int,default=20261025)
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--batch-size',type=int,default=256)
    ap.add_argument('--lr',type=float,default=0.001)
    ap.add_argument('--temperature',type=float,default=2.0)
    ap.add_argument('--reference-only',action='store_true')
    args=ap.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if args.epochs<1 or args.batch_size<1:raise ValueError('epochs and batch-size must be positive')
    checkpoint=Path(args.checkpoint).resolve(); out=Path(args.output).resolve()
    if out.exists():raise FileExistsError(f'Output exists; refusing overwrite: {out}')
    if sha(checkpoint)!=EXPECTED_SHA:raise RuntimeError('Frozen checkpoint SHA mismatch')
    device=torch.device(args.device)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg=ck.get('config',{})
    if cfg.get('stage')!='C' or int(cfg.get('matrix_seed',-1))!=71017:raise RuntimeError('Stage C/matrix metadata mismatch')
    if float(cfg.get('adapter_bound',-1))!=1 or float(cfg.get('adapter_tanh_temperature',-1))!=2:raise RuntimeError('Checkpoint must be b=1,T=2')
    encoder=encoder_from_classifier(make_resnet18());adapter=RepresentationAdapter();operator=MLPOOperator();receiver=Receiver(hidden=int(cfg.get('receiver_hidden',512)))
    from training.train_stage_c_bounded import ProtectedModel
    model=ProtectedModel(encoder,adapter,operator,receiver)
    model.load_state_dict(ck['model'],strict=True)
    if not torch.equal(model.operator.A.cpu(),MLPOOperator().A.cpu()):raise RuntimeError('Projection matrix mismatch')
    model.adapter_bound=1.;model.adapter_tanh_temperature=2.;model=model.to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    root=str(Path(args.data_root).resolve())
    train=datasets.CIFAR10(root,train=True,download=False,transform=clean)
    test=datasets.CIFAR10(root,train=False,download=False,transform=clean)
    if len(test)!=10000:raise RuntimeError('Official CIFAR-10 test count mismatch')
    splitfile=Path(args.data_root)/'splits'/f'seed_{args.seed}.json'
    if splitfile.exists():
        split=json.loads(splitfile.read_text(encoding='utf-8-sig'));tri=list(map(int,split['train_indices']));vai=list(map(int,split['val_indices']))
    else:tri,vai=stratified_indices(train.targets,args.seed)
    if set(tri)&set(vai) or sorted(tri+vai)!=list(range(len(train))):raise RuntimeError('Invalid train/validation split')
    def loader(ds,ids):return DataLoader(Subset(ds,ids),batch_size=args.batch_size,shuffle=False,num_workers=0)
    loaders={'train':loader(train,tri),'val':loader(train,vai),'test':loader(test,range(10000))}
    A=model.operator.A.detach().cpu()
    # Generate exact feature/label arrays once for each split, with independently reset noise per condition.
    def features(split,name):
        obs=[];ys=[]
        gen=torch.Generator(device='cpu').manual_seed(args.noise_seed+{'train':0,'val':100003,'test':200006}[split])
        mat=make_matrix(name,A)
        with torch.inference_mode():
            for x,y in loaders[split]:
                x=x.to(device)
                h=torch.tanh(model.adapter(model.encoder(x))/args.temperature)
                obs.append(channel(h,mat,name,model.operator,gen));ys.append(y)
        return torch.cat(obs),torch.cat(ys)
    # Baseline evaluated using the exact Stage C forward, including T=2 and seeded noise.
    def baseline():
        gen=torch.Generator(device='cpu').manual_seed(args.noise_seed+200006)
        correct=n=0
        with torch.inference_mode():
            for x,y in loaders['test']:
                pred=model(x.to(device),noise_generator=gen).argmax(1).cpu()
                correct+=int((pred==y).sum());n+=len(y)
        return {'accuracy':correct/n,'correct':correct,'n':n}
    result={'status':'IN_PROGRESS','checkpoint_sha256':EXPECTED_SHA,'config':vars(args),'baseline_stage_c_T2':baseline(),'rows':{}}
    out.mkdir(parents=True)
    (out/'protocol.json').write_text(json.dumps({'config':vars(args),'checkpoint_sha256':EXPECTED_SHA,'split_source':str(splitfile) if splitfile.exists() else 'stratified_indices','note':'Receiver-only ablation: frozen encoder/adapter. Test is used only after validation selection. Privacy and latency not measured by this script.'},indent=2),encoding='utf-8')
    if args.reference_only:
        result['status']='REFERENCE_ONLY'
    else:
        for name in ROWS:
            t0=time.perf_counter()
            xtr,ytr=features('train',name);xv,yv=features('val',name)
            if name=='full64':
                head=model.receiver
                policy='frozen_original_receiver'
            else:
                torch.manual_seed(args.seed)
                head=Receiver(in_features=xtr.shape[1],hidden=int(cfg.get('receiver_hidden',512))).to(device)
                opt=torch.optim.AdamW(head.parameters(),lr=args.lr)
                best=float('inf');beststate=None
                # Same shuffled feature order and epoch budget for all trained heads.
                for epoch in range(args.epochs):
                    head.train(); perm=torch.randperm(len(ytr),generator=torch.Generator().manual_seed(args.seed+epoch))
                    for ids in perm.split(args.batch_size):
                        opt.zero_grad(set_to_none=True)
                        loss=F.cross_entropy(head(xtr[ids].to(device)),ytr[ids].to(device))
                        loss.backward();opt.step()
                    head.eval();total=0.
                    with torch.inference_mode():
                        for ids in torch.arange(len(yv)).split(args.batch_size):
                            total+=float(F.cross_entropy(head(xv[ids].to(device)),yv[ids].to(device),reduction='sum'))
                    if total<best:
                        best=total;beststate={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
                head.load_state_dict(beststate)
                policy='receiver_retrained_validation_selected'
                torch.save({'receiver':beststate,'source_checkpoint_sha256':EXPECTED_SHA,'configuration':name},out/f'{name}_receiver.pt')
            head.eval();xt,yt=features('test',name);correct=0;ce=0.
            with torch.inference_mode():
                for ids in torch.arange(len(yt)).split(args.batch_size):
                    logits=head(xt[ids].to(device));correct+=int((logits.argmax(1).cpu()==yt[ids]).sum())
                    ce+=float(F.cross_entropy(logits,yt[ids].to(device),reduction='sum'))
            result['rows'][name]={'accuracy':correct/len(yt),'correct':correct,'n':len(yt),'cross_entropy':ce/len(yt),'receiver_policy':policy,'projection_shape':list(make_matrix(name,A).shape),'elapsed_seconds':time.perf_counter()-t0,'reconstruction_mse':None,'overhead_ratio':None}
            (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(name,result['rows'][name],flush=True)
        result['status']='UTILITY_COMPLETE_PRIVACY_TIMING_PENDING'
    if sha(checkpoint)!=EXPECTED_SHA:raise RuntimeError('Checkpoint changed during evaluation')
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'utility_table.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['configuration','accuracy','cross_entropy','reconstruction_mse','overhead_ratio'])
        for name,row in result['rows'].items():w.writerow([name,row['accuracy'],row['cross_entropy'],'',''])
    print(json.dumps({'status':result['status'],'baseline':result['baseline_stage_c_T2'],'output':str(out)},indent=2))

if __name__=='__main__':main()
