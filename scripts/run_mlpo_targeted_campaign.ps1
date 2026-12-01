param([ValidateSet('all','E1','E2','E3')][string]$Module='all')
$ErrorActionPreference='Stop'
Set-Location 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub'
$env:PYTHONPATH="$PWD;$PWD\mlpo_v5;$PWD\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$code=@'
import sys, json, hashlib, copy, statistics, time, random, importlib.util, types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.run_matched_five_methods_v2 import MatchedModel, loaders
from scripts.verified_recovery.authentic_mlpo import adapter_representation
from scripts.evaluate_reconstruction_overhead_v1 import FrozenObservation, train_attacker, evaluate_decoder, latency, sha256, seed_all
from mlpo_v5.keyed_release import KeyedReleaseChannel
ROOT=Path.cwd(); V4=ROOT.parent/'MLPO-v4-GitHub'; DATA=V4/'data'; DEVICE=torch.device('cuda:0')
assert torch.cuda.is_available(), 'CUDA required'
SEEDS=[20261017,20261018,20261019]
MAN=json.loads(Path('results_unified_official_test_v1/checkpoint_manifest.json').read_text(encoding='utf-8-sig'))
OUT=Path(sys.argv[2]); OUT.mkdir(parents=True,exist_ok=True)
def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)
def load(method,rec,dataset):
    p=Path(rec['path']); assert sha256(p)==rec['sha256'],p
    ck=torch.load(p,map_location='cpu',weights_only=True); assert ck['method']==method and ck['dataset']==dataset
    m=MatchedModel(method); m.load_state_dict(ck['state_dict'],strict=True)
    return m,ck

def e1():
    # All arms inherit identical pretrained encoder, adapter and receiver weights.
    # Freeze encoder to isolate the 64-D protection transformations.
    base,ck=load('mlpo',MAN['checkpoints']['mlpo'],'cifar10')
    class Arm(nn.Module):
        def __init__(self,kind):
            super().__init__(); self.net=copy.deepcopy(base.net); self.kind=kind
            self.net.encoder.requires_grad_(False)
        def forward(self,x,generator=None):
            self.net.encoder.eval(); h=adapter_representation(self.net,x)
            if self.kind=='gaussian': z=h+0.1*torch.randn(h.shape,device=h.device,generator=generator)
            elif self.kind=='quantization':
                q=torch.floor(4*h+0.5)/4; z=h+(q-h).detach()
            elif self.kind=='mlpo': z=self.net.operator(h,generator=generator)
            else: z=h
            return self.net.receiver(z),z
    def evaluate(m,loader,seed):
        m.eval(); n=c=0; loss=0.; g=torch.Generator(device=DEVICE).manual_seed(seed)
        with torch.no_grad():
            for x,y in loader:
                x,y=x.to(DEVICE),y.to(DEVICE); logits,_=m(x,g); n+=len(y); c+=(logits.argmax(1)==y).sum().item(); loss+=F.cross_entropy(logits,y,reduction='sum').item()
        assert n==len(loader.dataset)
        return {'accuracy_pct':100*c/n,'cross_entropy':loss/n,'n':n}
    results=[]
    for seed in SEEDS:
        for kind in ('identity','gaussian','quantization','mlpo'):
            dest=OUT/f'{seed}_{kind}'; dest.mkdir(exist_ok=False)
            seed_all(seed); train,val,test,split=loaders('cifar10',str(DATA),20261017,128,workers=0,download=False)
            assert split['split_index_sha256']==ck['split_index_sha256']
            m=Arm(kind).to(DEVICE); opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=3e-4,weight_decay=1e-4)
            best=-1; history=[]
            for epoch in range(1,21):
                m.train(); n=0
                for x,y in train:
                    x,y=x.to(DEVICE),y.to(DEVICE); opt.zero_grad(set_to_none=True); logits,_=m(x); loss=F.cross_entropy(logits,y); assert torch.isfinite(loss); loss.backward(); opt.step(); n+=len(y)
                assert n==len(train.dataset); v=evaluate(m,val,910001); history.append(v)
                if v['accuracy_pct']>best:
                    best=v['accuracy_pct']; best_epoch=epoch; torch.save(m.state_dict(),dest/'best.pt')
                print('E1',seed,kind,epoch,v,flush=True)
            m.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location=DEVICE)); m.eval().requires_grad_(False)
            tests=[evaluate(m,test,s) for s in (range(920001,920011) if kind in ('gaussian','mlpo') else [920001])]
            # Matched decoder budget; public keyed observations for MLPO.
            train,val,test,_=loaders('cifar10',str(DATA),20261017,64,workers=0,download=False)
            obs=FrozenObservation(m,'mlpo' if kind=='mlpo' else kind,DEVICE)
            args=SimpleNamespace(seed=seed,attacker_seed=42017,hidden=1024,attacker_lr=.001,attacker_epochs=40,train_images=0,val_images=0,test_images=0)
            decoder,dim,ep,bestval,hist=train_attacker(obs,train,val,DEVICE,args,kind)
            _,values=evaluate_decoder(decoder,obs,test,DEVICE,0,seed+900000,True); assert len(values)==10000 and dim==64
            torch.save(decoder.state_dict(),dest/'decoder.pt')
            np.savetxt(dest/'reconstruction.csv',np.array(values),delimiter=',',header='mse,psnr,ssim',comments='')
            row={'seed':seed,'arm':kind,'best_epoch':best_epoch,'validation_history':history,'test_runs':tests,'mean_accuracy':statistics.mean(r['accuracy_pct'] for r in tests),'reconstruction_mean':np.mean(values,axis=0).tolist(),'attacker_history':hist,'checkpoint_sha256':sha256(dest/'best.pt')}
            results.append(row); save(dest/'result.json',row); save(OUT/'results.json',results)
    save(OUT/'protocol.json',{'shared_initialization':MAN['checkpoints']['mlpo'],'encoder_frozen':True,'limitation':'Common initialization is MLPO-pretrained; conditional comparison, not neutral from-scratch comparison. One decoder fit per classifier seed. Identity arm is a learned 64-D bottleneck, not a separate published obfuscation method.','epochs':20,'optimizer':'AdamW','lr':.0003,'split':split})

def e2():
    from scripts import run_celeba_attack_resistance as ca
    # Load original V4 training module exactly as the audited campaign does.
    sys.path.insert(0,str(V4))
    def import_file(name,p):
        spec=importlib.util.spec_from_file_location(name,p); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod
    pre=import_file('scripts.preflight_celeba_attributes',V4/'scripts/preflight_celeba_attributes.py')
    tr=import_file('celeba_train_mlpo_v4',V4/'scripts/celeba_train_mlpo.py')
    p=V4/'results_privacy/celeba_mlpo_training_20261029/best.pt'; expected='3463824019a2c24feb43b24dcfe1be58d24d10d4bd224a7f084bced483dec860'; assert sha256(p)==expected
    ck=torch.load(p,map_location='cpu',weights_only=True); model=tr.Model().to(DEVICE); model.load_state_dict(ck['model'],strict=True); model.eval().requires_grad_(False)
    root=ROOT.parent/'datasets/CelebA'
    if not (root/'list_attr_celeba.txt').is_file():
        candidates=list(root.rglob('list_attr_celeba.txt')); assert len(candidates)==1,candidates; root=candidates[0].parent
    channel=KeyedReleaseChannel(model.operator); data={}; ids={}; utility={}
    for offset,(split,count) in enumerate(zip(('train','val','test'),(20000,5000,5000))):
        ds=ca.CelebAAllAttributes(root,split); names=ds.attribute_names; private=[n for n in names if n not in ck['attributes']]; assert len(private)==37
        ix=np.sort(np.random.default_rng(71017+offset*1000003).choice(len(ds),count,replace=False)); loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,ix.tolist()),batch_size=128,shuffle=False,num_workers=0)
        g=torch.Generator(device='cpu').manual_seed(73001+offset); d={k:[] for k in ('unmasked_adapter','unmasked_modular','keyed_public','key_compromised','labels')}; ids[split]=[]
        with torch.no_grad():
            for _,names_batch,x,y in loader:
                h=model.hidden(x.to(DEVICE)); public=[]; recovered=[]; reference=[]
                for row in h:
                    rg=torch.Generator(device='cpu'); rg.set_state(g.get_state()); ref=model.operator.exact_forward(row.unsqueeze(0),generator=rg).squeeze(0).cpu(); s=channel.begin_session(row)
                    try:
                        pub=channel.public_release(s,generator=g); rec=channel.authorized_receiver_input(s,pub,dtype=h.dtype); assert torch.equal(ref,rec); assert torch.equal(rg.get_state(),g.get_state()); public.append(pub.float()/17); recovered.append(rec); reference.append(ref)
                    finally: s.close()
                d['unmasked_adapter'].append(h.cpu()); d['unmasked_modular'].append(torch.stack(reference)); d['keyed_public'].append(torch.stack(public)); d['key_compromised'].append(torch.stack(recovered)); d['labels'].append(y[:,[names.index(n) for n in private]]); ids[split].extend(names_batch)
        data[split]={k:torch.cat(v) for k,v in d.items()}; assert len(set(ids[split]))==count
    assert not(set(ids['train'])&set(ids['val']) or set(ids['train'])&set(ids['test']) or set(ids['val'])&set(ids['test']))
    save(OUT/'protocol.json',{'checkpoint':str(p),'sha256':expected,'private_attributes':private,'task_attributes':ck['attributes'],'ids_sha256':{k:hashlib.sha256('\n'.join(v).encode()).hexdigest() for k,v in ids.items()},'counts':{k:len(v) for k,v in ids.items()},'mask':'fresh OS-random session per image; public residues divided by q; compromised mask permits exact recovery','utility':'receiver-input equivalence verified for all 30000 observations; task AUROC not measured in this module'})
    results={}
    for condition in ('unmasked_adapter','unmasked_modular','keyed_public','key_compromised'):
        results[condition]={}
        for kind in ('linear','mlp'):
            runs=[]
            for seed in SEEDS:
                args=[]
                for split in ('train','val','test'): args.extend([data[split][condition],data[split]['labels']])
                r=ca.fit_attribute_attacker(*args,private,kind,seed,20,128,DEVICE); runs.append(r); print('E2',condition,kind,seed,r['mean_test_auc'],flush=True)
            results[condition][kind]={'runs':runs,'mean_auc':statistics.mean(r['mean_test_auc'] for r in runs),'sd_auc':statistics.stdev(r['mean_test_auc'] for r in runs)}; save(OUT/'results.json',results)

def e3():
    sv={'unprotected':{'path':'results_matched_table_i_classification_v2/svhn/unprotected/seed_20261017/best.pt','sha256':'f0f2ff0da408a29436f26b27f872b074d66f73ebc4b7e91187ecd946f7000920'},'mlpo':{'path':'results_svhn_stagea_recovery_v1/training/svhn/mlpo/seed_20261017/best.pt','sha256':'4bcfe352cb16c9a60b1e32bb6695ff66c60f8eb7ea98bf96c3a2371c40fb449d'}}
    results={}; args=SimpleNamespace(seed=20261017,warmup=10,timing_repeats=100)
    for dataset,manifest in [('cifar10',MAN['checkpoints']),('svhn',sv)]:
        _,val,_,split=loaders(dataset,str(DATA),20261017,64,workers=0,download=False); x=next(iter(val))[0]; results[dataset]={}
        for method in ('unprotected','mlpo'):
            m,ck=load(method,manifest[method],dataset); assert ck['split_index_sha256']==split['split_index_sha256']; m=m.to(DEVICE).eval().requires_grad_(False); obs=FrozenObservation(m,method,DEVICE)
            times=latency(obs,x,DEVICE,args); row={'checkpoint':manifest[method],'end_to_end':times}
            if method=='mlpo':
                samples={k:[] for k in ('encoder_adapter','session_and_public_release','authorized_recovery','receiver')}; channel=obs.channel; xx=x.to(DEVICE)
                def timed(k,fn):
                    torch.cuda.synchronize(); t=time.perf_counter(); v=fn(); torch.cuda.synchronize(); samples[k].append((time.perf_counter()-t)*1000); return v
                with torch.inference_mode():
                    for i in range(20):
                        h=timed('encoder_adapter',lambda:adapter_representation(m.net,xx)); g=torch.Generator(device='cpu').manual_seed(20261017+i)
                        def release():
                            sessions=[channel.begin_session(r) for r in h]; return sessions,[channel.public_release(s,generator=g) for s in sessions]
                        sessions,pubs=timed('session_and_public_release',release)
                        try: z=timed('authorized_recovery',lambda:torch.stack([channel.authorized_receiver_input(s,p).to(DEVICE) for s,p in zip(sessions,pubs)]))
                        finally:
                            for s in sessions:s.close()
                        timed('receiver',lambda:m.net.receiver(z))
                row['diagnostic_components_ms']={k:{'median':statistics.median(v),'raw':v} for k,v in samples.items()}; row['component_note']='Instrumented grouped path, distinct from uninstrumented historical inference; not additive.'
            results[dataset][method]=row
        results[dataset]['overhead_x']=results[dataset]['mlpo']['end_to_end']['median_ms']/results[dataset]['unprotected']['end_to_end']['median_ms']; save(OUT/'results.json',results)
    save(OUT/'protocol.json',{'batch':64,'warmup':10,'repeats':100,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'boundary':'resident input to logits, synchronized wall clock; CPU keyed work included, network excluded'})

if __name__=='__main__':
    module=sys.argv[1]; {'E1':e1,'E2':e2,'E3':e3}[module](); save(OUT/'completion.json',{'status':'COMPLETE','module':module}); print(module,'COMPLETE',flush=True)
'@
$root=Join-Path $PWD ('results_targeted_campaign_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $root | Out-Null
$py=Join-Path $root 'campaign.py'
[IO.File]::WriteAllText($py,$code,(New-Object System.Text.UTF8Encoding($false)))
$modules=if($Module -eq 'all'){@('E3','E2','E1')}else{@($Module)}
foreach($m in $modules){
    python -u $py $m (Join-Path $root $m)
    if($LASTEXITCODE -ne 0){throw "$m failed; prior outputs preserved in $root"}
}
Write-Host "COMPLETE: $root"
