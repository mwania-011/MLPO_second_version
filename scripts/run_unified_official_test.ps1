$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub'
$env:PYTHONPATH = "$PWD;$PWD\mlpo_v5;$PWD\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$code = @'
import csv, json, statistics, hashlib, subprocess
from pathlib import Path
import torch
from torch.nn import functional as F
from scripts.run_matched_five_methods_v2 import MatchedModel, loaders
from scripts.evaluate_reconstruction_overhead_v1 import sha256
from scripts.verified_recovery.authentic_mlpo import adapter_representation
from mlpo_v5.keyed_release import KeyedReleaseChannel

old = Path('results_unified_five_method_v1/unified_seed_20261017')
out = Path('results_unified_official_test_v1')
manifest = json.loads((old/'checkpoint_manifest.json').read_text(encoding='utf-8-sig'))
assert torch.cuda.is_available(), 'CUDA required'
device = torch.device('cuda:0')
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
_, _, test, split = loaders('cifar10', r'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data', 20261017, 64, workers=0, download=False)
assert len(test.dataset)==10000
assert split['split_index_sha256']==manifest['split']['split_index_sha256']
models = {}
for method, rec in manifest['checkpoints'].items():
    p=Path(rec['path']); assert sha256(p)==rec['sha256'], p
    ck=torch.load(p,map_location='cpu',weights_only=True)
    assert ck['method']==method and ck['dataset']=='cifar10'
    assert ck['split_index_sha256']==split['split_index_sha256']
    model=MatchedModel(method); model.load_state_dict(ck['state_dict'],strict=True)
    models[method]=model.to(device).eval().requires_grad_(False)
assert set(models)=={'unprotected','gaussian_perturbation','learned_feature_obfuscation','quantization_only','mlpo'}
out.mkdir(exist_ok=False)
def save(name,obj):
    p=out/name; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(p)
save('checkpoint_manifest.json',manifest)
save('protocol.json',{'split':split,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'noise_seeds':list(range(810001,810011)),'comparison':'system-level; different training histories','training_configs':{m:json.loads(Path(r['path']).with_name('config.json').read_text(encoding='utf-8-sig')) if Path(r['path']).with_name('config.json').exists() else None for m,r in manifest['checkpoints'].items()}})
results={}
with torch.inference_mode():
    for method, model in models.items():
        runs=[]
        for seed in range(810001,810011) if method in ('mlpo','gaussian_perturbation') else [810001]:
            g=torch.Generator(device='cpu' if method=='mlpo' else device).manual_seed(seed)
            n=correct=refcorrect=disagree=0; loss=ref_loss=di=dl=0.0
            if method=='mlpo': channel=KeyedReleaseChannel(model.net.operator)
            for x,y in test:
                x,y=x.to(device),y.to(device)
                if method=='mlpo':
                    h=adapter_representation(model.net,x); refs=[]; auth=[]
                    for row in h:
                        rg=torch.Generator(device='cpu'); rg.set_state(g.get_state())
                        refs.append(model.net.operator.exact_forward(row.unsqueeze(0),generator=rg).squeeze(0))
                        session=channel.begin_session(row)
                        try:
                            public=channel.public_release(session,generator=g)
                            auth.append(channel.authorized_receiver_input(session,public,dtype=h.dtype).to(device))
                        finally: session.close()
                        assert torch.equal(rg.get_state(),g.get_state()), 'Noise stream mismatch'
                    a,b=torch.stack(refs),torch.stack(auth)
                    reference=model.net.receiver(a); logits=model.net.receiver(b)
                    di=max(di,(a-b).abs().max().item()); dl=max(dl,(reference-logits).abs().max().item())
                    disagree+=(reference.argmax(1)!=logits.argmax(1)).sum().item()
                    refcorrect+=(reference.argmax(1)==y).sum().item(); ref_loss+=F.cross_entropy(reference,y,reduction='sum').item()
                else: logits,_=model(x,generator=g)
                correct+=(logits.argmax(1)==y).sum().item(); n+=y.numel(); loss+=F.cross_entropy(logits,y,reduction='sum').item()
            assert n==10000
            record={'noise_seed':seed,'evaluated_images':n,'correct':correct,'accuracy_pct':100*correct/n,'cross_entropy':loss/n}
            if method=='mlpo': record.update(reference_accuracy_pct=100*refcorrect/n,reference_cross_entropy=ref_loss/n,max_receiver_input_diff=di,max_logit_diff=dl,prediction_disagreements=disagree)
            runs.append(record); print(method,record,flush=True)
        acc=[r['accuracy_pct'] for r in runs]; ce=[r['cross_entropy'] for r in runs]
        results[method]={'runs':runs,'mean_accuracy_pct':statistics.mean(acc),'sd_accuracy_pct':statistics.stdev(acc) if len(acc)>1 else None,'min_accuracy_pct':min(acc),'max_accuracy_pct':max(acc),'mean_cross_entropy':statistics.mean(ce)}
        save('classification_results.json',results)
runs=results['mlpo']['runs']; eq={'matched_evaluations':sum(r['evaluated_images'] for r in runs),'max_receiver_input_diff':max(r['max_receiver_input_diff'] for r in runs),'max_logit_diff':max(r['max_logit_diff'] for r in runs),'prediction_disagreements':sum(r['prediction_disagreements'] for r in runs),'reference_accuracy_pct':statistics.mean(r['reference_accuracy_pct'] for r in runs),'authorized_accuracy_pct':results['mlpo']['mean_accuracy_pct']}
eq['exact_equivalence']=all(eq[k]==0 for k in ('max_receiver_input_diff','max_logit_diff','prediction_disagreements'))
save('receiver_equivalence.json',eq)
rows=[]
for method, result in results.items():
    rec=manifest['checkpoints'][method]; assert sha256(Path(rec['path']))==rec['sha256']
    measured=[]
    for seed in (42017,42018,42019):
        folder=old/f'attacker_seed_{seed}'
        protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8-sig'))
        assert protocol['split']['split_index_sha256']==split['split_index_sha256']
        assert protocol['checkpoints'][method]['sha256']==rec['sha256']
        row=next(r for r in json.loads((folder/'measured_results.json').read_text(encoding='utf-8-sig')) if r['method']==method)
        assert row['checkpoint_sha256']==rec['sha256'] and row['n_test']==10000
        assert len(list(csv.DictReader((folder/f'{method}_per_image.csv').open(encoding='utf-8-sig'))))==10000
        if method=='mlpo': assert 'masked' in protocol['attacker_observations'][method].lower()
        measured.append(row)
    rows.append({'method':method,'test_accuracy_pct':result['mean_accuracy_pct'],'accuracy_sd_pct':result['sd_accuracy_pct'],'test_mse':statistics.mean(r['mse'] for r in measured),'test_psnr_db':statistics.mean(r['mean_per_image_psnr_db'] for r in measured),'test_ssim':statistics.mean(r['mean_per_image_ssim'] for r in measured),'overhead_x':statistics.mean(r['latency_overhead_x'] for r in measured)})
with (out/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
save('completion.json',{'status':'COMPLETE' if eq['exact_equivalence'] else 'EQUIVALENCE_FAILED','receiver_equivalence':eq,'comparison':rows})
print(json.dumps(eq,indent=2),flush=True)
assert eq['exact_equivalence'], 'Receiver equivalence failed; inspect saved results'
'@
$script = Join-Path $PWD 'run_unified_official_test_once.py'
if (Test-Path $script) { throw "Refusing to overwrite $script" }
[IO.File]::WriteAllText($script, $code, [Text.UTF8Encoding]::new($false))
python -u $script
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed; inspect terminal and partial results.' }
