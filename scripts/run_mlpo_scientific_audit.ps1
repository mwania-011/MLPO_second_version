$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$code = @'
import os, json, csv, hashlib, re, datetime
from pathlib import Path
root=Path.cwd()
base=root/'results_unified_official_test_v1'
old=root/'results_unified_five_method_v1'/'unified_seed_20261017'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
manifest=read(base/'checkpoint_manifest.json')
completion=read(base/'completion.json')
assert completion['status']=='COMPLETE'
out=root/('results_scientific_audit_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
out.mkdir()
def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8')
rows=[]
for method,r in manifest['checkpoints'].items():
    p=root/r['path']; config=p.with_name('config.json'); history=p.with_name('history.json')
    actual=sha(p) if p.is_file() else None
    rows.append(dict(method=method,path=str(p.relative_to(root)),expected_sha256=r['sha256'],actual_sha256=actual,hash_match=actual==r['sha256'],selected_epoch=r.get('epoch'),initialization=r.get('initialization'),config=read(config) if config.exists() else None,history_epochs=len(read(history)) if history.exists() else None))
save('baseline_fairness.json',{'status':'REVIEW_REQUIRED','checkpoints':rows,'split':manifest['split'],'interpretation':'System-level comparison; initialization and representation architecture differ. Exact masking equivalence does not isolate the full operator.'})
with (out/'experimental_provenance.csv').open('w',newline='',encoding='utf-8') as f:
    fields=['method','path','expected_sha256','actual_sha256','hash_match','selected_epoch','history_epochs']; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
patterns={'adaptive_attack':r'attack|reconstruct|decoder|gradient|r2_', 'repeated_release':r'repeat|linkab|identification|gallery|b2[_.]|paired|shuffl', 'celeba_attribute':r'celeba|attribute|auroc', 'overhead_reconciliation':r'overhead|latency|profil|timing|benchmark|svhn'}
records={k:[] for k in patterns}; errors=[]
# Scan only small structured evidence, never load model weights or raw image data.
for folder,dirs,files in os.walk(root):
    dirs[:]=[d for d in dirs if d.lower() not in {'.git','.venv','venv','__pycache__','data','datasets','node_modules'} and not d.startswith('results_scientific_audit_')]
    for name in files:
        p=Path(folder)/name; rel=str(p.relative_to(root)); lower=rel.lower()
        if p.suffix.lower() not in {'.json','.csv','.txt','.md'}: continue
        groups=[k for k,v in patterns.items() if re.search(v,lower)]
        if not groups: continue
        try:
            size=p.stat().st_size
            if size>2_000_000 or re.search(r'per_image|split_indices|train_indices|test_indices',lower): continue
            raw=p.read_text(encoding='utf-8-sig',errors='replace')
            if p.suffix.lower()=='.json':
                evidence=json.loads(raw)
            else:
                lines=raw.splitlines(); evidence={'line_count':len(lines),'header':lines[:3],'matching_lines':[{'line':i+1,'text':s[:1200]} for i,s in enumerate(lines) if re.search(r'auroc|mse|psnr|ssim|latency|overhead|checkpoint|sha256|attacker|release|confidence|bootstrap|split|accuracy|epoch|seed|7\.36|15\.19',s,re.I)][:35]}
            item={'path':rel,'sha256':sha(p),'bytes':size,'evidence':evidence}
            for k in groups: records[k].append(item)
        except Exception as e: errors.append({'path':rel,'error':str(e)})
requirements={'adaptive_attack':['attacker architecture and knowledge','training/validation/test separation','checkpoint binding','attack optimization and controls'], 'repeated_release':['release counts and session policy','multi-observation attacker training','paired/shuffled controls','uncertainty and sample counts'], 'celeba_attribute':['attribute names and prevalence','split and sample counts','per-attribute AUROC','utility and checkpoint provenance'], 'overhead_reconciliation':['baseline and protected raw latency','same batch size and timing boundary','warmup and synchronization','SVHN 7.36x provenance']}
for k,items in records.items():
    save(k+'_audit.json' if k!='overhead_reconciliation' else k+'.json',{'status':'REVIEW_REQUIRED' if items else 'NO_CANDIDATES_FOUND','candidate_count':len(items),'required_manual_checks':requirements[k],'candidates':items})
with (out/'manuscript_results.csv').open('w',newline='',encoding='utf-8') as f:
    data=completion['comparison']; w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
summary={'status':'INVENTORY_COMPLETE_REVIEW_REQUIRED','checkpoint_hashes_pass':all(r['hash_match'] for r in rows),'baseline_training_matched':False,'receiver_equivalence':completion['receiver_equivalence'],'candidate_counts':{k:len(v) for k,v in records.items()},'scan_errors':errors,'scope':'Local V5 repository; structured files <=2 MB; candidate discovery is not scientific validation','citation_correction':'Manual manuscript reference correction required','output':str(out)}
save('scientific_readiness.json',summary)
print(json.dumps(summary,indent=2))
# Bundle structured evidence for review; no weights or datasets.
import zipfile
with zipfile.ZipFile(out/'audit_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in out.iterdir():
        if p.suffix in {'.json','.csv'}: z.write(p,p.name)
print('UPLOAD:',out/'audit_bundle.zip')
'@
$code | python -
if ($LASTEXITCODE -ne 0) { throw "Audit failed: $LASTEXITCODE" }
