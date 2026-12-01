"""Read-only, fail-closed MLPO Attack Resistance preflight. Python stdlib only."""
import argparse, csv, hashlib, json, pathlib, sys

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--repo',type=pathlib.Path,required=True)
 ap.add_argument('--celeba',type=pathlib.Path,required=True)
 ap.add_argument('--stage-a',type=pathlib.Path)
 ap.add_argument('--stage-c',type=pathlib.Path)
 a=ap.parse_args(); root=a.repo.resolve(); c=a.celeba.resolve()
 checks={}; notes=[]
 def check(name,ok,detail): checks[name]={'pass':bool(ok),'detail':str(detail)}
 for name in ('list_attr_celeba.txt','list_eval_partition.txt','img_align_celeba'):
  p=c/name; check('celeba_'+name,p.is_dir() if name=='img_align_celeba' else p.is_file(),p)
 if (c/'list_attr_celeba.txt').is_file():
  with (c/'list_attr_celeba.txt').open(encoding='utf-8') as f:
   header=f.readline().strip(); names=f.readline().split()
  check('celeba_attribute_header',header=='202599' and len(names)==40, f'count={header}; attributes={len(names)}')
 if (c/'list_eval_partition.txt').is_file():
  with (c/'list_eval_partition.txt').open(encoding='utf-8') as f:
   count=sum(1 for line in f if line.strip())
  check('celeba_partitions',count==202599,f'rows={count}')
 runs=root/'results_mlpo_attack_v7'/'r2_attack_20261115_140520'
 channels=['unprotected','v4_public','v5_public','v5_compromised']; attacks=['conv','unet','gan']; rows=[]
 for channel in channels:
  for attack in attacks:
   p=runs/f'{channel}_{attack}'/'report.json'
   try:
    r=json.loads(p.read_text(encoding='utf8'))
    rr=r['results']; seeds=[int(x['seed']) for x in rr]
    assert len(rr)==3 and len(set(seeds))==3
    for x in rr:
     assert float(x['test']['mse'])>=0
     assert float(x['validation_mse'])>=0
     assert len(x['checkpoint_sha256'])==64
     rows.append({'channel':channel,'attack':attack,'seed':int(x['seed']),'mse':float(x['test']['mse']),'psnr':float(x['test']['psnr'])})
    check(f'v7_{channel}_{attack}',True,f'3 reports, seeds={seeds}')
   except Exception as exc:check(f'v7_{channel}_{attack}',False,f'{p}: {type(exc).__name__}: {exc}')
 for kind,p in [('stage_a',a.stage_a),('stage_c',a.stage_c)]:
  check('celeba_'+kind+'_checkpoint_supplied',p is not None and p.is_file(),p or 'NOT PROVIDED')
  if p is not None and p.is_file():notes.append(f'{kind} SHA256 {sha(p)}; DATASET/TRAINING COMPATIBILITY NOT VERIFIED')
 src=root/'scripts'/'v7_attacks.py'; check('gradient_source',src.is_file(),src)
 if src.is_file():
  txt=src.read_text(encoding='utf8'); check('gradient_requires_surrogate','--forward-model' in txt or 'args.forward_model' in txt,'Existing attack requires differentiable TorchScript forward model; exact MLPO attack not established')
 out=root/'attack_resistance_preflight';out.mkdir(exist_ok=True)
 (out/'preflight_report.json').write_text(json.dumps({'checks':checks,'notes':notes,'status':'PREFLIGHT_ONLY_NOT_EXPERIMENTAL_COMPLETION'},indent=2),encoding='utf8')
 if rows:
  with (out/'v7_report_inventory.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for k,v in checks.items():print(('PASS' if v['pass'] else 'BLOCK'),k,':',v['detail'])
 print('REPORT:',out/'preflight_report.json')
 print('NEXT: supply verified CelebA-trained Stage A/Stage C checkpoints and exact frozen differentiable MLPO forward operator; run attacks on local GPU.')
 return 0 if all(v['pass'] for v in checks.values()) else 2
if __name__=='__main__':sys.exit(main())
