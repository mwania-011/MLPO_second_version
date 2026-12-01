"""Read-only V7 integrity and paired reconstruction analysis. Requires numpy."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np

CHANNELS=('unprotected','v4_public','v5_public','v5_compromised')
ATTACKS=('conv','unet','gan')
SEEDS=(20261018,20261019,20261020)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--bundle',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    if a.bootstrap<100: p.error('bootstrap must be >=100')
    a.output.mkdir(parents=True,exist_ok=True)
    issues=[]; reports={}; per={}; seedrows=[]; bundle_hash=digest(a.bundle) if a.bundle and a.bundle.is_file() else None
    reference_ids=None
    for c in CHANNELS:
      for t in ATTACKS:
        folder=a.root/f'{c}_{t}'; rp=folder/'report.json'
        if not rp.is_file():issues.append(f'MISSING_REPORT {rp}');continue
        r=json.loads(rp.read_text(encoding='utf-8'));reports[c,t]=r
        if bundle_hash and r.get('source_sha256','').lower()!=bundle_hash.lower():issues.append(f'BUNDLE_HASH {c} {t}')
        if len(r.get('results',[]))!=3:issues.append(f'SEED_COUNT {c} {t}')
        seen=set()
        for s in r.get('results',[]):
          seed=int(s['seed']); seen.add(seed)
          ck=folder/f'{t}_seed{seed}.pt'; npz=folder/f'{t}_seed{seed}_per_image.npz'
          if not ck.is_file():issues.append(f'MISSING_CHECKPOINT {ck}')
          elif digest(ck).lower()!=s['checkpoint_sha256'].lower():issues.append(f'CHECKPOINT_HASH {ck}')
          hist=s.get('history',[]); be=int(s['best_epoch']); vm=float(s['validation_mse'])
          if not hist or be!=int(min(hist,key=lambda x:x['validation_mse'])['epoch']):issues.append(f'BEST_EPOCH {c} {t} {seed}')
          if hist and not np.isclose(vm,min(float(x['validation_mse']) for x in hist),atol=1e-9):issues.append(f'BEST_VAL {c} {t} {seed}')
          if not npz.is_file():issues.append(f'MISSING_PER_IMAGE {npz}');continue
          with np.load(npz,allow_pickle=False) as z:
            if not {'ids','mse','psnr'}.issubset(z.files):issues.append(f'NPZ_KEYS {npz}');continue
            ids=z['ids'].astype(str); mse=np.asarray(z['mse'],dtype=np.float64);psnr=np.asarray(z['psnr'],dtype=np.float64)
          if len(ids)!=10000 or len(mse)!=len(ids) or len(psnr)!=len(ids):issues.append(f'COUNT {c} {t} {seed}')
          if len(set(ids))!=len(ids):issues.append(f'DUPLICATE_IDS {c} {t} {seed}')
          if reference_ids is None:reference_ids=ids.copy()
          elif not np.array_equal(ids,reference_ids):issues.append(f'UNMATCHED_IDS {c} {t} {seed}')
          if not np.isfinite(mse).all() or (mse<0).any() or not np.isfinite(psnr).all():issues.append(f'NONFINITE {c} {t} {seed}')
          if not np.isclose(mse.mean(),float(s['test']['mse']),atol=1e-7):issues.append(f'MSE_AGGREGATE {c} {t} {seed}')
          if not np.isclose(psnr.mean(),float(s['test']['psnr']),atol=1e-5):issues.append(f'PSNR_AGGREGATE {c} {t} {seed}')
          per[c,t,seed]=mse
          seedrows.append({'channel':c,'attack':t,'seed':seed,'best_epoch':be,'test_mse':float(mse.mean()),'test_psnr':float(psnr.mean()),'checkpoint_sha256':s['checkpoint_sha256']})
        if seen!=set(SEEDS):issues.append(f'SEEDS {c} {t} {sorted(seen)}')
    with (a.output/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
      w=csv.DictWriter(f,fieldnames=['channel','attack','seed','best_epoch','test_mse','test_psnr','checkpoint_sha256']);w.writeheader();w.writerows(seedrows)
    summary=[]; comparisons=[]; rng=np.random.default_rng(71017)
    for c in CHANNELS:
      for t in ATTACKS:
        x=[r for r in seedrows if r['channel']==c and r['attack']==t]
        if len(x)==3:
          v=np.array([r['test_mse'] for r in x]); ps=np.array([r['test_psnr'] for r in x]);summary.append({'channel':c,'attack':t,'n_seeds':3,'mean_mse':float(v.mean()),'sd_mse':float(v.std(ddof=1)),'mean_psnr':float(ps.mean()),'sd_psnr':float(ps.std(ddof=1))})
    # Cluster bootstrap by image ID; average paired differences across the three matched attacker seeds.
    # Seed variability is reported separately; the image-level CI is conditional on these three trained attackers.
    for t in ATTACKS:
      for baseline in ('unprotected','v4_public','v5_compromised'):
        keys=[(c,t,s) for c in (baseline,'v5_public') for s in SEEDS]
        if not all(k in per for k in keys):continue
        base=np.stack([per[baseline,t,s] for s in SEEDS]); target=np.stack([per['v5_public',t,s] for s in SEEDS])
        diff=(target-base).mean(axis=0); den=base.mean(axis=0)
        draws=[]; n=len(diff)
        for _ in range(a.bootstrap):
          idx=rng.integers(0,n,size=n);draws.append(100*diff[idx].mean()/den[idx].mean())
        comparisons.append({'attack':t,'baseline':baseline,'comparison':'v5_public minus baseline','absolute_mse_difference':float(diff.mean()),'relative_mse_percent':float(100*diff.mean()/den.mean()),'image_bootstrap_ci95_low_percent':float(np.quantile(draws,.025)),'image_bootstrap_ci95_high_percent':float(np.quantile(draws,.975)),'note':'Image-cluster bootstrap conditional on 3 trained seeds; not a seed-generalization CI'})
    def writecsv(name,rows):
      if rows:
        with (a.output/name).open('w',newline='',encoding='utf-8') as f:
          w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    writecsv('summary.csv',summary);writecsv('paired_comparisons.csv',comparisons)
    gates={'artifact_integrity':('PASS' if not issues and len(per)==36 and bundle_hash else 'FAIL_OR_INCOMPLETE'),'attacker_knowledge':'REQUIRES_MANUAL_SOURCE_AUDIT','baseline_adequacy':'REQUIRES_MANUAL_SOURCE_AUDIT','gradient_exact_forward':'NOT_VERIFIED','celeba_compatible_observations':'NOT_VERIFIED','celeba_license_review':'REQUIRES_USER_CONFIRMATION'}
    result={'gates':gates,'bundle_sha256':bundle_hash,'per_seed_sets':len(per),'issues':issues,'limitations':['Image bootstrap does not quantify training-seed uncertainty','Matched IDs do not independently prove pixel tensors identical across channels','No SSIM in existing reports','No gradient or attribute attack results were generated']}
    (a.output/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Results:',a.output)
    if issues or len(per)!=36 or not bundle_hash:raise SystemExit(2)
if __name__=='__main__':main()
