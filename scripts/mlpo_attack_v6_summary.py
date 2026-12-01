"""Paired per-image, per-seed uncertainty. No pseudoreplication across seeds."""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--bootstrap',type=int,default=2000);a=p.parse_args()
 groups=defaultdict(dict)
 for path in Path(a.directory).glob('*.json'):
  r=json.loads(path.read_text(encoding='utf-8'))
  if r.get('schema')!='mlpo-v6-matched-reconstruction-v1':continue
  k=(r['protocol']['protocol'],r['protocol']['aggregation'],r['protocol']['seed'],r['protocol']['releases'] if r['protocol']['condition']!='unprotected' else 10)
  groups[k][r['protocol']['condition']]=r
 report=[];rng=np.random.default_rng(71017)
 for key,items in sorted(groups.items()):
  if not all(c in items for c in ('unprotected','v5_public','known_mask')):continue
  base=items['unprotected'];ids=base['evaluation_ids'];results={}
  for c in ('unprotected','v5_public','known_mask'):
   x=items[c]
   if x['evaluation_ids']!=ids:raise RuntimeError(f'Unpaired IDs: {key} {c}')
   if x['protocol']['source_sha256']!=base['protocol']['source_sha256']:raise RuntimeError('Source mismatch')
   if x['protocol']['evaluation_ids_sha256']!=base['protocol']['evaluation_ids_sha256']:raise RuntimeError('Split mismatch')
   mse=np.asarray(x['per_image_mse'],dtype=float);results[c]={'mse':float(mse.mean()),'psnr_from_mean_mse_db':float(-10*np.log10(max(float(mse.mean()),1e-15))),'beats_mean_image':x['attacker_beats_mean_image']}
  for c in ('v5_public','known_mask'):
   delta=np.asarray(items[c]['per_image_mse'])-np.asarray(base['per_image_mse']);n=len(delta)
   means=np.asarray([delta[rng.integers(0,n,size=n)].mean() for _ in range(a.bootstrap)])
   results[c]['paired_delta_mse_vs_unprotected']=float(delta.mean());results[c]['paired_bootstrap_95pct_ci']=[float(v) for v in np.quantile(means,[.025,.975])]
  report.append({'protocol':key[0],'aggregation':key[1],'seed':key[2],'releases':key[3],'images':len(ids),'results':results})
 dest=Path(a.directory)/'paired_summary_v6.json'
 if dest.exists():raise FileExistsError(dest)
 with dest.open('x',encoding='utf-8') as f:json.dump({'schema':'mlpo-v6-paired-summary','comparisons':report,'limitations':['Bootstrap is conditional on this evaluation set; seeds are not independent image samples','Dominant state concentration must be reported','No privacy superiority is assumed']},f,indent=2)
 print(json.dumps({'summary':str(dest),'complete_paired_comparisons':len(report)},indent=2))
if __name__=='__main__':main()
