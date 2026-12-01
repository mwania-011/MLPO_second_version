import argparse,json,statistics,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--directory',required=True);a=p.parse_args();root=Path(a.directory)
rows=[]
for f in root.glob('*.json'):
 if f.name in ('campaign.json','summary.json'):continue
 d=json.loads(f.read_text(encoding='utf-8-sig'))
 if d.get('schema')!='mlpo-attack-resistance-v1':continue
 rows.append({'attack':d['attack'],'condition':d['condition'],'seed':d['seed'],'count':d['metrics']['count'],'mse':d['metrics']['mse']})
if not rows:raise RuntimeError('No completed reports')
groups={}
for r in rows:groups.setdefault((r['attack'],r['condition']),[]).append(r)
result=[]
for (attack,condition),v in sorted(groups.items()):
 vals=[r['mse'] for r in v];result.append({'attack':attack,'condition':condition,'n_seeds':len(vals),'mse_mean':statistics.mean(vals),'mse_sd':statistics.stdev(vals) if len(vals)>1 else None,'evaluation':'historical validation only'})
with (root/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=result[0].keys());w.writeheader();w.writerows(result)
(root/'summary.json').write_text(json.dumps({'rows':result,'matched_unprotected_control':any(r['condition']=='unprotected' for r in result),'official_test_accessed':False},indent=2))
print(json.dumps(result,indent=2))
