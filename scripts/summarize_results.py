import argparse,json,csv
from pathlib import Path
import numpy as np
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results-dir',default='./results'); a=p.parse_args(); root=Path(a.results_dir); rows=[]
    for f in root.glob('seed_*/stage_*/summary.json'):
        d=json.loads(f.read_text()); t=d.get('test',{})
        rows.append({'seed':d.get('seed'),'stage':d.get('stage'),'best_epoch':d.get('best_epoch'),'best_validation_accuracy':d.get('best_validation_accuracy'),'test_accuracy':d.get('test_accuracy',t.get('mean_single_release_accuracy')),'test_accuracy_release_std':t.get('std_release_accuracy'),'test_cross_entropy':d.get('test_cross_entropy',t.get('mean_test_cross_entropy')),'majority_vote_accuracy':t.get('majority_vote_accuracy'),'prediction_disagreement':t.get('prediction_disagreement'),'trainable_parameters':d.get('trainable_parameters')})
    if not rows: raise SystemExit(f'No summary.json files found under {root}')
    out=root/'aggregate.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('Wrote',out)
    for stage in sorted(set(r['stage'] for r in rows)):
        vals=[r['test_accuracy'] for r in rows if r['stage']==stage and r['test_accuracy'] is not None]
        if vals: print(f'{stage}: mean={np.mean(vals):.4f}, seed_std={np.std(vals,ddof=1) if len(vals)>1 else float("nan"):.4f}, n={len(vals)}')
