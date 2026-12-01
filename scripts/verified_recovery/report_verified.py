"""Fail closed: do not generate a privacy-utility table without genuine measured attacks."""
import argparse, json, math, statistics
from pathlib import Path
from verified_core import sha256

def collect(root,expected_seeds):
    rows=[]
    for p in sorted(Path(root).glob('classification/*/*/*/seed_*/classification.json')):
        data=json.loads(p.read_text(encoding='utf8'))
        if data['status']!='CLASSIFICATION_MEASURED_NOT_PRIVACY_VERIFIED': continue
        ckpt=p.parent/'best.pt'
        if not ckpt.exists() or sha256(ckpt)!=data['checkpoint_sha256']:
            raise RuntimeError(f'Checkpoint mismatch: {p}')
        history=json.loads((p.parent/'history.json').read_text(encoding='utf8'))
        if len(history)!=data['epochs_completed'] or any(x['processed_images']!=data['train_samples_per_epoch'] for x in history):
            raise RuntimeError(f'Incomplete epochs: {p}')
        if data['seed'] not in expected_seeds: continue
        rows.append(data)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='results_verified_v2')
    p.add_argument('--seeds',type=int,nargs='+',default=[20261017,20261018,20261019])
    a=p.parse_args()
    rows=collect(a.root,set(a.seeds))
    grouped={}
    for row in rows:
        key=(row['dataset'],row['architecture'],row['method'])
        grouped.setdefault(key,{})[row['seed']]=row['official_test']['accuracy_pct']
    if not grouped: raise SystemExit('NO VERIFIED CLASSIFICATION RUNS. No table generated.')
    print('CLASSIFICATION-ONLY TABLE (NOT PRIVACY-UTILITY VERIFIED)')
    print('Dataset | Architecture | Method | Seeds | Accuracy mean ± sample SD')
    for key,seeds in sorted(grouped.items()):
        if set(seeds)!=set(a.seeds):
            print(f'INCOMPLETE {key}: present={sorted(seeds)}, required={a.seeds}')
            continue
        vals=[seeds[s] for s in a.seeds]
        print(f'{key[0]} | {key[1]} | {key[2]} | {len(vals)} | {statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}')
    print('\nPRIVACY-UTILITY TABLE WITHHELD: No verified MLPO keyed-release attack, matched baselines, and overhead protocol.')

if __name__=='__main__': main()
