#!/usr/bin/env python3
"""Read-only audit of completed CelebA attack-resistance JSON reports.
No model training, no attack execution, no edits to original evidence.
"""
import argparse, json, hashlib, csv
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def ci(x, seed=71017, B=20000):
    x=np.asarray(x,dtype=float)
    rng=np.random.default_rng(seed)
    means=np.empty(B)
    for k in range(0,B,1000):
        m=min(1000,B-k)
        means[k:k+m]=x[rng.integers(0,len(x),(m,len(x)))].mean(axis=1)
    return [float(z) for z in np.quantile(means,[.025,.975])]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results-dir',type=Path,required=True)
    a=p.parse_args(); root=a.results_dir.resolve()
    af=root/'attribute_inference_report.json'; gf=root/'gradient_inversion.json'
    if not af.is_file() or not gf.is_file():raise SystemExit('Both JSON files must exist in results-dir')
    attr=json.loads(af.read_text(encoding='utf-8-sig'))
    grad=json.loads(gf.read_text(encoding='utf-8-sig'))
    channels=['unprotected','protected']; kinds=['linear','mlp']
    rows=[]; per_attr=[]; problems=[]
    for kind in kinds:
        u=attr['attribute_inference']['unprotected'][kind]['runs']
        v=attr['attribute_inference']['protected'][kind]['runs']
        um={int(r['seed']):r for r in u}; vm={int(r['seed']):r for r in v}
        if set(um)!=set(vm):raise ValueError(f'Attacker seeds differ for {kind}')
        seeds=sorted(um)
        aucdiff=[]; badiff=[]
        for s in seeds:
            x=um[s]; y=vm[s]
            aucdiff.append(float(x['mean_test_auc'])-float(y['mean_test_auc']))
            badiff.append(float(x['mean_test_balanced_accuracy'])-float(y['mean_test_balanced_accuracy']))
            ux={r['attribute']:r for r in x['test_metrics']}; vy={r['attribute']:r for r in y['test_metrics']}
            if set(ux)!=set(vy):raise ValueError(f'Attribute mismatch: {kind} seed={s}')
            for name in sorted(ux):
                per_attr.append(dict(attacker=kind,seed=s,attribute=name,
                    unprotected_auc=float(ux[name]['auc']),protected_auc=float(vy[name]['auc']),
                    auc_reduction=float(ux[name]['auc'])-float(vy[name]['auc']),
                    prevalence=float(vy[name]['prevalence'])))
        rows.append(dict(attacker=kind,n_seeds=len(seeds),unprotected_auc=float(np.mean([um[s]['mean_test_auc'] for s in seeds])),
                         protected_auc=float(np.mean([vm[s]['mean_test_auc'] for s in seeds])),
                         mean_auc_reduction=float(np.mean(aucdiff)),
                         seed_sd_auc_reduction=float(np.std(aucdiff,ddof=1)) if len(seeds)>1 else None,
                         mean_balanced_accuracy_reduction=float(np.mean(badiff))))
    us={r['id']:r for r in grad['unprotected']}; ps={r['id']:r for r in grad['protected_noise_known_upper_bound']}
    if len(us)!=len(grad['unprotected']) or len(ps)!=len(grad['protected_noise_known_upper_bound']):raise ValueError('Duplicate gradient image IDs')
    if set(us)!=set(ps):raise ValueError('Gradient image IDs are not paired')
    ids=sorted(us); diff=np.array([float(ps[i]['mse'])-float(us[i]['mse']) for i in ids])
    delta=dict(n=len(ids),mean_unprotected_mse=float(np.mean([us[i]['mse'] for i in ids])),
               mean_protected_mse=float(np.mean([ps[i]['mse'] for i in ids])),
               mean_paired_mse_increase=float(diff.mean()),
               relative_mean_mse_increase_percent=float(100*diff.mean()/np.mean([us[i]['mse'] for i in ids])),
               paired_bootstrap_95ci_mean_increase=ci(diff),
               n_protected_higher_mse=int(np.sum(diff>0)),n_protected_lower_mse=int(np.sum(diff<0)),
               n_equal=int(np.sum(diff==0)),
               mean_psnr_change_db=float(np.mean([ps[i]['psnr_db']-us[i]['psnr_db'] for i in ids])))
    for kind in kinds:
        names=sorted({r['attribute'] for r in per_attr if r['attacker']==kind})
        for name in names:
            rr=[r for r in per_attr if r['attacker']==kind and r['attribute']==name]
            if len(rr)!=rows[kinds.index(kind)]['n_seeds']:problems.append(f'Missing {kind}/{name} seed')
    summary={'source_sha256':{af.name:sha(af),gf.name:sha(gf)},'sample_counts':attr.get('sample_counts'),
             'checkpoint_sha256':attr.get('checkpoint_sha256'),'attribute_summary':rows,
             'gradient_paired_summary':delta,'limitations':[
                 'Three attacker seeds are repeated attacker fits, not independent target-model training runs.',
                 'Attribute test prediction scores/labels are absent; cannot compute paired image-level AUROC confidence intervals from this JSON alone.',
                 'Gradient confidence interval is conditional on these 32 images and fixed attack configuration; not a security guarantee.',
                 'Protected gradient attacker knows the realized noise; it is not the public-only threat model.',
                 'Gradient attack uses batch-level restart selection and a backward surrogate; validation or corrected rerun is required before strong claims.',
                 'GAN/U-Net/conv v7 results are a separate dataset/campaign and should not be pooled numerically with CelebA.'
             ],'warnings':problems}
    out=root/'audit_readonly_outputs';out.mkdir(exist_ok=True)
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if per_attr:
        with (out/'attribute_per_seed.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(per_attr[0]));w.writeheader();w.writerows(per_attr)
    aggregate=[]
    for kind in kinds:
        names=sorted({r['attribute'] for r in per_attr if r['attacker']==kind})
        for name in names:
            rr=[r for r in per_attr if r['attacker']==kind and r['attribute']==name]
            aggregate.append(dict(attacker=kind,attribute=name,prevalence=rr[0]['prevalence'],
              unprotected_auc_mean=float(np.mean([r['unprotected_auc'] for r in rr])),
              protected_auc_mean=float(np.mean([r['protected_auc'] for r in rr])),
              auc_reduction_mean=float(np.mean([r['auc_reduction'] for r in rr]))))
    with (out/'attribute_by_attribute.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    print(json.dumps({'audit_output':str(out),'attribute_summary':rows,'gradient_paired_summary':delta,'warnings':problems},indent=2))
    print('NOTE: No experiments rerun. No original artifacts modified.')
if __name__=='__main__':main()
