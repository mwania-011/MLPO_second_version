#!/usr/bin/env python3
"""Read-only evidence consolidation; no attack or training is executed."""
import argparse, csv, hashlib, json, math
from pathlib import Path

def load(p):
    if not p.is_file(): raise FileNotFoundError(str(p))
    return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def finite(v):
    v=float(v)
    if not math.isfinite(v): raise ValueError('Nonfinite metric')
    return v

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--celeba',type=Path,required=True)
    ap.add_argument('--gradient',type=Path,required=True)
    ap.add_argument('--cifar',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists(): raise SystemExit('Refusing to overwrite output directory: '+str(a.output))
    attrp=a.celeba/'audit_readonly_outputs'/'audit_summary.json'
    gp=a.gradient/'gradient_validation_report.json'
    cp=a.gradient/'convergence_curves.csv'
    attr=load(attrp); grad=load(gp)
    if not cp.is_file(): raise FileNotFoundError(str(cp))
    if 'status' in grad and grad['status'] != 'PASS':
        raise ValueError('Gradient validation explicitly reports a non-PASS status')
    # Actual gradient-validation report schema.
    provenance_path = a.gradient / 'provenance.json'
    provenance = load(provenance_path)

    original_summaries = grad['baseline_summary_unchanged']

    # Independently verify original artifacts.
    artifact_hashes = provenance['baseline_artifact_sha256_before']

    if not artifact_hashes:
        raise ValueError('No baseline artifact hashes recorded')

    for filename, expected_hash in artifact_hashes.items():
        artifact = Path(filename)
        if not artifact.is_file():
            raise FileNotFoundError(str(artifact))
        if digest(artifact) != expected_hash:
            raise ValueError(
                'Baseline artifact hash mismatch: ' + str(artifact)
            )

    # Independently verify frozen checkpoint.
    checkpoint = Path(provenance['checkpoint'])
    if digest(checkpoint) != provenance['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint SHA256 mismatch')

    # Verify original gradient summaries against original artifact.
    original_report = load(a.celeba / 'gradient_inversion.json')

    for channel in (
        'unprotected',
        'protected_noise_known_upper_bound'
    ):
        expected = original_report[channel + '_summary']
        recorded = original_summaries[channel]

        for metric in ('n', 'mse_mean', 'mse_sd', 'psnr_mean_db'):
            if expected[metric] != recorded[metric]:
                raise ValueError(
                    'Original baseline summary mismatch: '
                    + channel + '/' + metric
                )

    # Read corrected gradient-validation summaries.
    un_summary = grad['unprotected_summary']
    pr_summary = grad['protected_noise_known_upper_bound_summary']

    pair = grad['paired_comparison']
    n = int(pair['n'])

    if (
        n != 32
        or int(un_summary['n']) != 32
        or int(pr_summary['n']) != 32
    ):
        raise ValueError('Expected 32 paired gradient images')

    # Verify exact matched image IDs.
    expected_ids = provenance['matched_ids']

    if len(expected_ids) != 32 or len(set(expected_ids)) != 32:
        raise ValueError('Invalid provenance image IDs')

    for channel in (
        'unprotected',
        'protected_noise_known_upper_bound'
    ):
        rows = grad[channel]
        ids = [row['id'] for row in rows]

        if len(ids) != 32 or ids != expected_ids:
            raise ValueError(
                'Gradient image ID/order mismatch: ' + channel
            )

    un = finite(un_summary['mse_mean'])
    pr = finite(pr_summary['mse_mean'])

    du = finite(
        un_summary['exact_observation_fit_mse_mean']
    )
    dp = finite(
        pr_summary['exact_observation_fit_mse_mean']
    )

    diff = finite(
        pair['mean_protected_minus_unprotected_mse']
    )

    if abs((pr-un)-diff)>1e-8: raise ValueError('Inconsistent paired mean difference')
    if int(pair['protected_higher_mse'])+int(pair['protected_lower_mse'])>n:
        raise ValueError('Invalid image sign counts')
    attr_rows=attr['attribute_summary']
    if {r['attacker'] for r in attr_rows}!={'linear','mlp'}: raise ValueError('Missing attribute attacker')
    if any(int(r['n_seeds'])!=3 for r in attr_rows): raise ValueError('Expected 3 attribute attacker seeds')
    # Validate convergence file, including presence of both channels, two restarts and 32 IDs.
    seen={}; trajectory={}
    with cp.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        for r in reader:
            key=(r['channel'],r['id'],int(r['restart']))
            step=int(r['step']); loss=finite(r['exact_observation_fit_mse'])
            if step in seen.setdefault(key,set()): raise ValueError('Duplicate convergence step: '+str(key))
            seen[key].add(step)
            trajectory.setdefault(key,[]).append((step,loss))
    channels={'unprotected','protected_noise_known_upper_bound'}
    if {k[0] for k in seen}!=channels: raise ValueError('Missing convergence channel')
    diagnostics=[]
    for channel in sorted(channels):
        ids={k[1] for k in seen if k[0]==channel}
        if len(ids)!=32: raise ValueError(f'Expected 32 IDs for {channel}; found {len(ids)}')
        for id_ in ids:
            if {k[2] for k in seen if k[:2]==(channel,id_)}!={0,1}:
                raise ValueError('Missing restart for '+id_)
        for restart in (0,1):
            paths=[sorted(trajectory[(channel,id_,restart)]) for id_ in ids]
            diagnostics.append({'channel':channel,'restart':restart,'n_images':len(paths),
                'initial_fit_mean':sum(p[0][1] for p in paths)/len(paths),
                'final_fit_mean':sum(p[-1][1] for p in paths)/len(paths),
                'best_recorded_fit_mean':sum(min(v for _,v in p) for p in paths)/len(paths),
                'n_final_worse_than_best':sum(p[-1][1]>min(v for _,v in p)+1e-10 for p in paths)})
    # Inspect CIFAR evidence without pretending an arbitrary file is an audited GAN result.
    if not a.cifar.is_dir(): raise FileNotFoundError(str(a.cifar))
    cifar_candidates=[]
    for p in sorted(a.cifar.rglob('*')):
        if p.is_file() and p.suffix.lower() in {'.json','.csv'} and len(cifar_candidates)<300:
            cifar_candidates.append({'relative_path':str(p.relative_to(a.cifar)),'sha256':digest(p)})
    gan_named=[v for v in cifar_candidates if 'gan' in v['relative_path'].lower()]
    status={
        'gradient_inversion':'EXECUTED; protected exact-fit convergence inadequate for strong adaptive-resistance claim',
        'attribute_inference':'EXECUTED; linear/MLP probes, 3 attacker seeds; not independently established SOTA',
        'gan_reconstruction':'EVIDENCE INVENTORIED; attack architecture, training and matched comparisons require source-level audit',
        'state_of_the_art_requirement':'NOT YET FULLY VERIFIED'
    }
    inputs=[attrp,gp,cp]
    result={'status':'EVIDENCE_CONSOLIDATED_NOT_SOTA_CERTIFIED','source_hashes':{str(p.resolve()):digest(p) for p in inputs},
        'gradient':{'n':n,'unprotected_mse':un,'protected_mse':pr,'paired_delta_mse':diff,
            'relative_delta_percent':100*diff/un,'bootstrap_95ci':pair['bootstrap_95ci'],
            'unprotected_exact_fit_mean':du,'protected_exact_fit_mean':dp,
            'convergence_diagnostics':diagnostics},'attribute_inference':attr_rows,
        'cifar_evidence':{'root':str(a.cifar.resolve()),'files_in_inventory':len(cifar_candidates),
            'gan_named_files':gan_named,'candidate_files':cifar_candidates},'assessment':status,
        'limitations':['Separate CelebA and CIFAR-10 campaigns; no cross-dataset pooling',
            'Gradient protected attacker knows exact realized noise',
            'Protected exact-fit loss remains high; stronger adaptive optimizer not yet validated',
            'Three attribute seeds represent attacker training runs, not target-model replicates',
            'GAN label alone does not establish an established state-of-the-art model inversion method']}
    a.output.mkdir(parents=True)
    (a.output/'evidence_manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# MLPO Attack Resistance â€” Evidence-Based Reviewer Assessment','',
        '**Status: partial fulfillment; state-of-the-art attack resistance not yet demonstrated.**','',
        '## Gradient-based inversion (CelebA)',
        f'- Matched images: {n}',f'- Unprotected reconstruction MSE: {un:.8f}',
        f'- Protected reconstruction MSE: {pr:.8f}',
        f'- Paired MSE difference (protected minus unprotected): {diff:.8f} ({100*diff/un:.2f}% relative)',
        f'- Paired bootstrap 95% interval: {pair["bootstrap_95ci"]}',
        f'- Exact observation-fit MSE: unprotected {du:.8g}; protected {dp:.8g}',
        '- **Interpretation:** observed reconstruction difference is small; high protected exact-fit loss prevents a strong adaptive-resistance conclusion.','',
        '## Attribute inference (CelebA)']
    for r in attr_rows:
        lines.append(f'- {r["attacker"]}: mean AUROC unprotected {r["unprotected_auc"]:.6f}, protected {r["protected_auc"]:.6f}, reduction {r["mean_auc_reduction"]:.6f}; {r["n_seeds"]} attacker seeds.')
    lines += ['','## GAN-based reconstruction (CIFAR-10)',
        f'- Inventoried {len(cifar_candidates)} JSON/CSV evidence files; {len(gan_named)} paths explicitly mention GAN.',
        '- **Status:** experiment artifacts require method and source-level audit before labeling the attack state-of-the-art.','',
        '## Remaining acceptance gates',
        '1. Verify GAN architecture, loss, training data, threat model, attacker budget, and per-seed matched baselines against source and artifacts.',
        '2. Validate a quantization-aware adaptive gradient attack with credible exact-forward convergence and best-iterate selection; report image MSE/PSNR.',
        '3. Audit per-attribute residual leakage and compare against established attribute-inference baselines.',
        '4. Report limitations and separate dataset-specific results; never substitute favorable metrics for attack-strength validation.','',
        'No training or attacks were rerun. Input artifacts were read only.']
    (a.output/'reviewer_assessment.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'output':str(a.output),'gradient_delta_mse':diff,
        'gan_named_files':len(gan_named),'remaining_gates':4},indent=2))
if __name__=='__main__': main()
