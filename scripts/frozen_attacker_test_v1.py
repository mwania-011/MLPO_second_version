"""Two-stage immutable audit and official CIFAR-10/SVHN reconstruction test evaluation.

Requires existing scripts.run_matched_reconstruction_attacks_v1 and its dependencies.
Never trains, modifies, or overwrites a checkpoint. Only locally trusted weights-only files.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.run_matched_reconstruction_attacks_v1 import (
    METHODS, build_decoder, frozen_model, normal_params, to_rgb,
)
from scripts.verified_recovery.verified_core import make_datasets

SEEDS = (20261018, 20261019, 20261020)
DECODERS = ('mlp', 'conv')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def windowed_ssim(x, y):
    """Standard local SSIM: 11x11 Gaussian sigma=1.5, valid spatial support,
    channel-averaged then spatially averaged; RGB [0,1], K1=.01 K2=.03.
    """
    if x.shape != y.shape or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        raise ValueError('SSIM requires matched NCHW RGB 32x32 images')
    coords = torch.arange(11, device=x.device, dtype=torch.float64) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = torch.outer(g, g).to(dtype=x.dtype).reshape(1, 1, 11, 11).repeat(3, 1, 1, 1)
    def filt(t):
        return F.conv2d(t, kernel, groups=3)  # valid window, no boundary-padding bias
    mx, my = filt(x), filt(y)
    vx = (filt(x*x) - mx*mx).clamp_min(0)
    vy = (filt(y*y) - my*my).clamp_min(0)
    cov = filt(x*y) - mx*my
    c1, c2 = .01**2, .03**2
    result = ((2*mx*my+c1)*(2*cov+c2)) / ((mx*mx+my*my+c1)*(vx+vy+c2))
    return result.flatten(1).mean(1)


def checked_manifest(classifier_root, attacker_root, dataset, classifier_seed, split_hash, train_count, val_count):
    records = []
    classifiers = {}
    for method in METHODS:
        cp = classifier_root / dataset / method / f'seed_{classifier_seed}' / 'best.pt'
        if not cp.is_file():
            raise FileNotFoundError(cp)
        ck = torch.load(cp, map_location='cpu', weights_only=True)
        for k, expected in [('method', method), ('dataset', dataset), ('seed', classifier_seed),
                            ('split_index_sha256', split_hash)]:
            if ck.get(k) != expected:
                raise ValueError(f'Classifier {cp} invalid {k}: {ck.get(k)!r}')
        if ck.get('epoch', 0) < 1 or not isinstance(ck.get('state_dict'), dict):
            raise ValueError(f'Invalid classifier selected state: {cp}')
        classifiers[method] = {'path': str(cp.resolve()), 'sha256': sha(cp),
                               'selected_epoch': ck['epoch'], 'validation': ck['validation']}
        for decoder in DECODERS:
            for seed in SEEDS:
                folder = attacker_root / dataset / method / decoder / f'attacker_seed_{seed}'
                dp = folder / 'selected_decoder.pt'
                mp = folder / 'metrics.json'
                if not dp.is_file() or not mp.is_file():
                    raise FileNotFoundError(f'Missing selected decoder or metrics: {folder}')
                report = json.loads(mp.read_text(encoding='utf-8'))
                expected = {'method': method, 'decoder': decoder, 'attacker_seed': seed,
                            'dataset': dataset, 'classifier_seed': classifier_seed,
                            'split_index_sha256': split_hash,
                            'classifier_checkpoint_sha256': classifiers[method]['sha256'],
                            'official_test_evaluated': False,
                            'attacker_training_images': train_count,
                            'attacker_validation_images': val_count}
                for k, value in expected.items():
                    if report.get(k) != value:
                        raise ValueError(f'Metrics mismatch {mp} {k}: {report.get(k)!r} != {value!r}')
                if report.get('official_test') is not None:
                    raise ValueError(f'Test already reported in attacker training metrics: {mp}')
                selected = torch.load(dp, map_location='cpu', weights_only=True)
                if selected.get('epoch') != report.get('attacker_selected_epoch'):
                    raise ValueError(f'Selected epoch mismatch: {dp}')
                if selected.get('validation') != report.get('attack_validation'):
                    raise ValueError(f'Selected validation mismatch: {dp}')
                model = build_decoder(decoder)
                model.load_state_dict(selected['state_dict'], strict=True)
                records.append({'method': method, 'decoder': decoder, 'seed': seed,
                                'path': str(dp.resolve()), 'sha256': sha(dp),
                                'metrics_path': str(mp.resolve()), 'metrics_sha256': sha(mp),
                                'selected_epoch': selected['epoch'], 'validation': selected['validation']})
    assert len(records) == 18
    return classifiers, records


def freeze(args):
    _, _, _, meta = make_datasets(args.dataset, args.data_root, args.classifier_seed, download=False)
    expected = {'cifar10': (45000, 5000, 10000), 'svhn': (65932, 7325, 26032)}[args.dataset]
    if (meta['train_count'], meta['validation_count'], meta['official_test_count']) != expected:
        raise ValueError(f'Unexpected dataset sizes for {args.dataset}: {meta}')
    classifiers, records = checked_manifest(Path(args.classification_root), Path(args.attacker_root),
                                             args.dataset, args.classifier_seed, meta['split_index_sha256'], meta['train_count'], meta['validation_count'])
    manifest = {'schema': 'MLPO_FROZEN_ATTACKER_TEST_V1', 'dataset': args.dataset,
                'classifier_seed': args.classifier_seed, 'split_index_sha256': meta['split_index_sha256'],
                'counts': {'attack_train': meta['train_count'], 'validation': meta['validation_count'], 'official_test': meta['official_test_count']},
                'classifiers': classifiers, 'attackers': records,
                'status': 'FROZEN_AUDITED_NO_TEST_EVALUATION',
                'observation': 'Raw 64D adapter output before receiver; no keyed release',
                'method_status': 'Candidate methods, not verified published-method reproductions',
                'selection': 'Classifier validation accuracy; attacker validation MSE',
                'metric_spec': 'RGB [0,1], per-image MSE, per-image PSNR, 11x11 sigma=1.5 valid-window SSIM'}
    manifest_target = Path(args.manifest)
    if args.freeze_output_root:
        manifest_target = Path(args.freeze_output_root) / 'manifest.json'
    write_new(manifest_target, manifest)
    print(f'FROZEN: {len(records)} attacker checkpoints, {len(classifiers)} classifiers; {manifest_target}', flush=True)


def verify_frozen(manifest):
    for rec in list(manifest['classifiers'].values()) + manifest['attackers']:
        if sha(rec['path']) != rec['sha256']:
            raise RuntimeError(f'Frozen checkpoint hash changed: {rec["path"]}')
        if 'metrics_path' in rec and sha(rec['metrics_path']) != rec['metrics_sha256']:
            raise RuntimeError(f'Frozen metrics hash changed: {rec["metrics_path"]}')


def evaluate(args):
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'MLPO_FROZEN_ATTACKER_TEST_V1' or len(manifest['attackers']) != 18:
        raise ValueError('Invalid manifest')
    if manifest['dataset'] != args.dataset or manifest['classifier_seed'] != args.classifier_seed:
        raise ValueError('Manifest arguments differ')
    if args.deterministic:
        if args.device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG before starting Python')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    # Preflight ALL hashes, metadata, output paths BEFORE touching official test images.
    verify_frozen(manifest)
    _, _, test_set, meta = make_datasets(args.dataset, args.data_root, args.classifier_seed, download=False)
    if meta['split_index_sha256'] != manifest['split_index_sha256'] or len(test_set) != manifest['counts']['official_test']:
        raise RuntimeError('Dataset identity/split changed')
    c, r = checked_manifest(Path(args.classification_root), Path(args.attacker_root),
                            args.dataset, args.classifier_seed, meta['split_index_sha256'], meta['train_count'], meta['validation_count'])
    if c != manifest['classifiers'] or r != manifest['attackers']:
        raise RuntimeError('Manifest differs from current source artifacts')
    output = Path(args.output_root)
    if output.exists():
        raise FileExistsError(f'Output already exists; official test must not be rerun: {output}')
    if args.batch_size < 1:
        raise ValueError('Invalid batch size')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    output.mkdir(parents=True, exist_ok=False)
    # A single deterministic official test traversal per classifier, scoring six decoders
    # simultaneously. The same 10,000 images are reused for all attacks, without retraining.
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    mean, std = normal_params(meta, device)
    rows = []
    for method in METHODS:
        cp = manifest['classifiers'][method]['path']
        model, _, _ = frozen_model(cp, device, method, args.dataset, args.classifier_seed,
                                   meta['split_index_sha256'])
        selected = [x for x in manifest['attackers'] if x['method'] == method]
        decoders = []
        for rec in selected:
            obj = build_decoder(rec['decoder']).to(device)
            ck = torch.load(rec['path'], map_location='cpu', weights_only=True)
            obj.load_state_dict(ck['state_dict'], strict=True)
            obj.eval()
            decoders.append(obj)
        accum = [{'n': 0, 'mse': 0., 'psnr_db': 0., 'ssim_windowed': 0.} for _ in decoders]
        model.eval()
        with torch.inference_mode():
            for x, _ in loader:
                x = x.to(device)
                target = to_rgb(x, mean, std)
                _, z = model(x)
                if z.ndim != 2 or z.shape[1] != 64:
                    raise RuntimeError('Attacker-visible observation is not 64D')
                for decoder, total in zip(decoders, accum):
                    pred = decoder(z)
                    mse = (pred - target).square().flatten(1).mean(1)
                    psnr = -10 * torch.log10(mse.clamp_min(1e-12))
                    ssim = windowed_ssim(pred, target)
                    for name, values in [('mse', mse), ('psnr_db', psnr), ('ssim_windowed', ssim)]:
                        total[name] += float(values.double().sum().item())
                    total['n'] += len(x)
        for rec, total in zip(selected, accum):
            if total['n'] != manifest['counts']['official_test']:
                raise RuntimeError(f'Incomplete official test: {method} {rec}')
            row = {'method': method, 'decoder': rec['decoder'], 'attacker_seed': rec['seed'],
                   'images': total['n'], 'attacker_checkpoint_sha256': rec['sha256'],
                   'classifier_checkpoint_sha256': manifest['classifiers'][method]['sha256'],
                   'selected_epoch': rec['selected_epoch'],
                   **{k: total[k] / total['n'] for k in ('mse','psnr_db','ssim_windowed')}}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model, decoders
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summary = []
    for method in METHODS:
        for architecture in DECODERS:
            group = [x for x in rows if x['method'] == method and x['decoder'] == architecture]
            if len(group) != 3:
                raise RuntimeError('Incomplete seed group')
            summary.append({'method': method, 'decoder': architecture, 'n_attacker_seeds': 3,
                            'method_status': 'CANDIDATE_NOT_VERIFIED_PUBLISHED_REPRODUCTION',
                            **{metric: {'mean': float(np.mean([x[metric] for x in group])),
                                        'std_sample': float(np.std([x[metric] for x in group], ddof=1))}
                               for metric in ('mse','psnr_db','ssim_windowed')}})
    result = {'status': 'OFFICIAL_TEST_COMPLETE', 'manifest_sha256': sha(manifest_path),
              'dataset': args.dataset, 'test_images_per_attacker': manifest['counts']['official_test'], 'attacker_runs': rows, 'summary': summary,
              'test_use': 'Single evaluation campaign; no test-based selection or retraining',
              'limitations': 'One classifier training seed per method; candidate defense implementations; '
                             'attacker architectures MLP and Conv only; no formal privacy guarantee.'}
    write_new(output / 'official_test_results.json', result)
    print('OFFICIAL TEST COMPLETE: 18 attackers, 6 aggregate groups', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('freeze','evaluate'))
    p.add_argument('--dataset', default='cifar10', choices=('cifar10','svhn'))
    p.add_argument('--data-root', required=True)
    p.add_argument('--classification-root', default='results_baseline_50epoch_v1')
    p.add_argument('--attacker-root', default='results_matched_attack_v1')
    p.add_argument('--classifier-seed', type=int, default=20261017)
    p.add_argument('--manifest', default='results_frozen_attack_v1/manifest.json')
    p.add_argument('--output-root', default='results_frozen_official_test_v1')
    p.add_argument('--freeze-output-root', default=None, help='Freeze-only manifest directory (alternative to --manifest)')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--deterministic', action='store_true')
    args = p.parse_args()
    if args.stage == 'freeze':
        if args.freeze_output_root is None and args.output_root != 'results_frozen_official_test_v1':
            args.freeze_output_root = args.output_root
        freeze(args)
    else:
        if args.freeze_output_root is not None:
            p.error('--freeze-output-root is freeze-only')
        evaluate(args)

if __name__ == '__main__':
    main()
