"""Read-only validation-only robustness audit of the frozen MLPO v4 checkpoint.

Never trains, changes checkpoint, or evaluates official test images.
"""
import argparse
import hashlib
import json
import os
import random
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo, forward_with_observation, adapter_representation
from scripts.verified_recovery.verified_core import loaders


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, loader, device, seed, collect_predictions=False):
    model.eval()
    generator = torch.Generator(device=device.type).manual_seed(seed)
    total = correct = 0
    loss_sum = 0.0
    preds = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _ = forward_with_observation(model, images, noise_generator=generator)
        prediction = logits.argmax(1)
        correct += (prediction == labels).sum().item()
        loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        total += labels.numel()
        if collect_predictions:
            preds.append(prediction.cpu())
    result = {'noise_seed': seed, 'accuracy_pct': 100.0 * correct / total,
              'cross_entropy': loss_sum / total, 'evaluated_images': total,
              'correct_predictions': correct}
    return result, (torch.cat(preds) if collect_predictions else None)


@torch.no_grad()
def saturation_probe(model, loader, device):
    model.eval()
    images, _ = next(iter(loader))
    h = adapter_representation(model, images.to(device))
    bound = float(model.adapter_bound)
    return {'saturation_fraction_at_0p95': float((h.abs() / bound >= .95).float().mean().item()),
            'fraction_outside_0p8_band': float((h.abs() / bound > .8).float().mean().item()),
            'bounded_representation_std': float(h.float().std().item()),
            'probe_images': int(images.size(0))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', default='results_mlpo_saturation_v4_seed20261017')
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-root', default='results_mlpo_v4_noise_audit_v1')
    p.add_argument('--seed', type=int, default=20261017)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--expected-sha256', default='05550a9d1b111e135f06cb7d5d07d72aeecb5eb65633cdd02ec14f27b497373a')
    args = p.parse_args()
    if args.repeats < 2 or args.batch_size < 1:
        p.error('repeats >= 2 and batch-size >= 1 required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before running')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f'cuda:{args.gpu}')

    run_dir = Path(args.run_root).resolve() / 'cifar10' / f'seed_{args.seed}'
    checkpoint = run_dir / 'best.pt'
    actual_hash = sha256(checkpoint)
    if actual_hash.lower() != args.expected_sha256.lower():
        raise RuntimeError(f'Checkpoint SHA256 mismatch: {actual_hash}')
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if ckpt.get('epoch') != 32 or ckpt.get('validation', {}).get('accuracy_pct') != 90.64:
        raise RuntimeError('Unexpected checkpoint epoch or validation record')
    if ckpt.get('args', {}).get('seed') != args.seed:
        raise RuntimeError('Checkpoint seed mismatch')
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    if config['args']['seed'] != args.seed:
        raise RuntimeError('Run config seed mismatch')
    # Construct the identical model architecture; load all parameters strictly.
    model = build_authentic_mlpo().to(device)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.eval()

    _train_unused, validation, _test_unused, metadata = loaders(
        'cifar10', args.data_root, args.seed, args.batch_size, workers=0, download=False)
    del _train_unused, _test_unused
    expected_meta = ckpt.get('dataset_metadata', {})
    if metadata.get('split_index_sha256') != expected_meta.get('split_index_sha256'):
        raise RuntimeError('Validation split fingerprint mismatch')

    output_dir = Path(args.output_root).resolve() / 'cifar10' / f'seed_{args.seed}'
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite existing audit: {output_dir}')
    original_seed = args.seed + 100000
    seeds = [original_seed] + [args.seed + 200000 + i for i in range(args.repeats)]
    results = []
    reference_preds = None
    for i, seed in enumerate(seeds):
        row, predictions = evaluate(model, validation, device, seed, collect_predictions=True)
        if i == 0:
            reference_preds = predictions
            row['disagreement_vs_original_seed_pct'] = 0.0
            if abs(row['accuracy_pct'] - ckpt['validation']['accuracy_pct']) > 1e-9:
                raise RuntimeError('Original noise-seed validation accuracy did not reproduce; stopping audit')
        else:
            row['disagreement_vs_original_seed_pct'] = float((predictions != reference_preds).float().mean().item() * 100)
        results.append(row)
        print('EVALUATION:', json.dumps(row), flush=True)
    independently_seeded = results[1:]
    accuracies = [r['accuracy_pct'] for r in independently_seeded]
    report = {'status': 'VALIDATION_ONLY_FIXED_CHECKPOINT_NO_OFFICIAL_TEST',
              'checkpoint_sha256': actual_hash, 'checkpoint_epoch': ckpt['epoch'],
              'original_validation_record': ckpt['validation'],
              'original_seed_reproduced': True, 'dataset_split_sha256': metadata['split_index_sha256'],
              'saturation_probe': saturation_probe(model, validation, device),
              'independent_noise_seed_count': len(independently_seeded),
              'accuracy_mean_pct': statistics.mean(accuracies),
              'accuracy_sample_std_pct': statistics.stdev(accuracies),
              'accuracy_min_pct': min(accuracies), 'accuracy_max_pct': max(accuracies),
              'evaluations': results, 'official_test_evaluated': False,
              'privacy_metrics_measured': False,
              'interpretation': 'Noise-realization robustness for one fixed trained checkpoint; not training-seed replication.'}
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / 'noise_robustness.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('COMPLETE:', json.dumps({k: report[k] for k in ('accuracy_mean_pct','accuracy_sample_std_pct','accuracy_min_pct','accuracy_max_pct','independent_noise_seed_count')}), flush=True)
    print('WROTE:', path, flush=True)


if __name__ == '__main__':
    main()
