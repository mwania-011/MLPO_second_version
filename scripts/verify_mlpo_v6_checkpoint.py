"""Read-only, fresh-process validation of an MLPO v6 checkpoint; never evaluates test."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from scripts.verified_recovery.staged_initialization import initialize_staged_model
from scripts.verified_recovery.verified_core import loaders
from scripts.run_mlpo_stability_v6 import evaluate


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--artifact-root', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    path = Path(args.checkpoint).resolve()
    before = digest(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt.get('checkpoint_kind') != 'raw':
        raise ValueError('Expected a raw-model checkpoint')
    seed = int(ckpt['initialization']['seed'])
    if seed != int(ckpt['args']['seed']):
        raise ValueError('Seed mismatch')
    metadata_saved = ckpt['dataset_metadata']
    _, validation, test_unused, metadata_now = loaders(
        'cifar10', args.data_root, seed, int(ckpt['args']['batch_size']),
        workers=0, download=False)
    del test_unused
    for key in ('split_seed', 'split_index_sha256', 'validation_count', 'normalization'):
        if metadata_now[key] != metadata_saved[key]:
            raise ValueError(f'Dataset metadata mismatch for {key}: {metadata_now[key]} != {metadata_saved[key]}')
    provenance = ckpt['initialization']
    model, current_provenance = initialize_staged_model(
        args.artifact_root, seed, provenance['stage_a_sha256'], provenance['b1_sha256'])
    for key in ('stage_a_sha256', 'b1_sha256', 'matrix_seed', 'adapter_temperature'):
        if current_provenance[key] != provenance[key]:
            raise ValueError(f'Initialization provenance mismatch for {key}')
    model.load_state_dict(ckpt['state_dict'], strict=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to match the original evaluation environment')
    device = torch.device(f'cuda:{args.gpu}')
    model.to(device).eval()
    recorded = ckpt['validation']
    result = evaluate(model, validation, device, int(recorded['noise_seed']))
    if digest(path) != before:
        raise RuntimeError('Checkpoint changed during evaluation')
    accuracy_match = abs(result['accuracy_pct'] - recorded['accuracy_pct']) < 1e-9
    ce_delta = abs(result['cross_entropy'] - recorded['cross_entropy'])
    print(json.dumps({
        'checkpoint_sha256': before,
        'checkpoint_epoch': ckpt['epoch'],
        'recorded_validation': recorded,
        'recomputed_validation': result,
        'accuracy_exact_match': accuracy_match,
        'cross_entropy_absolute_difference': ce_delta,
        'cross_entropy_match_within_1e-5': ce_delta <= 1e-5,
        'official_test_evaluated': False,
    }, indent=2))
    if not accuracy_match or ce_delta > 1e-5:
        raise SystemExit('VALIDATION REPRODUCTION FAILED')
    print('VALIDATION REPRODUCTION PASSED')


if __name__ == '__main__':
    main()
