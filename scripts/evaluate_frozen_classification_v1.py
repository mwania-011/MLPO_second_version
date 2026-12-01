"""Evaluate validation-selected Split64 candidate checkpoints on official test exactly once.
No optimizer, training, checkpoint writes, or checkpoint selection occurs here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

METHODS = ('splitnn64', 'nopeek_style', 'pan_style')
SIZES = {'cifar10': 10000, 'svhn': 26032}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_metadata(ckpt, config, dataset, method, seed, split):
    if not isinstance(ckpt, dict) or not isinstance(config, dict):
        raise RuntimeError('Invalid checkpoint or config payload')
    expected = {'dataset': dataset, 'method': method, 'seed': seed}
    for k, value in expected.items():
        if ckpt.get(k) != value or config.get('args', {}).get(k) != value:
            raise RuntimeError(f'Identity mismatch: {k}')
    if ckpt.get('method_status') != 'CANDIDATE_NOT_PUBLISHED_REPRODUCTION':
        raise RuntimeError('Unexpected checkpoint method status')
    if ckpt.get('split_index_sha256') != split['split_index_sha256']:
        raise RuntimeError('Checkpoint split fingerprint mismatch')
    saved_split = config.get('split', {})
    if saved_split != json.loads(json.dumps(split)):
        raise RuntimeError('Config dataset/split metadata mismatch')
    if config.get('official_test_evaluated') is not False:
        raise RuntimeError('Expected a validation-only training config')
    if not isinstance(ckpt.get('epoch'), int) or ckpt['epoch'] < 1:
        raise RuntimeError('Invalid selected epoch')
    if ckpt['epoch'] > int(config['args'].get('epochs', 0)):
        raise RuntimeError('Selected epoch exceeds configured training epochs')
    if not isinstance(ckpt.get('state_dict'), dict):
        raise RuntimeError('Checkpoint state_dict missing')
    if not isinstance(ckpt.get('validation'), dict):
        raise RuntimeError('Checkpoint validation metrics missing')


def evaluate(model, test, device, batch_size):
    loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            if logits.ndim != 2 or logits.shape != (len(y), 10):
                raise RuntimeError('Unexpected logits shape')
            loss_sum += torch.nn.functional.cross_entropy(logits, y, reduction='sum').item()
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += len(y)
    if total != len(test):
        raise RuntimeError(f'Incomplete official test: {total} / {len(test)}')
    return {'correct_predictions': correct, 'evaluated_images': total,
            'accuracy_pct': 100.0 * correct / total, 'cross_entropy': loss_sum / total}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=tuple(SIZES))
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--seed', type=int, default=20261017)
    p.add_argument('--data-root', required=True)
    p.add_argument('--classification-root', required=True)
    p.add_argument('--output-root', required=True)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--deterministic', action='store_true')
    a = p.parse_args(argv)
    if a.seed < 0 or a.batch_size < 1:
        p.error('Invalid seed or batch size')
    return a


def main(argv=None):
    a = arguments(argv)
    if a.deterministic:
        if a.device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    source = Path(a.classification_root) / a.dataset / a.method / f'seed_{a.seed}'
    checkpoint_path = source / 'best.pt'
    config_path = source / 'config.json'
    result_path = Path(a.output_root) / a.dataset / a.method / f'seed_{a.seed}' / 'official_test_classification.json'
    if result_path.exists():
        raise FileExistsError(f'Refusing to overwrite official test result: {result_path}')
    if not checkpoint_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f'Missing classifier checkpoint/config: {source}')
    # Snapshot hashes before loading and ensure they remain unchanged afterward.
    before = {'checkpoint': sha256(checkpoint_path), 'config': sha256(config_path)}
    config = json.loads(config_path.read_text(encoding='utf-8'))
    from scripts.verified_recovery.verified_core import make_datasets
    from scripts.run_published_baseline_candidates_v1 import Split64
    _, _, test, split = make_datasets(a.dataset, a.data_root, a.seed, download=False)
    if len(test) != SIZES[a.dataset]:
        raise RuntimeError('Official test size mismatch')
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    validate_metadata(ckpt, config, a.dataset, a.method, a.seed, split)
    model = Split64()
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.to(torch.device(a.device))
    metrics = evaluate(model, test, torch.device(a.device), a.batch_size)
    after = {'checkpoint': sha256(checkpoint_path), 'config': sha256(config_path)}
    if before != after:
        raise RuntimeError('Source artifacts changed during evaluation')
    record = {
        'status': 'OFFICIAL_TEST_CLASSIFICATION_COMPLETE',
        'method_status': 'CANDIDATE_NOT_PUBLISHED_REPRODUCTION',
        'dataset': a.dataset, 'method': a.method, 'classifier_seed': a.seed,
        'selected_epoch': ckpt['epoch'], 'selected_validation': ckpt['validation'],
        'split_index_sha256': split['split_index_sha256'],
        'classifier_checkpoint_sha256': before['checkpoint'], 'config_sha256': before['config'],
        'test_augmentation': False, 'test_shuffle': False,
        'metrics': metrics,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create avoids accidental overwrites, including concurrent processes.
    with result_path.open('x', encoding='utf-8') as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
