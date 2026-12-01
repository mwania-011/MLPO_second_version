"""Pretrained CIFAR-10 MLPO pilot using the original Stage A split.

Run from the MLPO-v5 repository root. Never writes to historical artifacts.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from scripts.verified_recovery.authentic_mlpo import forward_with_observation
from scripts.verified_recovery.staged_initialization import initialize_staged_model
from scripts.verified_recovery.verified_core import loaders, sha256

EXPECTED = {
    20261017: (
        '581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47',
        'c608ff86f8ff52f738bf4e64aa80c627e39501406230d17e5266d92461285a28',
    ),
    20261018: (
        'b16420a77150c5c34279c57843a46e554e13a076ef37d63c1818682828b26726',
        '735524a0cb26eb424ce14f3ea81030911f90939c10228a70e8ae64ae8514d131',
    ),
}


def save_json(path, obj):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def unwrap_subset(ds):
    # The verified recovery loader creates Subset objects over transform-specific
    # CIFAR datasets. We must use the original full dataset, not index a Subset
    # with global CIFAR indices.
    if not isinstance(ds, Subset):
        raise TypeError(f'Expected a Subset dataset; got {type(ds).__name__}. Stop rather than risk incorrect indices.')
    if isinstance(ds.dataset, Subset):
        raise TypeError('Nested Subset is unsupported; inspect loader before proceeding.')
    if len(ds.dataset) != 50000:
        raise ValueError(f'Expected original 50000-image CIFAR dataset; got {len(ds.dataset)}')
    return ds.dataset


def evaluate(model, loader, device, seed):
    model.eval()
    gen = torch.Generator(device=device.type)
    gen.manual_seed(seed)
    correct = total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits, _ = forward_with_observation(model, x, noise_generator=gen)
            loss_sum += F.cross_entropy(logits, y, reduction='sum').item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    return {'accuracy_pct': 100.0 * correct / total,
            'cross_entropy': loss_sum / total,
            'evaluated_images': total, 'noise_seed': seed,
            'releases_per_image': 1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--artifact-root', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-root', default='results_pretrained_mlpo_pilot_v1')
    p.add_argument('--seed', type=int, default=20261017, choices=sorted(EXPECTED))
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--encoder-lr', type=float, default=1e-5)
    p.add_argument('--head-lr', type=float, default=1e-4)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--workers', type=int, default=0)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error('epochs and batch-size must be positive')
    if args.encoder_lr <= 0 or args.head_lr <= 0:
        p.error('learning rates must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; requested GPU training pilot')
    device = torch.device(f'cuda:{args.gpu}')
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    root = Path(args.artifact_root).resolve()
    split_file = root / f'results/seed_{seed}/splits/seed_{seed}.json'
    split = json.loads(split_file.read_text(encoding='utf-8'))
    train_indices = [int(i) for i in split['train_indices']]
    val_indices = [int(i) for i in split['val_indices']]
    train_set, val_set = set(train_indices), set(val_indices)
    if (len(train_indices), len(val_indices)) != (45000, 5000):
        raise RuntimeError('Unexpected historical split sizes')
    if len(train_set) != 45000 or len(val_set) != 5000 or train_set & val_set:
        raise RuntimeError('Historical split contains duplicates or overlap')
    if train_set | val_set != set(range(50000)):
        raise RuntimeError('Historical split does not cover CIFAR-10 training set')

    base_train, base_val, _, dataset_meta = loaders(
        'cifar10', args.data_root, seed, args.batch_size,
        workers=args.workers, download=False)
    train_dataset = Subset(unwrap_subset(base_train.dataset), train_indices)
    val_dataset = Subset(unwrap_subset(base_val.dataset), val_indices)
    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, generator=train_gen,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers,
                            pin_memory=True)

    model, provenance = initialize_staged_model(root, seed, *EXPECTED[seed])
    model = model.to(device)
    opt = torch.optim.Adam([
        {'params': model.encoder.parameters(), 'lr': args.encoder_lr},
        {'params': model.adapter.parameters(), 'lr': args.head_lr},
        {'params': model.receiver.parameters(), 'lr': args.head_lr},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    output = Path(args.output_root).resolve() / 'cifar10' / f'seed_{seed}'
    # Refuse to overwrite or mix with any previous experiment.
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update({'status': 'PILOT_NOT_FOR_PUBLICATION',
                   'split_path': str(split_file),
                   'split_sha256': sha256(split_file),
                   'historical_split_train_count': len(train_indices),
                   'historical_split_val_count': len(val_indices),
                   'initialization': provenance,
                   'recovery_dataset_metadata': dataset_meta,
                   'test_evaluated': False})
    save_json(output / 'config.json', config)
    history = []
    best_acc = -1.0
    print('PILOT START:', output, flush=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits, _ = forward_with_observation(model, x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0,
                                           error_if_nonfinite=True)
            opt.step()
            total_loss += loss.item() * y.numel()
            total += y.numel()
        metrics = evaluate(model, val_loader, device, seed + 100000)
        record = {'epoch': epoch, 'train_loss': total_loss / total,
                  'validation': metrics, 'epoch_seconds': time.perf_counter() - started,
                  'encoder_lr': opt.param_groups[0]['lr'],
                  'head_lr': opt.param_groups[1]['lr']}
        history.append(record)
        if metrics['accuracy_pct'] > best_acc:
            best_acc = metrics['accuracy_pct']
            checkpoint = {'state_dict': model.state_dict(), 'epoch': epoch,
                          'validation': metrics, 'split_sha256': sha256(split_file),
                          'initialization': provenance}
            tmp = output / 'best.pt.tmp'
            torch.save(checkpoint, tmp)
            os.replace(tmp, output / 'best.pt')
        scheduler.step()
        save_json(output / 'history.json', history)
        print(json.dumps(record), flush=True)
    save_json(output / 'summary.json', {
        'status': 'PILOT_COMPLETE_NO_OFFICIAL_TEST',
        'seed': seed, 'best_validation_accuracy_pct': best_acc,
        'best_epoch': torch.load(output / 'best.pt', map_location='cpu',
                                 weights_only=True)['epoch'],
        'scratch_pilot_best_validation_accuracy_pct': 24.62,
        'validation_improvement_percentage_points': best_acc - 24.62,
        'official_test_evaluated': False,
        'privacy_metrics_measured': False})
    print('PILOT COMPLETE:', output / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
