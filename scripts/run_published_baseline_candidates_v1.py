"""Isolated, validation-only MLPO baseline *candidate* trainer.

Implements matched 64-D split representations for splitnn64, nopeek_style,
pan_style, and dp_sgd_candidate. None is claimed to reproduce a specific paper.
The actual MLPO pathway is intentionally not approximated here.
No official test loader is created or iterated by this script.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

try:
    from scripts.baseline_objectives_v2 import distance_correlation, reverse_gradient, ReconstructionAdversary
except ImportError:
    from baseline_objectives_v2 import distance_correlation, reverse_gradient, ReconstructionAdversary

METHODS = ('splitnn64', 'nopeek_style', 'pan_style', 'dp_sgd_candidate')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deterministic_epoch_loader(dataset, batch_size, seed, epoch, pin_memory=False):
    """Fresh epoch generator: order is independent of earlier iterator consumption."""
    generator = torch.Generator().manual_seed(int(seed) * 1000003 + int(epoch))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                      generator=generator, pin_memory=pin_memory)


class Split64(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.adapter = nn.Linear(512, 64)
        self.receiver = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Linear(512, 10))

    def forward(self, x):
        features = self.adapter(self.encoder(x))
        return self.receiver(features), features


def load_train_validation(dataset, root, seed):
    """Import the audited dataset split utility; never instantiate official test."""
    from scripts.verified_recovery.verified_core import make_datasets
    # The source utility constructs a test object but does not iterate it.
    train, val, _unused_test, meta = make_datasets(dataset, root, seed, download=False)
    return train, val, meta


def validate(model, dataset, batch_size, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total = correct = 0
    loss_sum = 0.
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss_sum += F.cross_entropy(logits, y, reduction='sum').item()
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
    if total != len(dataset):
        raise RuntimeError('Validation incomplete')
    return {'accuracy_pct': 100 * correct / total, 'cross_entropy': loss_sum / total,
            'evaluated_images': total}


def atomic_save(path, payload):
    temp = path.with_suffix(path.suffix + '.tmp')
    with open(temp, 'wb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_json(path, payload):
    temp = path.with_suffix(path.suffix + '.tmp')
    with open(temp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def make_optimizer(model, method, args, train_dataset):
    if method != 'dp_sgd_candidate':
        return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9,
                               weight_decay=5e-4), None, None
    try:
        from opacus import PrivacyEngine
    except ImportError as exc:
        raise RuntimeError('DP-SGD requires Opacus. Install compatible opacus/torch; no fallback allowed.') from exc
    # Opacus requires a DataLoader to prepare the private optimizer.
    # Privacy accounting is persisted per epoch; resuming DP-SGD is blocked below.
    loader = deterministic_epoch_loader(train_dataset, args.batch_size, args.seed, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    engine = PrivacyEngine(accountant='prv')
    model, optimizer, private_loader = engine.make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=args.noise_multiplier, max_grad_norm=args.max_grad_norm)
    return optimizer, (model, private_loader), engine


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=('cifar10', 'svhn'))
    p.add_argument('--method', required=True, choices=METHODS)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-root', default='results_six_method_candidates_v1')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=.01)
    p.add_argument('--nopeek-lambda', type=float, default=.1)
    p.add_argument('--pan-lambda', type=float, default=.1)
    p.add_argument('--noise-multiplier', type=float, default=1.0)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--delta', type=float, default=1e-5)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-epochs-this-invocation', type=int)
    p.add_argument('--deterministic', action='store_true')
    a = p.parse_args(argv)
    if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0 or a.seed < 0:
        p.error('Invalid training parameters')
    if a.nopeek_lambda < 0 or a.pan_lambda < 0:
        p.error('Regularization coefficients must be nonnegative')
    if a.noise_multiplier <= 0 or a.max_grad_norm <= 0 or not 0 < a.delta < 1:
        p.error('Invalid DP parameters')
    if a.method == 'dp_sgd_candidate' and (a.resume or a.max_epochs_this_invocation):
        p.error('DP-SGD resume/partial runs require separately verified accountant restoration')
    if a.max_epochs_this_invocation is not None and a.max_epochs_this_invocation < 1:
        p.error('max-epochs-this-invocation must be positive')
    return a


def main(argv=None):
    a = arguments(argv)
    if a.deterministic:
        if a.device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    set_seed(a.seed)
    root = Path(a.output_root) / a.dataset / a.method / f'seed_{a.seed}'
    latest = root / 'latest.pt'
    if a.resume:
        if not latest.is_file():
            raise FileNotFoundError(f'No resumable checkpoint: {latest}')
    elif root.exists():
        raise FileExistsError(f'Output already exists: {root}')
    train, val, split = load_train_validation(a.dataset, a.data_root, a.seed)
    device = torch.device(a.device)
    model = Split64().to(device)
    adversary = ReconstructionAdversary(64, (3, 32, 32)).to(device) if a.method == 'pan_style' else None
    optimizer, dp, engine = make_optimizer(model, a.method, a, train)
    if dp:
        model, private_loader = dp
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    args_record = {k: v for k, v in vars(a).items() if k not in ('resume', 'max_epochs_this_invocation')}
    if a.resume:
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['args'] != args_record or saved['split'] != split:
            raise RuntimeError('Resume arguments or split changed')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        if adversary:
            adversary.load_state_dict(saved['adversary'], strict=True)
        restore_rng(saved['rng'])
        history = saved['history']
        start = saved['epoch'] + 1
        best = saved['best']
        if len(history) != start - 1:
            raise RuntimeError('Resume history mismatch')
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(root / 'config.json', {'args': args_record, 'split': split,
            'official_test_evaluated': False,
            'method_status': 'CANDIDATE_NOT_PUBLISHED_REPRODUCTION',
            'privacy_metrics': None})
        history, start, best = [], 1, -1.
    adv_optimizer = torch.optim.Adam(adversary.parameters(), lr=.001) if adversary else None
    if a.resume and adversary:
        adv_optimizer.load_state_dict(saved['adversary_optimizer'])
    end = min(a.epochs, start + a.max_epochs_this_invocation - 1) if a.max_epochs_this_invocation else a.epochs
    for epoch in range(start, end + 1):
        model.train()
        if adversary:
            adversary.train()
        loader = private_loader if dp else deterministic_epoch_loader(train, a.batch_size, a.seed, epoch,
                                                                       pin_memory=a.device.startswith('cuda'))
        running, count = 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, z = model(x)
            loss = F.cross_entropy(logits, y)
            if a.method == 'nopeek_style':
                loss = loss + a.nopeek_lambda * distance_correlation(x, z)
            if adversary:
                # GRL minimizes reconstruction loss for adversary while maximizing it for encoder.
                recon = adversary(reverse_gradient(z, 1.0))
                loss = loss + a.pan_lambda * F.mse_loss(recon, x)
                adv_optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            if not dp:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            if adversary:
                adv_optimizer.step()
            running += float(loss.detach()) * len(y)
            count += len(y)
        if not dp and count != len(train):
            raise RuntimeError('Incomplete training epoch')
        val_metrics = validate(model, val, a.batch_size, device)
        record = {'epoch': epoch, 'train_loss': running / count,
                  'validation': val_metrics}
        if engine:
            record['dp'] = {'epsilon': float(engine.get_epsilon(a.delta)), 'delta': a.delta,
                            'noise_multiplier': a.noise_multiplier, 'max_grad_norm': a.max_grad_norm,
                            'accountant': 'prv'}
        history.append(record)
        if val_metrics['accuracy_pct'] > best:
            best = val_metrics['accuracy_pct']
            atomic_save(root / 'best.pt', {'state_dict': model.state_dict(), 'epoch': epoch,
                'method': a.method, 'dataset': a.dataset, 'seed': a.seed,
                'validation': val_metrics, 'split_index_sha256': split['split_index_sha256'],
                'dp': record.get('dp'), 'method_status': 'CANDIDATE_NOT_PUBLISHED_REPRODUCTION'})
        scheduler.step()
        atomic_save(latest, {'epoch': epoch, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'adversary': adversary.state_dict() if adversary else None,
            'adversary_optimizer': adv_optimizer.state_dict() if adv_optimizer else None,
            'rng': rng_state(), 'history': history, 'best': best,
            'args': args_record, 'split': split})
        atomic_json(root / 'history.json', history)
        print(json.dumps(record, allow_nan=False), flush=True)
    atomic_json(root / 'classification_validation.json', {'status': 'VALIDATION_COMPLETE' if end == a.epochs else 'PAUSED_RESUMABLE',
        'method': a.method, 'dataset': a.dataset, 'seed': a.seed, 'best_validation_accuracy_pct': best,
        'official_test_evaluated': False, 'reconstruction_metrics': None,
        'warning': 'Candidate baseline only. Not a verified published method or privacy result.'})


if __name__ == '__main__':
    main()
