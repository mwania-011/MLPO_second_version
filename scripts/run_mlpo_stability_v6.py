"""MLPO v6: matched v4 training with parallel EMA stability audit.

Run from the MLPO-v5 repository root. Never evaluates the official test set.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.train_pretrained_mlpo import EXPECTED
from scripts.verified_recovery.authentic_mlpo import (
    adapter_representation,
    forward_with_observation,
)
from scripts.verified_recovery.staged_initialization import initialize_staged_model
from scripts.verified_recovery.verified_core import loaders


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def atomic_checkpoint(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def configure_encoder(model, epoch, freeze_epochs):
    trainable = epoch > freeze_epochs
    for p in model.encoder.parameters():
        p.requires_grad_(trainable)
    if not trainable:
        model.encoder.eval()
    else:
        for module in model.encoder.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    return trainable


def module_grad_norm(module):
    norms = [torch.linalg.vector_norm(p.grad.detach().float())
             for p in module.parameters() if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms)).item())


@torch.no_grad()
def evaluate(model, loader, device, noise_seed):
    model.eval()
    gen = torch.Generator(device=device.type).manual_seed(noise_seed)
    correct = total = 0
    loss_sum = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits, _ = forward_with_observation(model, images, noise_generator=gen)
        loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.numel()
    return {'accuracy_pct': 100.0 * correct / total,
            'cross_entropy': loss_sum / total,
            'evaluated_images': total,
            'noise_seed': noise_seed}


@torch.no_grad()
def representation_probe(model, images):
    model.eval()
    h = adapter_representation(model, images)
    # h = bound*tanh(raw/(bound*T)); saturation threshold is |tanh| >= .95.
    bound = float(model.adapter_bound)
    saturation = (h.abs() / bound >= .95).float().mean().item()
    return {'bounded_representation_saturation_fraction': float(saturation),
            'bounded_representation_std': float(h.float().std().item()),
            'fraction_outside_0p8_band': float((h.abs() / bound > .8).float().mean().item())}


def saturation_penalty(h, bound, threshold):
    """Smooth penalty for bounded coordinates outside the unsaturated band.

    The forward operator is unchanged; this regularizes only the adapter output.
    """
    scaled = h / bound
    return torch.relu(scaled.abs() - threshold).square().mean()


@torch.no_grad()
def ema_update(ema_model, model, decay):
    live = model.state_dict()
    shadow = ema_model.state_dict()
    for key, value in shadow.items():
        source = live[key].detach()
        if torch.is_floating_point(value):
            value.mul_(decay).add_(source, alpha=1.0 - decay)
        else:
            value.copy_(source)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifact-root', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-root', default='results_mlpo_saturation_v4')
    p.add_argument('--saturation-weight', type=float, default=0.5)
    p.add_argument('--ema-decay', type=float, default=0.99)
    p.add_argument('--early-stop-patience', type=int, default=12)
    p.add_argument('--saturation-threshold', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=20261017)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--freeze-epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--encoder-lr', type=float, default=1e-5)
    p.add_argument('--adapter-lr', type=float, default=1e-4)
    p.add_argument('--receiver-lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=5e-4)
    p.add_argument('--clip-norm', type=float, default=5.0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--deterministic', action='store_true')
    args = p.parse_args()
    if not 0 <= args.ema_decay < 1 or args.early_stop_patience < 1:
        p.error('Require 0 <= ema-decay < 1 and early-stop-patience >= 1')
    if args.seed not in EXPECTED:
        p.error(f'No verified Stage A/B1 hashes for seed {args.seed}')
    if args.epochs < 1 or not 0 <= args.freeze_epochs < args.epochs:
        p.error('Require epochs >= 1 and 0 <= freeze-epochs < epochs')
    if args.batch_size < 1 or args.workers != 0:
        p.error('Require batch-size >= 1 and workers=0 for this reproducibility pilot')
    if not 0 < args.saturation_threshold < 0.95 or args.saturation_weight < 0:
        p.error('Require 0 < saturation-threshold < 0.95 and saturation-weight >= 0')
    if min(args.encoder_lr, args.adapter_lr, args.receiver_lr, args.clip_norm) <= 0:
        p.error('Learning rates and clip norm must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this training pilot')
    if args.deterministic:
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f'cuda:{args.gpu}')

    # Fail closed before any output is written. Do not overwrite earlier experiments.
    out = Path(args.output_root).resolve() / 'cifar10' / f'seed_{args.seed}'
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing experiment: {out}')

    train, val, _test_unused, metadata = loaders(
        'cifar10', args.data_root, args.seed, args.batch_size,
        workers=args.workers, download=False)
    del _test_unused
    model, provenance = initialize_staged_model(
        args.artifact_root, args.seed, *EXPECTED[args.seed])
    model.to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': args.encoder_lr},
        {'params': model.adapter.parameters(), 'lr': args.adapter_lr},
        {'params': model.receiver.parameters(), 'lr': args.receiver_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out.mkdir(parents=True, exist_ok=False)
    config = {'status': 'STABILITY_ABLATION_NOT_FOR_PUBLICATION',
              'args': vars(args), 'initialization': provenance,
              'dataset_metadata': metadata,
              'official_test_evaluated': False,
              'privacy_metrics_measured': False,
              'optimizer': 'AdamW',
              'training_regularizer': 'squared_hinge_on_normalized_bounded_adapter_output',
              'forward': 'authentic_exact_modular_operator_with_backward_surrogate',
              'stability_change': 'parallel_ema_validation_with_original_v4_optimizer'}
    atomic_json(out / 'config.json', config)
    history = []
    best = -math.inf
    best_epoch = None
    best_kind = None
    no_improve = 0
    with torch.no_grad():
        probe_x = next(iter(val))[0].to(device)
    print('INITIAL VALIDATION:', json.dumps(evaluate(model, val, device, args.seed + 100000)), flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        trainable = configure_encoder(model, epoch, args.freeze_epochs)
        total = 0
        train_loss_sum = 0.0
        train_ce_sum = 0.0
        train_penalty_sum = 0.0
        clipped = 0
        batches = 0
        grad_sums = {'encoder': 0.0, 'adapter': 0.0, 'receiver': 0.0}
        grad_norm_sum = 0.0
        for images, labels in train:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = forward_with_observation(model, images)
            ce = F.cross_entropy(logits, labels)
            # Obtain the same adapter output used by the authentic forward path.
            # A second forward call is intentional: the regularizer does not alter
            # integer modular observations, receiver logits, or the STE operator.
            h = adapter_representation(model, images)
            penalty = saturation_penalty(h, float(model.adapter_bound), args.saturation_threshold)
            loss = ce + args.saturation_weight * penalty
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            for name in grad_sums:
                grad_sums[name] += module_grad_norm(getattr(model, name))
            preclip = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.clip_norm, error_if_nonfinite=True)
            grad_norm_sum += float(preclip.item())
            clipped += int(preclip.item() > args.clip_norm)
            optimizer.step()
            ema_update(ema_model, model, args.ema_decay)
            train_loss_sum += float(loss.item()) * labels.numel()
            train_ce_sum += float(ce.item()) * labels.numel()
            train_penalty_sum += float(penalty.item()) * labels.numel()
            total += labels.numel()
            batches += 1
        metrics = evaluate(model, val, device, args.seed + 100000)
        ema_metrics = evaluate(ema_model, val, device, args.seed + 100000)
        probe = representation_probe(model, probe_x)
        row = {'epoch': epoch, 'train_loss': train_loss_sum / total,
               'train_cross_entropy': train_ce_sum / total,
               'train_saturation_penalty': train_penalty_sum / total,
               'validation': metrics, 'ema_validation': ema_metrics, 'encoder_trainable': trainable,
               'lr': [group['lr'] for group in optimizer.param_groups],
               'gradient_norm_preclip_mean': grad_norm_sum / batches,
               'gradient_clipped_fraction': clipped / batches,
               'module_gradient_norm_preclip_mean': {
                   name: value / batches for name, value in grad_sums.items()},
               'representation_probe': probe,
               'elapsed_seconds': time.perf_counter() - start}
        history.append(row)
        candidates = [('raw', metrics, model), ('ema', ema_metrics, ema_model)]
        kind, chosen_metrics, chosen_model = max(candidates, key=lambda x: x[1]['accuracy_pct'])
        if chosen_metrics['accuracy_pct'] > best:
            best = chosen_metrics['accuracy_pct']
            best_epoch = epoch
            best_kind = kind
            no_improve = 0
            atomic_checkpoint(out / 'best.pt', {
                'state_dict': chosen_model.state_dict(), 'epoch': epoch,
                'validation': chosen_metrics, 'initialization': provenance,
                'checkpoint_kind': kind,
                'dataset_metadata': metadata, 'args': vars(args),
            })
        else:
            no_improve += 1
        scheduler.step()
        atomic_json(out / 'history.json', history)
        atomic_json(out / 'summary.json', {
            'status': 'STABILITY_ABLATION_IN_PROGRESS',
            'best_validation_accuracy_pct': best,
            'best_epoch': best_epoch, 'best_checkpoint_kind': best_kind,
            'official_test_evaluated': False,
            'privacy_metrics_measured': False,
        })
        print('EPOCH:', json.dumps(row), flush=True)
        if no_improve >= args.early_stop_patience:
            print('EARLY_STOP:', json.dumps({'epoch': epoch, 'best_epoch': best_epoch, 'patience': args.early_stop_patience}), flush=True)
            break
    summary = {
        'status': 'STABILITY_ABLATION_COMPLETE_NO_OFFICIAL_TEST',
        'best_validation_accuracy_pct': best,
        'best_epoch': best_epoch, 'best_checkpoint_kind': best_kind,
        'best_checkpoint_sha256': sha256(out / 'best.pt'),
        'official_test_evaluated': False,
        'privacy_metrics_measured': False,
    }
    atomic_json(out / 'summary.json', summary)
    print('COMPLETE:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
