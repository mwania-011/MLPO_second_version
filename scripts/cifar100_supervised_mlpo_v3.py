"""CIFAR-100 MLPO V3: supervised bottleneck -> quantization-aware -> authentic MLPO.
Standalone validation-only experimental variant. Run from MLPO-v5 repo root.
Does not alter the operator, pretrained source checkpoint, or prior results.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from scripts.run_mlpo_cifar100_recovery_v1 import loaders
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo

EXPECTED_SHA = '581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47'

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def logits_of(out):
    return out[0] if isinstance(out, (tuple, list)) else out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--stage-a-encoder', required=True)
    p.add_argument('--output-root', default='results_cifar100_supervised_mlpo_v3')
    p.add_argument('--seed', type=int, default=20261017)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--supervised-epochs', type=int, default=10)
    p.add_argument('--quantized-epochs', type=int, default=5)
    p.add_argument('--protected-epochs', type=int, default=10)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--deterministic', action='store_true')
    a = p.parse_args()
    if min(a.supervised_epochs, a.quantized_epochs, a.protected_epochs, a.batch_size) < 1:
        p.error('Epoch counts and batch size must be positive')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if a.deterministic:
        if a.device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before Python starts')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    source = Path(a.stage_a_encoder)
    if sha256(source) != EXPECTED_SHA:
        raise RuntimeError('Stage A SHA256 mismatch')
    root = Path(a.output_root) / f'seed_{a.seed}'
    if root.exists():
        raise FileExistsError(f'Refusing overwrite: {root}')
    seed_all(a.seed)
    train, val, _unused_test, metadata = loaders('cifar100', a.data_root, a.seed, a.batch_size, workers=0, download=False)
    if (len(train.dataset), len(val.dataset)) != (45000, 5000):
        raise RuntimeError('Unexpected train/validation split')
    if metadata.get('split_index_sha256') != '5948d697f8c118c3f6bb66eb5fb289d9613dc387e17beb177d09cf8d8258166c':
        raise RuntimeError('Split hash mismatch')
    device = torch.device(a.device)
    model = build_authentic_mlpo(matrix_seed=71017, temperature=2.0, num_classes=100).to(device)
    stage_a = torch.load(source, map_location='cpu', weights_only=True)['model']
    enc = {k: v for k, v in stage_a.items() if not k.startswith('fc.')}
    model.encoder.load_state_dict(enc, strict=True)
    for p_ in model.encoder.parameters():
        p_.requires_grad_(False)
    model.encoder.eval()
    root.mkdir(parents=True, exist_ok=False)
    (root / 'config.json').write_text(json.dumps({
        'args': vars(a), 'stage_a_sha256': EXPECTED_SHA, 'split': metadata,
        'official_test_evaluated': False,
        'protocol': 'NEW supervised-then-quantization-aware MLPO diagnostic, not original baseline',
    }, indent=2), encoding='utf-8')

    # Independent classifier for pre-MLPO supervision. Not part of protected inference.
    head = nn.Linear(64, 100).to(device)
    stages = []
    best_states = {}
    eval_seed = a.seed + 100000
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []

    def features(x):
        with torch.no_grad():
            return model.encoder(x)

    def bounded(x):
        return torch.tanh(model.adapter(features(x)) / 2.0)

    def quantized_ste(h):
        # Same gamma=4 rounding convention as exact MLPO input quantizer.
        # The STE is an explicit approximation for this diagnostic stage only.
        q = torch.floor(4.0 * h + 0.5) / 4.0
        return h + (q - h).detach()

    def forward(stage, x):
        if stage == 'supervised':
            return head(bounded(x))
        if stage == 'quantized':
            return head(quantized_ste(bounded(x)))
        return logits_of(model(x))

    def evaluate(stage):
        model.adapter.eval()
        model.receiver.eval()
        head.eval()
        total = correct = 0
        loss_sum = 0.0
        # Preserve the training RNG and use reproducible validation noise.
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            torch.manual_seed(eval_seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(eval_seed)
            with torch.no_grad():
                for x, y in val:
                    x, y = x.to(device), y.to(device)
                    logits = forward(stage, x)
                    loss_sum += F.cross_entropy(logits, y, reduction='sum').item()
                    correct += (logits.argmax(dim=1) == y).sum().item()
                    total += y.numel()
        return {'accuracy_pct': 100.0 * correct / total, 'cross_entropy': loss_sum / total, 'images': total}

    def audit():
        model.adapter.eval()
        model.receiver.eval()
        x, _ = next(iter(val))
        x = x.to(device)
        with torch.no_grad():
            f = features(x)
            h = bounded(x)
            t = torch.floor(4.0 * h + 0.5).to(torch.int64)
            return {
                'encoder_feature_std': f.std().item(),
                'bounded_std': h.std().item(),
                'tanh_saturation_gt_099': (h.abs() > 0.99).float().mean().item(),
                'quantized_nonzero_fraction': (t != 0).float().mean().item(),
                'unique_pre_noise_states': int(torch.unique(t, dim=0).shape[0]),
                'batch_size_audited': int(t.shape[0]),
            }

    specs = [('supervised', a.supervised_epochs), ('quantized', a.quantized_epochs), ('protected', a.protected_epochs)]
    for stage, epochs in specs:
        if stage == 'protected':
            # Reinitialize the receiver: its input is the exact modular release,
            # not the pre-modular 64-D vectors used by the temporary head.
            # The adapter transfers; the temporary head is discarded.
            seed_all(a.seed + 300)
            with torch.no_grad():
                for m in model.receiver.modules():
                    if hasattr(m, 'reset_parameters'):
                        m.reset_parameters()
            params = [
                {'params': model.adapter.parameters(), 'lr': 1e-4},
                {'params': model.receiver.parameters(), 'lr': 1e-3},
            ]
        else:
            params = [
                {'params': model.adapter.parameters(), 'lr': 3e-4 if stage == 'supervised' else 1e-4},
                {'params': head.parameters(), 'lr': 1e-3 if stage == 'supervised' else 3e-4},
            ]
        optimizer = torch.optim.AdamW(params, weight_decay=5e-4)
        history = []
        best_acc = -1.0
        best = None
        for epoch in range(1, epochs + 1):
            model.encoder.eval()
            model.adapter.train()
            model.receiver.train() if stage == 'protected' else model.receiver.eval()
            head.train() if stage != 'protected' else head.eval()
            total_loss = 0.0
            total = 0
            grad_norm = 0.0
            batches = 0
            for x, y in train:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = forward(stage, x)
                loss = F.cross_entropy(out, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss in {stage} epoch {epoch}')
                loss.backward()
                g = nn.utils.clip_grad_norm_([p_ for group in params for p_ in group['params']], 5.0, error_if_nonfinite=True)
                grad_norm += g.item()
                batches += 1
                optimizer.step()
                total_loss += loss.detach().item() * y.numel()
                total += y.numel()
            validation = evaluate(stage)
            stats = audit()
            rec = {'stage': stage, 'epoch': epoch, 'train_loss': total_loss / total,
                   'validation': validation, 'audit': stats,
                   'preclip_grad_norm_mean': grad_norm / batches}
            history.append(rec)
            print(stage.upper(), json.dumps(rec), flush=True)
            if validation['accuracy_pct'] > best_acc:
                best_acc = validation['accuracy_pct']
                best = {
                    'adapter': {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()},
                    'head_or_receiver': {k: v.detach().cpu().clone() for k, v in (model.receiver if stage == 'protected' else head).state_dict().items()},
                    'epoch': epoch, 'validation': validation,
                }
            if not all(np.isfinite(v) for v in (stats['encoder_feature_std'], stats['bounded_std'], stats['tanh_saturation_gt_099'])):
                raise FloatingPointError('Nonfinite activation audit')
            if stats['encoder_feature_std'] > 10 or stats['tanh_saturation_gt_099'] > 0.95:
                print('EARLY STOP: activation stability gate', stage, flush=True)
                break
        torch.save(best, root / f'{stage}_best.pt')
        model.adapter.load_state_dict(best['adapter'], strict=True)
        if stage == 'protected':
            model.receiver.load_state_dict(best['head_or_receiver'], strict=True)
        else:
            head.load_state_dict(best['head_or_receiver'], strict=True)
        stage_result = {'stage': stage, 'history': history, 'best_epoch': best['epoch'],
                        'best_validation_accuracy_pct': best_acc}
        stages.append(stage_result)
        (root / 'report.json').write_text(json.dumps({
            'status': 'IN_PROGRESS', 'stages': stages, 'official_test_evaluated': False,
            'stage_a_sha256': EXPECTED_SHA, 'split_index_sha256': metadata['split_index_sha256']
        }, indent=2), encoding='utf-8')
        # Prevent a non-learning bottleneck from being treated as successful pretraining.
        if stage in ('supervised', 'quantized') and best_acc <= 2.0:
            print('GATE FAILED: stage did not exceed 2% validation; stopping before protected training', flush=True)
            break
    report = {'status': 'DIAGNOSTIC_COMPLETE', 'stages': stages,
              'official_test_evaluated': False, 'stage_a_sha256': EXPECTED_SHA,
              'split_index_sha256': metadata['split_index_sha256'],
              'warning': 'New staged-training experiment; no security, privacy, or utility efficacy claims without further verification.'}
    (root / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('REPORT', root / 'report.json', flush=True)
    print('SUMMARY', json.dumps({s['stage']: s['best_validation_accuracy_pct'] for s in stages}), flush=True)

if __name__ == '__main__':
    main()
