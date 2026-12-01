"""CIFAR-100 recovery V2: source-feature probe, quantization audit, and bounded frozen-encoder MLPO trial.
Run from the MLPO-v5 repository root. No official test evaluation.
This is a diagnostic experiment, not a verified fix or an original-protocol replication.
"""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from scripts.run_mlpo_cifar100_recovery_v1 import loaders
from scripts.verified_recovery.authentic_mlpo import build_authentic_mlpo

EXPECTED_SHA = '581f5730ace3e1f8a97d23f19eba38ec9796ebaba4c642783a73b852f882ea47'


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unpack_logits(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def evaluate_logits(forward, loader, device, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = unpack_logits(forward(x))
            loss_sum += float(F.cross_entropy(logits, y, reduction='sum'))
            correct += int((logits.argmax(1) == y).sum())
            total += y.numel()
    return {'accuracy_pct': 100.0 * correct / total, 'cross_entropy': loss_sum / total, 'images': total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--stage-a-encoder', required=True)
    ap.add_argument('--output-root', default='results_cifar100_recovery_v2_diagnostic')
    ap.add_argument('--seed', type=int, default=20261017)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--probe-epochs', type=int, default=5)
    ap.add_argument('--mlpo-epochs', type=int, default=10)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--deterministic', action='store_true')
    args = ap.parse_args()
    if args.probe_epochs < 1 or args.mlpo_epochs < 1:
        ap.error('Epoch counts must be positive')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise RuntimeError('CUDA requested but unavailable')
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    set_seed(args.seed)
    output = Path(args.output_root) / f'seed_{args.seed}'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    source = Path(args.stage_a_encoder)
    actual_hash = file_sha(source)
    if actual_hash != EXPECTED_SHA:
        raise RuntimeError(f'Stage A SHA256 mismatch: {actual_hash}')
    train, val, _unused_test, metadata = loaders('cifar100', args.data_root, args.seed, args.batch_size, workers=0, download=False)
    if len(train.dataset) != 45000 or len(val.dataset) != 5000:
        raise RuntimeError('Unexpected CIFAR-100 split lengths')
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    model = build_authentic_mlpo(matrix_seed=71017, temperature=2.0, num_classes=100).to(device)
    source_state = torch.load(source, map_location='cpu', weights_only=True)['model']
    enc_state = {k: v for k, v in source_state.items() if not k.startswith('fc.')}
    model.encoder.load_state_dict(enc_state, strict=True)
    model.encoder.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.adapter.train()
    model.receiver.train()
    x0, y0 = next(iter(train))
    x0 = x0.to(device)
    with torch.no_grad():
        feat0 = model.encoder(x0)
        raw0 = model.adapter(feat0)
    print('SOURCE FEATURE std=', float(feat0.std()), 'ADAPTER std=', float(raw0.std()), flush=True)

    # Probe A: separate frozen-encoder linear classifier, trained only on training split.
    set_seed(args.seed + 1)
    linear = nn.Linear(feat0.shape[1], 100).to(device)
    opt = torch.optim.AdamW(linear.parameters(), lr=1e-3, weight_decay=1e-4)
    probe_history = []
    for epoch in range(1, args.probe_epochs + 1):
        linear.train()
        total_loss, count = 0.0, 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                feat = model.encoder(x)
            logits = linear(feat)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(y)
            count += len(y)
        linear.eval()
        def probe_forward(x):
            return linear(model.encoder(x))
        result = evaluate_logits(probe_forward, val, device, args.seed + 4000)
        item = {'epoch': epoch, 'train_loss': total_loss / count, 'validation': result}
        probe_history.append(item)
        print('PROBE', json.dumps(item), flush=True)

    # Audit input-dependent pre-noise integer states, not noisy public releases.
    # Gain is applied to raw adapter outputs BEFORE the existing tanh transformation.
    gains = [1.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    calibration = []
    with torch.no_grad():
        for gain in gains:
            h = torch.tanh((gain * raw0) / 2.0)
            t = torch.floor(4.0 * h + 0.5).to(torch.int64)
            row_unique = int(torch.unique(t, dim=0).shape[0])
            nonzero = float((t != 0).float().mean())
            sat = float((h.abs() > .99).float().mean())
            calibration.append({'gain': gain, 'quantized_nonzero_fraction': nonzero,
                                'unique_pre_noise_states_in_batch': row_unique,
                                'tanh_saturation_fraction': sat})
    print('CALIBRATION', json.dumps(calibration), flush=True)
    # Fixed, explicitly stated calibration gate. No validation labels used to select gain.
    eligible = [r for r in calibration if r['quantized_nonzero_fraction'] >= .15
                and r['tanh_saturation_fraction'] < .05]
    chosen = eligible[0]['gain'] if eligible else None
    print('SELECTED GAIN', chosen, flush=True)

    mlpo_history = []
    if chosen is not None:
        # Adapter and receiver are unchanged by the separate linear-probe optimization.
        # Reuse the EXACT initialization audited during gain calibration.
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        model.encoder.eval()
        # This hook implements a documented experimental gain before tanh.
        hook = model.adapter.register_forward_hook(lambda module, inputs, result: result * chosen)
        opt = torch.optim.AdamW([
            {'params': model.adapter.parameters(), 'lr': 3e-4},
            {'params': model.receiver.parameters(), 'lr': 1e-3},
        ], weight_decay=5e-4)
        for epoch in range(1, args.mlpo_epochs + 1):
            model.train()
            model.encoder.eval()
            total_loss, count, grad_sum, grad_count = 0.0, 0, 0.0, 0
            for x, y in train:
                x, y = x.to(device), y.to(device)
                logits = unpack_logits(model(x))
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite MLPO loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                g = torch.nn.utils.clip_grad_norm_(list(model.adapter.parameters()) + list(model.receiver.parameters()), 5.0, error_if_nonfinite=True)
                grad_sum += float(g)
                grad_count += 1
                opt.step()
                total_loss += float(loss) * len(y)
                count += len(y)
            model.eval()
            result = evaluate_logits(model, val, device, args.seed + 100000)
            with torch.no_grad():
                model.encoder.eval()
                f = model.encoder(x0)
                a = model.adapter(f)  # includes experimental gain hook
                h = torch.tanh(a / 2.0)
                sat = float((h.abs() > .99).float().mean())
                t = torch.floor(4.0 * h + .5).to(torch.int64)
                uniq = int(torch.unique(t, dim=0).shape[0])
                feature_std = float(f.std())
            record = {'epoch': epoch, 'train_loss': total_loss / count,
                      'validation': result, 'encoder_feature_std': feature_std,
                      'tanh_saturation_fraction': sat, 'pre_noise_unique_states': uniq,
                      'preclip_gradient_norm_mean': grad_sum / grad_count}
            mlpo_history.append(record)
            print('MLPO', json.dumps(record), flush=True)
            if sat > .95 or feature_std > 10.0 or uniq < 2:
                print('EARLY STOP: activation or state diversity gate failed', flush=True)
                break
        hook.remove()
    else:
        print('MLPO TRIAL SKIPPED: no gain passed calibration gates', flush=True)

    result = {
        'status': 'DIAGNOSTIC_COMPLETE', 'dataset': 'cifar100', 'seed': args.seed,
        'source_sha256': actual_hash, 'split_index_sha256': metadata.get('split_index_sha256'),
        'probe': probe_history, 'gain_calibration': calibration,
        'selected_gain': chosen, 'mlpo_trial': mlpo_history,
        'official_test_evaluated': False,
        'protocol_warning': 'Gain-calibrated MLPO is a NEW diagnostic variant, not the original fixed MLPO protocol. No privacy or utility claims without independent verification.'
    }
    (output / 'diagnostic.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('REPORT', str(output / 'diagnostic.json'), flush=True)
    print('SUMMARY', json.dumps({'probe_best_accuracy_pct': max(x['validation']['accuracy_pct'] for x in probe_history),
                                 'gain': chosen,
                                 'mlpo_best_accuracy_pct': max((x['validation']['accuracy_pct'] for x in mlpo_history), default=None)}), flush=True)

if __name__ == '__main__':
    main()
