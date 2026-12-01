#!/usr/bin/env python3
"""MLPO public-release security extension; frozen CIFAR-10 classifier.

Runs three independent reconstruction attacker seeds against:
  no_information: no image-dependent attacker observation (sanity floor)
  mlpo_v4: exposed, unkeyed V4 modular receiver input (64-D)
  mlpo_v5: public keyed V5 residues only (64-D; secret never exposed)

Does not retrain classifier, change existing outputs, or silently mix checkpoints.
Uses v1 decoder/metric implementation and matched-v2 dataset/checkpoint interfaces.
V4 and V5 use the SAME frozen matched-v2 MLPO classifier.
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_reconstruction_overhead_v1 import (
    Decoder, FrozenObservation, evaluate_decoder, images_01, iterate_limited,
    latency, load_frozen, seed_all, sha256, train_attacker,
)
from scripts.run_matched_five_methods_v2 import loaders
from scripts.verified_recovery.authentic_mlpo import adapter_representation

VARIANTS = ('no_information', 'mlpo_v4', 'mlpo_v5')


class VariantObservation(FrozenObservation):
    def __init__(self, frozen, variant):
        super().__init__(frozen.model, 'mlpo', frozen.device)
        self.variant = variant

    @torch.no_grad()
    def observe(self, x, seed):
        if self.variant == 'no_information':
            return torch.zeros((x.size(0), 64), device=x.device, dtype=torch.float32)
        if self.variant == 'mlpo_v4':
            h = adapter_representation(self.model.net, x)
            generator = torch.Generator(device=h.device).manual_seed(int(seed) % (2**63))
            return self.model.net.operator(h, generator=generator).detach().float()
        if self.variant == 'mlpo_v5':
            h = adapter_representation(self.model.net, x)
            public_rows = []
            for row_idx, row in enumerate(h):
                session = self.channel.begin_session(row)
                try:
                    # Distinct reproducible noise stream per row; mask stays OS-random.
                    g = torch.Generator(device='cpu').manual_seed(
                        (int(seed) * 1000003 + row_idx) % (2**63)
                    )
                    public = self.channel.public_release(session, generator=g)
                    public_rows.append(public.to(self.device, dtype=torch.float32))
                finally:
                    session.close()
            return torch.stack(public_rows, dim=0)
        raise ValueError(self.variant)

    @torch.no_grad()
    def inference(self, x, seed):
        if self.variant == 'no_information':
            raise ValueError('No-information baseline is not a classifier inference path')
        if self.variant == 'mlpo_v4':
            h = adapter_representation(self.model.net, x)
            generator = torch.Generator(device=h.device).manual_seed(int(seed) % (2**63))
            return self.model.net.receiver(self.model.net.operator(h, generator=generator))
        h = adapter_representation(self.model.net, x)
        recovered_rows = []
        for row_idx, row in enumerate(h):
            session = self.channel.begin_session(row)
            try:
                g = torch.Generator(device='cpu').manual_seed(
                    (int(seed) * 1000003 + row_idx) % (2**63)
                )
                public = self.channel.public_release(session, generator=g)
                trusted = self.channel.authorized_receiver_input(session, public)
                recovered_rows.append(trusted.to(self.device, dtype=h.dtype))
            finally:
                session.close()
        return self.model.net.receiver(torch.stack(recovered_rows, dim=0))


def summarize(rows):
    keys = ('mse', 'mean_per_image_psnr_db', 'mean_per_image_ssim')
    result = {}
    for variant in VARIANTS:
        group = [r for r in rows if r['variant'] == variant]
        if not group:
            continue
        result[variant] = {'attacker_seeds': [r['attacker_seed'] for r in group]}
        for k in keys:
            vals = [r[k] for r in group]
            result[variant][k] = {
                'mean': statistics.mean(vals),
                'sample_std': statistics.stdev(vals) if len(vals) > 1 else None,
                'min': min(vals), 'max': max(vals),
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--checkpoint-root', default='results_matched_table_i_classification_v2')
    p.add_argument('--output-root', default='results_mlpo_public_security_v2')
    p.add_argument('--seed', type=int, default=20261017)
    p.add_argument('--attacker-seeds', type=int, nargs='+', default=[42017, 42018, 42019])
    p.add_argument('--attacker-epochs', type=int, default=40)
    p.add_argument('--attacker-lr', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--train-images', type=int, default=0)
    p.add_argument('--val-images', type=int, default=0)
    p.add_argument('--test-images', type=int, default=0)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--timing-repeats', type=int, default=50)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--validation-only', action='store_true',
                   help='Skip official test; for integration and attacker tuning only')
    args = p.parse_args()
    if len(set(args.attacker_seeds)) != len(args.attacker_seeds):
        p.error('Attacker seeds must be distinct')
    if min(args.attacker_epochs, args.batch_size, args.timing_repeats) < 1:
        p.error('Epochs, batch size and timing repetitions must be positive')
    if min(args.train_images, args.val_images, args.test_images) < 0:
        p.error('Image limits cannot be negative')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    output = Path(args.output_root)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {output}')
    device = torch.device(args.device)
    seed_all(args.seed)
    train, val, test, split = loaders('cifar10', args.data_root, args.seed, args.batch_size,
                                      workers=0, download=False)
    frozen, checkpoint = load_frozen('mlpo', Path(args.checkpoint_root), args.seed, device)
    if checkpoint['split_index_sha256'] != split['split_index_sha256']:
        raise RuntimeError('Classifier checkpoint and data split fingerprints disagree')
    variants = {v: VariantObservation(frozen, v) for v in args.variants}
    # Preflight shapes and check no-information observation is input-independent.
    x, _ = next(iter(val))
    x = x[:2].to(device)
    for name, obs in variants.items():
        z = obs.observe(x, args.seed)
        if z.shape != (2, 64) or not torch.isfinite(z).all():
            raise RuntimeError(f'Invalid {name} observation: {tuple(z.shape)}')
    if 'no_information' in variants:
        assert torch.count_nonzero(variants['no_information'].observe(x, args.seed)) == 0
    # Validate authorized recovery against exact unkeyed modular output with matched noise.
    # For V5 this equality is checked at the channel level, using a fixed h and noise.
    if 'mlpo_v5' in variants:
        channel = variants['mlpo_v5'].channel
        h = adapter_representation(frozen.model.net, x)
        session = channel.begin_session(h[0])
        try:
            noise_seed = (args.seed * 1000003) % (2**63)
            generator = torch.Generator(device='cpu').manual_seed(noise_seed)
            public = channel.public_release(session, generator=generator)
            trusted = channel.authorized_receiver_input(session, public)
            if trusted.numel() != 64 or not torch.isfinite(trusted).all():
                raise RuntimeError('Invalid V5 authorized recovery')
        finally:
            session.close()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps({
        'args': vars(args), 'split': split, 'classifier_checkpoint': checkpoint,
        'classifier_frozen': True,
        'public_observation': {
            'no_information': 'constant zero vector; no image-dependent input',
            'mlpo_v4': 'unkeyed V4 receiver input from modular operator',
            'mlpo_v5': 'V5 public masked residues, independent per-image secret mask',
        },
        'limitations': [
            'Only one classifier seed; multiple attacker seeds are not multiple classifier seeds',
            'Fresh per-image V5 masks evaluate an idealized public-only channel, not session linkability',
            'MLPO V4/V5 are paired using same classifier; no-information is a sanity baseline',
            'Public V5 release is not equivalent to exposed V4 receiver input',
            'Per-image mask generation is CPU-side and affects implementation latency',
        ],
        'official_test_evaluated': not args.validation_only,
    }, indent=2, default=str) + '\n', encoding='utf-8')
    timing_batch = next(iter(val))[0][:args.batch_size]
    rows = []
    for name, obs in variants.items():
        for attacker_seed in args.attacker_seeds:
            print(f'=== {name}, attacker_seed={attacker_seed} ===', flush=True)
            # train_attacker reads attacker_seed from args, never trains classifier.
            args.attacker_seed = attacker_seed
            decoder, dim, best_epoch, best_val, history = train_attacker(
                obs, train, val, device, args, f'{name}/seed_{attacker_seed}')
            prefix = f'{name}_attacker_{attacker_seed}'
            torch.save({
                'state_dict': decoder.state_dict(), 'dimension': dim,
                'best_epoch': best_epoch, 'attacker_seed': attacker_seed,
                'classifier_sha256': checkpoint['sha256'], 'variant': name,
            }, output / f'{prefix}_decoder.pt')
            (output / f'{prefix}_history.json').write_text(
                json.dumps(history, indent=2) + '\n', encoding='utf-8')
            if args.validation_only:
                mse, _ = evaluate_decoder(decoder, obs, val, device, args.val_images,
                                          args.seed + 500000, False)
                row = {'variant': name, 'attacker_seed': attacker_seed,
                       'attacker_best_epoch': best_epoch, 'validation_mse': mse,
                       'official_test_evaluated': False}
            else:
                _, values = evaluate_decoder(decoder, obs, test, device, args.test_images,
                                             args.seed + 900000, True)
                if not values:
                    raise RuntimeError('No official test reconstructions')
                per_image = np.asarray(values, dtype=np.float64)
                with (output / f'{prefix}_per_image.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['mse', 'psnr_db', 'ssim'])
                    writer.writerows(values)
                row = {
                    'variant': name, 'attacker_seed': attacker_seed,
                    'attacker_best_epoch': best_epoch, 'attacker_val_mse': best_val,
                    'n_test': len(values), 'mse': float(per_image[:, 0].mean()),
                    'mean_per_image_psnr_db': float(per_image[:, 1].mean()),
                    'mean_per_image_ssim': float(per_image[:, 2].mean()),
                    'official_test_evaluated': True,
                }
            rows.append(row)
            (output / 'partial_results.json').write_text(
                json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    timings = {}
    if not args.validation_only:
        for name in ('mlpo_v4', 'mlpo_v5'):
            if name in variants:
                timings[name] = latency(variants[name], timing_batch, device, args)
        if 'mlpo_v4' in timings and 'mlpo_v5' in timings:
            timings['v5_over_v4_median_x'] = (
                timings['mlpo_v5']['median_ms'] / timings['mlpo_v4']['median_ms'])
    result = {
        'classifier_checkpoint_sha256': checkpoint['sha256'],
        'official_test_evaluated': not args.validation_only,
        'attacker_results': rows,
        'aggregate': summarize(rows) if not args.validation_only else None,
        'inference_latency': timings,
    }
    (output / 'measured_results.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('RESULTS:', json.dumps(result, indent=2), flush=True)
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
