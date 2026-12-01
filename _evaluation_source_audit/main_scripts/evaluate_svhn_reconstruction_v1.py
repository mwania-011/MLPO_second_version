#!/usr/bin/env python3
"""Frozen-classifier reconstruction and end-to-end latency evaluation.

Run from MLPO-v5-GitHub repository root. No classifier optimization or checkpoint writes.
The MLPO public channel is the *V5 keyed release*, not the V4 receiver input.
This is a single-seed, experimental cross-architecture comparison, not a proof of
causal superiority. Requires torch, torchvision, numpy, scikit-image.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.run_matched_five_methods_v2 import MatchedModel, loaders
from scripts.verified_recovery.authentic_mlpo import adapter_representation
from mlpo_v5.keyed_release import KeyedReleaseChannel

METHODS = ('unprotected', 'gaussian_perturbation', 'learned_feature_obfuscation', 'quantization_only', 'mlpo')
MEAN = (0.4377, 0.4438, 0.4728)
STD = (0.1980, 0.2010, 0.1970)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def images_01(x):
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


class Decoder(nn.Module):
    """Same parameterized architecture for every observation dimension."""
    def __init__(self, dimension, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimension, hidden), nn.GELU(),
            nn.Linear(hidden, 512 * 4 * 4), nn.GELU(),
            nn.Unflatten(1, (512, 4, 4)),
            nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose2d(128, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class FrozenObservation:
    def __init__(self, model, method, device):
        self.model, self.method, self.device = model, method, device
        self.channel = KeyedReleaseChannel(model.net.operator) if method == 'mlpo' else None

    @torch.no_grad()
    def observe(self, x, seed):
        """Only public attacker-visible observation, not receiver input."""
        if self.method == 'mlpo':
            h = adapter_representation(self.model.net, x)
            result = []
            for row in h:
                session = self.channel.begin_session(row)
                try:
                    # OS-random mask independent of image; no secret leaves this method.
                    # Seeded noise is allowed, but mask must never be deterministically reused.
                    g = torch.Generator(device='cpu').manual_seed(int(seed))
                    public = self.channel.public_release(session, generator=g)
                    result.append(public.to(self.device, dtype=torch.float32))
                finally:
                    session.close()
            return torch.stack(result)
        # Baseline forward returns the representation at the designated exposure boundary.
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        _, observation = self.model(x, generator=generator)
        return observation.detach().reshape(x.shape[0], -1).float()

    @torch.no_grad()
    def inference(self, x, seed):
        """Full classifier inference, including public V5 release and trusted recovery."""
        if self.method != 'mlpo':
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            logits, _ = self.model(x, generator=generator)
            return logits
        net = self.model.net
        h = adapter_representation(net, x)
        receiver_inputs = []
        for row in h:
            session = self.channel.begin_session(row)
            try:
                g = torch.Generator(device='cpu').manual_seed(int(seed))
                public = self.channel.public_release(session, generator=g)
                recovered = self.channel.authorized_receiver_input(session, public)
                receiver_inputs.append(recovered.to(self.device, dtype=h.dtype))
            finally:
                session.close()
        return net.receiver(torch.stack(receiver_inputs))


def load_frozen(method, root, seed, device):
    path = root / 'svhn' / method / f'seed_{seed}' / 'best.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Missing matched-v2 checkpoint: {path}')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt.get('method') != method or ckpt.get('dataset') != 'svhn' or ckpt.get('seed') != seed:
        raise RuntimeError(f'Checkpoint metadata mismatch: {path}')
    
    if method == 'mlpo':
        expected = '4bcfe352cb16c9a60b1e32bb6695ff66c60f8eb7ea98bf96c3a2371c40fb449d'
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f'Frozen MLPO SHA256 mismatch: {actual}')
        if ckpt.get('epoch') != 26:
            raise RuntimeError('Expected frozen epoch-26 checkpoint')

    model = MatchedModel(method)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return FrozenObservation(model, method, device), {
        'path': str(path), 'sha256': sha256(path), 'epoch': ckpt.get('epoch'),
        'split_index_sha256': ckpt.get('split_index_sha256'),
        'validation': ckpt.get('validation'),
    }


def iterate_limited(loader, max_images):
    done = 0
    for x, y in loader:
        if max_images and done >= max_images:
            break
        if max_images and done + len(x) > max_images:
            x, y = x[:max_images - done], y[:max_images - done]
        yield x, y
        done += len(x)


def evaluate_decoder(decoder, observation, loader, device, max_images, seed, with_ssim):
    decoder.eval()
    total_loss, count = 0.0, 0
    per_image = []
    if with_ssim:
        from skimage.metrics import structural_similarity
    with torch.inference_mode():
        for batch_idx, (x, _) in enumerate(iterate_limited(loader, max_images)):
            x = x.to(device)
            target = images_01(x)
            z = observation.observe(x, seed + batch_idx)
            recon = decoder(z)
            mse = (recon - target).square().flatten(1).mean(1)
            total_loss += mse.sum().item()
            count += len(x)
            if with_ssim:
                truth_np = target.permute(0, 2, 3, 1).cpu().numpy()
                recon_np = recon.permute(0, 2, 3, 1).cpu().numpy()
                for j in range(len(x)):
                    m = float(mse[j].item())
                    s = float(structural_similarity(truth_np[j], recon_np[j], data_range=1.0, channel_axis=2))
                    per_image.append((m, -10 * math.log10(max(m, 1e-12)), s))
    if not count:
        raise RuntimeError('No images evaluated')
    return total_loss / count, per_image


def train_attacker(obs, train, val, device, args, method):
    # Observation dimensionality established from a real training batch.
    x0, _ = next(iter(train))
    with torch.inference_mode():
        dim = obs.observe(x0[:1].to(device), args.seed).shape[1]
    seed_all(args.attacker_seed)
    decoder = Decoder(dim, args.hidden).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.attacker_lr)
    best, best_epoch, best_state = float('inf'), None, None
    history = []
    for epoch in range(1, args.attacker_epochs + 1):
        decoder.train()
        loss_sum, count = 0.0, 0
        for batch_idx, (x, _) in enumerate(iterate_limited(train, args.train_images)):
            x = x.to(device)
            target = images_01(x)
            with torch.no_grad():
                z = obs.observe(x, args.seed + 100000 * epoch + batch_idx)
            prediction = decoder(z)
            loss = F.mse_loss(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(x)
            count += len(x)
        val_mse, _ = evaluate_decoder(decoder, obs, val, device, args.val_images, args.seed + 500000, False)
        history.append({'epoch': epoch, 'train_mse': loss_sum / count, 'val_mse': val_mse})
        print(f'{method}: attacker epoch {epoch}/{args.attacker_epochs}: val_mse={val_mse:.6f}', flush=True)
        if val_mse < best:
            best, best_epoch = val_mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
    decoder.load_state_dict(best_state, strict=True)
    return decoder, dim, best_epoch, best, history


def latency(obs, batch, device, args):
    """Wall-clock end-to-end time, synchronized before/after; includes CPU keyed work."""
    x = batch.to(device)
    with torch.inference_mode():
        for i in range(args.warmup):
            obs.inference(x, args.seed + i)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        measurements = []
        for i in range(args.timing_repeats):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            obs.inference(x, args.seed + 1000 + i)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            measurements.append((time.perf_counter() - start) * 1000)
    return {'batch_size': len(x), 'median_ms': float(np.median(measurements)),
            'mean_ms': float(np.mean(measurements)), 'p95_ms': float(np.percentile(measurements, 95)),
            'repeats': len(measurements), 'raw_ms': measurements}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--checkpoint-root', default='results_matched_table_i_classification_v2')
    parser.add_argument('--output-root', default='results_svhn_recovery_public_reconstruction_v1')
    parser.add_argument('--seed', type=int, default=20261017)
    parser.add_argument('--attacker-seed', type=int, default=42017)
    parser.add_argument('--attacker-epochs', type=int, default=40)
    parser.add_argument('--attacker-lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--train-images', type=int, default=0, help='0 = full training split')
    parser.add_argument('--val-images', type=int, default=0, help='0 = full validation split')
    parser.add_argument('--test-images', type=int, default=0, help='0 = full official test split')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--timing-repeats', type=int, default=50)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if args.attacker_epochs < 1 or args.timing_repeats < 1 or args.batch_size < 1:
        parser.error('attacker-epochs, timing-repeats, batch-size must be positive')
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(args.device)
    root = Path(args.output_root)
    if root.exists():
        raise FileExistsError(f'Refusing to overwrite output directory: {root}')
    seed_all(args.seed)
    train, val, test, split = loaders('svhn', args.data_root, args.seed, args.batch_size,
                                      workers=0, download=False)
    if test is None:
        raise RuntimeError('No official test loader')
    # Check all checkpoints and common split *before* creating outputs.
    frozen, checkpoints = {}, {}
    for method in args.methods:
        frozen[method], checkpoints[method] = load_frozen(method, Path(args.checkpoint_root), args.seed, device)
        if checkpoints[method]['split_index_sha256'] != split['split_index_sha256']:
            raise RuntimeError(f'Split mismatch for {method}')
    
    expected_split = '364d816094d23e490bd4b2e8ad39aebf1df0e6d00ef1161f51cefe3870cbe103'
    if split['split_index_sha256'] != expected_split:
        raise RuntimeError('Unexpected SVHN split fingerprint')

    root.mkdir(parents=True, exist_ok=False)
    (root / 'protocol.json').write_text(json.dumps({
        'args': vars(args), 'split': split, 'checkpoints': checkpoints,
        'attacker_observations': {m: ('V5 public masked residues; no secret or trusted input' if m == 'mlpo'
                                     else 'matched-v2 returned feature representation') for m in args.methods},
        'limitations': ['Single classifier/attacker seed unless rerun separately',
                        'Architecture and initialization are not identical across methods',
                        'Public V5 release is an additional layer relative to original MLPO',
                        'Per-state sessions must never be reused across different states'],
    }, indent=2, default=str), encoding='utf-8')
    # The timing batch is identical across methods; no official test labels are used.
    timing_batch = next(iter(val))[0][:args.batch_size]
    results = []
    for method in args.methods:
        print(f'=== {method} ===', flush=True)
        obs = frozen[method]
        decoder, dim, best_epoch, best_val, history = train_attacker(obs, train, val, device, args, method)
        torch.save({'state_dict': decoder.state_dict(), 'dimension': dim, 'best_epoch': best_epoch,
                    'classifier_sha256': checkpoints[method]['sha256']}, root / f'{method}_decoder.pt')
        (root / f'{method}_attacker_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        _, values = evaluate_decoder(decoder, obs, test, device, args.test_images, args.seed + 900000, True)
        if not values:
            raise RuntimeError('No test reconstruction results')
        per_image = np.array(values, dtype=np.float64)
        with (root / f'{method}_per_image.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['mse', 'psnr_db', 'ssim'])
            writer.writerows(values)
        times = latency(obs, timing_batch, device, args)
        row = {'method': method, 'checkpoint_sha256': checkpoints[method]['sha256'],
               'observation_dim': dim, 'attacker_best_epoch': best_epoch, 'attacker_val_mse': best_val,
               'n_test': len(values), 'mse': float(per_image[:, 0].mean()),
               'mean_per_image_psnr_db': float(per_image[:, 1].mean()),
               'mean_per_image_ssim': float(per_image[:, 2].mean()), 'latency': times}
        results.append(row)
        (root / 'partial_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    baseline = next((r for r in results if r['method'] == 'unprotected'), None)
    if baseline:
        for row in results:
            row['latency_overhead_x'] = row['latency']['median_ms'] / baseline['latency']['median_ms']
    (root / 'measured_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)
    print('COMPLETE:', root)


if __name__ == '__main__':
    main()
