"""Frozen-feature matched reconstruction attacks for SplitNN-64/NoPeek-style/PAN-style.

This evaluates the *unprotected 64D feature* at the model/receiver boundary.
It does not evaluate MLPO's public keyed release, nor certify a published defense.
"""
import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from scripts.run_published_baseline_candidates_v1 import Split64
from scripts.verified_recovery.verified_core import make_datasets

METHODS = ('splitnn64', 'nopeek_style', 'pan_style')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normal_params(meta, device):
    mean, std = meta['normalization']
    return (torch.tensor(mean, device=device).view(1, 3, 1, 1),
            torch.tensor(std, device=device).view(1, 3, 1, 1))


def to_rgb(x, mean, std):
    return (x * std + mean).clamp(0, 1)


class MLPDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 1024), nn.GELU(), nn.Linear(1024, 2048),
                                 nn.GELU(), nn.Linear(2048, 3072), nn.Sigmoid())

    def forward(self, z):
        return self.net(z).reshape(-1, 3, 32, 32)


class ConvDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(64, 256 * 4 * 4), nn.GELU())
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(256, 128, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(64, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, z):
        return self.net(self.fc(z).reshape(-1, 256, 4, 4))


def build_decoder(name):
    return MLPDecoder() if name == 'mlp' else ConvDecoder()


def ssim_per_image(pred, target):
    """Global SSIM, RGB channel-averaged, [0,1], not windowed SSIM."""
    dims = (2, 3)
    mu_x = pred.mean(dim=dims)
    mu_y = target.mean(dim=dims)
    var_x = ((pred - mu_x[..., None, None]) ** 2).mean(dim=dims)
    var_y = ((target - mu_y[..., None, None]) ** 2).mean(dim=dims)
    cov = ((pred - mu_x[..., None, None]) * (target - mu_y[..., None, None])).mean(dim=dims)
    c1, c2 = .01 ** 2, .03 ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2) /
             ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)))
    return score.mean(dim=1)


def evaluate(decoder, features, images, batch_size, device):
    decoder.eval()
    sums = {'mse': 0., 'psnr_db': 0., 'ssim_global': 0.}
    n = 0
    with torch.inference_mode():
        for i in range(0, len(features), batch_size):
            z = features[i:i + batch_size].to(device)
            target = images[i:i + batch_size].to(device)
            pred = decoder(z)
            mse = (pred - target).square().flatten(1).mean(1)
            psnr = -10 * torch.log10(mse.clamp_min(1e-12))
            ssim = ssim_per_image(pred, target)
            for key, vec in [('mse', mse), ('psnr_db', psnr), ('ssim_global', ssim)]:
                sums[key] += float(vec.double().sum().item())
            n += len(z)
    return {'images': n, **{k: v / n for k, v in sums.items()}}


def extract(model, dataset, meta, batch_size, device, limit=None):
    if limit is not None:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    mean, std = normal_params(meta, device)
    zs, imgs = [], []
    model.eval()
    with torch.inference_mode():
        for x, _ in loader:
            x = x.to(device)
            _, z = model(x)
            if z.ndim != 2 or z.shape[1] != 64:
                raise RuntimeError(f'Expected 64D attacker observation, got {tuple(z.shape)}')
            zs.append(z.detach().cpu().contiguous())
            imgs.append(to_rgb(x, mean, std).cpu().contiguous())
    return torch.cat(zs), torch.cat(imgs)


def frozen_model(checkpoint, device, method, dataset, seed, expected_split):
    # Trust only locally generated checkpoints; weights_only=False is NOT used.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for key, expected in [('method', method), ('dataset', dataset), ('seed', seed),
                          ('split_index_sha256', expected_split)]:
        if saved.get(key) != expected:
            raise RuntimeError(f'Checkpoint metadata mismatch: {key}')
    if saved.get('epoch', 0) < 1:
        raise RuntimeError('Checkpoint has no valid selected epoch')
    model = Split64().to(device)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, saved['epoch'], saved['validation']


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    with open(temp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def train_attack(decoder, train_z, train_y, val_z, val_y, seed, epochs, batch_size, lr, device, out):
    seed_all(seed)
    decoder.to(device)
    opt = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=1e-4)
    best = float('inf')
    history = []
    for epoch in range(1, epochs + 1):
        decoder.train()
        generator = torch.Generator().manual_seed(seed * 1000003 + epoch)
        order = torch.randperm(len(train_z), generator=generator)
        total = 0.
        for ids in order.split(batch_size):
            z = train_z[ids].to(device)
            y = train_y[ids].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(decoder(z), y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite reconstruction loss')
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        val = evaluate(decoder, val_z, val_y, batch_size, device)
        row = {'epoch': epoch, 'train_mse': total / len(train_z), 'validation': val}
        history.append(row)
        if val['mse'] < best:
            best = val['mse']
            torch.save({'state_dict': decoder.state_dict(), 'epoch': epoch,
                        'validation': val}, out / 'selected_decoder.pt')
        print(json.dumps(row), flush=True)
    atomic_json(out / 'attacker_history.json', history)
    # Only the attacker's validation-selected checkpoint is used for final evaluation.
    selected = torch.load(out / 'selected_decoder.pt', map_location='cpu', weights_only=True)
    decoder.load_state_dict(selected['state_dict'], strict=True)
    return decoder, selected['epoch'], selected['validation']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('cifar10', 'svhn'), default='cifar10')
    p.add_argument('--data-root', required=True)
    p.add_argument('--classification-root', default='results_baseline_50epoch_v1')
    p.add_argument('--output-root', default='results_matched_attack_v1')
    p.add_argument('--classifier-seed', type=int, default=20261017)
    p.add_argument('--attacker-seeds', type=int, nargs='+', default=[20261018, 20261019, 20261020])
    p.add_argument('--decoders', nargs='+', choices=('mlp', 'conv'), default=['mlp', 'conv'])
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--train-limit', type=int, default=None, help='Smoke test only: reduces attack train data')
    p.add_argument('--validation-limit', type=int, default=None, help='Smoke test only')
    p.add_argument('--official-test', action='store_true', help='Run held-out official test only after protocol freeze')
    p.add_argument('--deterministic', action='store_true')
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0 or not a.attacker_seeds:
        p.error('Invalid attacker configuration')
    if len(set(a.attacker_seeds)) != len(a.attacker_seeds) or len(set(a.decoders)) != len(a.decoders):
        p.error('Duplicate seeds or decoders')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    if a.deterministic:
        if a.device.startswith('cuda') and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
            p.error('Set CUBLAS_WORKSPACE_CONFIG before Python startup')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    # Strict preflight: no partially started campaign if any output exists.
    tasks = [(method, decoder, seed) for method in METHODS for decoder in a.decoders for seed in a.attacker_seeds]
    for method, decoder, seed in tasks:
        dest = Path(a.output_root) / a.dataset / method / decoder / f'attacker_seed_{seed}'
        if dest.exists():
            raise FileExistsError(f'Refusing overwrite: {dest}')
        best = Path(a.classification_root) / a.dataset / method / f'seed_{a.classifier_seed}' / 'best.pt'
        if not best.is_file():
            raise FileNotFoundError(f'Missing classifier checkpoint: {best}')
    # Reconstruct the exact split using the classifier's split seed.
    train_aug, val_clean, official_test, meta = make_datasets(a.dataset, a.data_root, a.classifier_seed, download=False)
    # Attackers must see clean training images, not stochastic classification augmentation.
    from torchvision import transforms as T
    from torchvision.datasets import CIFAR10, SVHN
    mean, std = meta['normalization']
    transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    if a.dataset == 'cifar10':
        clean_train_full = CIFAR10(root=a.data_root, train=True, download=False, transform=transform)
    else:
        clean_train_full = SVHN(root=a.data_root, split='train', download=False, transform=transform)
    train_indices = train_aug.indices
    clean_train = Subset(clean_train_full, train_indices)
    if len(clean_train) != meta['train_count'] or len(val_clean) != meta['validation_count']:
        raise RuntimeError('Split count mismatch')
    device = torch.device(a.device)
    for method in METHODS:
        best = Path(a.classification_root) / a.dataset / method / f'seed_{a.classifier_seed}' / 'best.pt'
        model, selected_epoch, classifier_validation = frozen_model(best, device, method, a.dataset,
                                                                    a.classifier_seed, meta['split_index_sha256'])
        print(f'EXTRACT {method}: train={len(clean_train)} val={len(val_clean)} test_enabled={a.official_test}', flush=True)
        train_z, train_y = extract(model, clean_train, meta, a.batch_size, device, a.train_limit)
        val_z, val_y = extract(model, val_clean, meta, a.batch_size, device, a.validation_limit)
        # All methods use the same raw image indices, same clean target domain and same attack budget.
        test_z = test_y = None
        if a.official_test:
            test_z, test_y = extract(model, official_test, meta, a.batch_size, device)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        for decoder_name in a.decoders:
            for attacker_seed in a.attacker_seeds:
                dest = Path(a.output_root) / a.dataset / method / decoder_name / f'attacker_seed_{attacker_seed}'
                dest.mkdir(parents=True, exist_ok=False)
                seed_all(attacker_seed)
                decoder = build_decoder(decoder_name)
                decoder, attack_epoch, attack_val = train_attack(decoder, train_z, train_y, val_z, val_y,
                    attacker_seed, a.epochs, a.batch_size, a.lr, device, dest)
                report = {
                    'method': method, 'method_status': 'CANDIDATE_NOT_PUBLISHED_REPRODUCTION',
                    'dataset': a.dataset, 'classifier_seed': a.classifier_seed,
                    'classifier_best_epoch': selected_epoch, 'classifier_validation': classifier_validation,
                    'classifier_checkpoint_sha256': digest(best),
                    'split_index_sha256': meta['split_index_sha256'],
                    'attacker_seed': attacker_seed, 'decoder': decoder_name,
                    'attacker_epochs_budget': a.epochs, 'attacker_selected_epoch': attack_epoch,
                    'attacker_training_images': len(train_z), 'attacker_validation_images': len(val_z),
                    'attack_validation': attack_val,
                    'official_test_evaluated': bool(a.official_test),
                    'official_test': evaluate(decoder, test_z, test_y, a.batch_size, device) if a.official_test else None,
                    'observation': 'RAW 64D adapter output before receiver; no masking, no quantization',
                    'metric_domain': 'RGB [0,1], per-image MSE and PSNR, global-channel-averaged SSIM',
                    'caveat': 'Global SSIM is not windowed SSIM; privacy claims require independent threat-model review.'}
                atomic_json(dest / 'metrics.json', report)
                print(json.dumps({'method': method, 'decoder': decoder_name, 'seed': attacker_seed,
                                  'validation': attack_val, 'official_test': report['official_test']}), flush=True)
                del decoder
        del train_z, train_y, val_z, val_y, test_z, test_y

if __name__ == '__main__':
    main()
