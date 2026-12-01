"""Independent, artifact-driven reconstruction evaluation. Does not load historical scripts.

Input: one .npz per method with train_features, val_features, eval_features,
train_images, val_images, eval_images, plus train_ids, val_ids, eval_ids.
Images must be RGB NCHW floats in [0,1]. Features are N,D float arrays.
The eval partition must be held out from all training/model selection.

No official test-set access is performed by this script: it only evaluates supplied arrays.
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


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class ResidualDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.inp = nn.Linear(dim, 1024)
        self.res = nn.Sequential(nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024))
        self.out = nn.Linear(1024, 3 * 32 * 32)

    def forward(self, x):
        h = self.inp(x)
        h = h + self.res(h)
        return torch.sigmoid(self.out(F.relu(h)).reshape(-1, 3, 32, 32))


class ConvDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, 256 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid())

    def forward(self, x):
        return self.net(self.fc(x).reshape(-1, 256, 4, 4))


def ssim_per_image(x, y):
    # Standard Gaussian-window SSIM: 11x11, sigma=1.5, data_range=1,
    # reflect padding, averaged over RGB channels and spatial locations.
    coords = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    kernel = torch.exp(-coords.square() / (2 * 1.5 ** 2))
    kernel = kernel / kernel.sum()
    window = (kernel[:, None] * kernel[None, :]).reshape(1, 1, 11, 11).repeat(3, 1, 1, 1)
    def blur(z):
        return F.conv2d(F.pad(z, (5, 5, 5, 5), mode='reflect'), window, groups=3)
    mx, my = blur(x), blur(y)
    vx = (blur(x*x) - mx*mx).clamp_min(0)
    vy = (blur(y*y) - my*my).clamp_min(0)
    cov = blur(x*y) - mx*my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(vx+vy+c2))
    return s.mean(dim=(1, 2, 3))


def read_npz(path):
    keys = [f'{split}_{kind}' for split in ('train', 'val', 'eval') for kind in ('features', 'images', 'ids')]
    with np.load(path, allow_pickle=False) as data:
        if any(k not in data for k in keys):
            raise ValueError(f'{path}: missing keys {sorted(set(keys)-set(data.files))}')
        arrays = {k: data[k].copy() for k in keys}
    for split in ('train', 'val', 'eval'):
        f, x, ids = (arrays[f'{split}_{k}'] for k in ('features', 'images', 'ids'))
        if f.ndim != 2 or x.ndim != 4 or x.shape[1:] != (3, 32, 32) or len(f) != len(x) or len(ids) != len(f):
            raise ValueError(f'{path}: invalid {split} shapes')
        if len(f) == 0 or not np.isfinite(f).all() or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError(f'{path}: nonfinite or out-of-range {split} data')
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f'{path}: duplicate {split} IDs')
    id_sets = [set(map(str, arrays[f'{s}_ids'])) for s in ('train', 'val', 'eval')]
    if any(id_sets[i] & id_sets[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError(f'{path}: overlapping train/val/eval IDs')
    return arrays


def score(model, feats, imgs, batch, device):
    model.eval()
    mse, psnr, ssim = [], [], []
    with torch.inference_mode():
        for start in range(0, len(feats), batch):
            f = torch.from_numpy(feats[start:start+batch]).float().to(device)
            x = torch.from_numpy(imgs[start:start+batch]).float().to(device)
            pred = model(f)
            err = (pred - x).square().mean(dim=(1,2,3))
            mse.extend(err.cpu().tolist())
            psnr.extend((-10 * torch.log10(err.clamp_min(1e-12))).cpu().tolist())
            ssim.extend(ssim_per_image(pred, x).cpu().tolist())
    return {'mse': float(np.mean(mse)), 'psnr_db': float(np.mean(psnr)),
            'ssim': float(np.mean(ssim)), 'n': len(mse)}


def fit(data, architecture, seed, epochs, batch, lr, device, out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda': torch.cuda.manual_seed_all(seed)
    dim = data['train_features'].shape[1]
    model = (ResidualDecoder(dim) if architecture == 'mlp' else ConvDecoder(dim)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    f = torch.from_numpy(data['train_features']).float()
    x = torch.from_numpy(data['train_images']).float()
    history = []
    best = float('inf'); best_epoch = None
    for epoch in range(1, epochs+1):
        model.train(); gen = torch.Generator().manual_seed(seed + epoch)
        perm = torch.randperm(len(f), generator=gen)
        for idx in perm.split(batch):
            feats = f[idx].to(device); images = x[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(feats), images)
            loss.backward(); optimizer.step()
        val = score(model, data['val_features'], data['val_images'], batch, device)
        history.append({'epoch': epoch, 'val_mse': val['mse']})
        if val['mse'] < best:
            best, best_epoch = val['mse'], epoch
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, out / 'best_attacker.pt')
        print(f'{out.name} epoch {epoch}/{epochs} val_mse={val["mse"]:.6f}', flush=True)
    state = torch.load(out / 'best_attacker.pt', map_location=device, weights_only=True)
    model.load_state_dict(state['state_dict'])
    return score(model, data['eval_features'], data['eval_images'], batch, device), history, best_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, help='JSON mapping five method names to NPZ paths')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seeds', type=int, nargs='+', default=[42,123,456])
    p.add_argument('--architectures', nargs='+', choices=['mlp','conv'], default=['mlp','conv'])
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or len(set(args.seeds)) != len(args.seeds):
        p.error('invalid training arguments')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    with open(args.manifest, encoding='utf8') as f: manifest = json.load(f)
    required = {'unprotected','gaussian','learned_obfuscation','quantization_only','mlpo_v6'}
    if set(manifest) != required: p.error(f'manifest must contain exactly {sorted(required)}')
    out = Path(args.output_dir)
    if out.exists(): p.error(f'refusing to overwrite existing output: {out}')
    out.mkdir(parents=True)
    arrays = {k: read_npz(Path(v)) for k,v in manifest.items()}
    ref = arrays['unprotected']
    for method, d in arrays.items():
        for split in ('train','val','eval'):
            if not np.array_equal(d[f'{split}_ids'], ref[f'{split}_ids']):
                raise ValueError(f'{method}: {split} ID order differs')
            if not np.array_equal(d[f'{split}_images'], ref[f'{split}_images']):
                raise ValueError(f'{method}: {split} images differ')
    report = {'protocol':'matched_reconstruction_v1','manifest':manifest,
              'source_sha256':{k:sha256(Path(v)) for k,v in manifest.items()},
              'attacker_epochs':args.epochs,'batch_size':args.batch_size,'lr':args.lr,
              'seeds':args.seeds,'architectures':args.architectures,
              'ssim':'Gaussian 11x11 sigma1.5 RGB reflect data_range1',
              'psnr':'mean per-image PSNR, data_range1', 'results':{}}
    for method,d in arrays.items():
        report['results'][method] = {}
        for architecture in args.architectures:
            report['results'][method][architecture] = {}
            for seed in args.seeds:
                target = out / method / architecture / str(seed)
                target.mkdir(parents=True)
                metrics, history, epoch = fit(d,architecture,seed,args.epochs,args.batch_size,args.lr,device,target)
                record = {'metrics':metrics,'best_epoch':epoch,'history':history,
                          'attacker_checkpoint_sha256':sha256(target/'best_attacker.pt')}
                with (target/'metrics.json').open('x') as f: json.dump(record,f,indent=2)
                report['results'][method][architecture][str(seed)] = record
    with (out/'report.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('FINISHED:',out/'report.json')

if __name__ == '__main__': main()