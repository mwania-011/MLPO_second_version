#!/usr/bin/env python3
"""Read-only-source CelebA gradient inversion validation. No target training.

Requires the original run_celeba_attack_resistance.py, its original NPZ exports,
original gradient_inversion.json, original CelebA images, and frozen v4 checkpoint.
Writes ONLY to a new, non-existing output directory.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

EXPECTED_CHECKPOINT_SHA = '3463824019a2c24feb43b24dcfe1be58d24d10d4bd224a7f084bced483dec860'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_v4_model(v4_root):
    # Load by absolute file path, avoiding the v4/v5 'scripts' package collision.
    sys.path.insert(0, str(v4_root))
    preflight = load_module('scripts.preflight_celeba_attributes',
                            v4_root / 'scripts' / 'preflight_celeba_attributes.py')
    training = load_module('celeba_train_mlpo_v4_validation',
                           v4_root / 'scripts' / 'celeba_train_mlpo.py')
    return training.Model, list(preflight.ATTRS)


def fit_per_image(pred, target):
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f'Observation shape mismatch: {pred.shape} vs {target.shape}')
    return (pred - target).square().mean(dim=1)


def select_per_image(best_images, best_fit, best_restart, candidates, fits, restart):
    """Select by observed fit, never by access to original image."""
    improved = fits < best_fit
    if best_images is None:
        best_images = candidates.detach().clone()
    else:
        best_images[improved] = candidates.detach()[improved]
    best_fit[improved] = fits[improved]
    best_restart[improved] = restart
    return best_images, best_fit, best_restart


def test_selection():
    fits = [torch.tensor([0.01, 0.20]), torch.tensor([0.20, 0.01])]
    best = torch.full((2,), float('inf'))
    restarts = torch.full((2,), -1, dtype=torch.long)
    images = None
    for r, f in enumerate(fits):
        candidates = torch.full((2, 3, 4, 4), float(r))
        images, best, restarts = select_per_image(images, best, restarts, candidates, f, r)
    assert best.tolist() == [0.01, 0.01] or torch.allclose(best, torch.tensor([.01, .01]))
    assert restarts.tolist() == [0, 1]
    assert images[0].mean().item() == 0 and images[1].mean().item() == 1
    assert torch.allclose(fit_per_image(torch.tensor([[1., 2.], [3., 4.]]),
                                        torch.zeros(2, 2)), torch.tensor([2.5, 12.5]))
    print('SELF-TEST PASS: per-image selection, tie behavior and observation-fit shape')


def forward_observation(model, legacy, candidate, noise, channel):
    x = (candidate - 0.5) / 0.5
    h = model.hidden(x)
    return h if channel == 'unprotected' else legacy.make_protected_observation(model, h, noise)


def tv_per_image(x):
    return ((x[:, :, :, 1:] - x[:, :, :, :-1]).abs().flatten(1).mean(1) +
            (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().flatten(1).mean(1))


def run_attack(model, legacy, observations, images, noise, ids, *, channel, device,
               steps, restarts, batch_size, tv_weight, log_every, lr):
    records = []
    curves = []
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        target = torch.as_tensor(observations[start:end], dtype=torch.float32, device=device)
        originals = torch.as_tensor(images[start:end], dtype=torch.float32, device=device) / 255.0
        batch_noise = torch.as_tensor(noise[start:end], dtype=torch.int64, device=device)
        n = len(target)
        best_fit = torch.full((n,), float('inf'), device=device)
        best_restart = torch.full((n,), -1, dtype=torch.long, device=device)
        best_images = None
        per_restart = [[] for _ in range(n)]
        for restart in range(restarts):
            # Same initialization convention as the original campaign.
            torch.manual_seed(20261017 + start * 31 + restart)
            z = torch.randn((n, 3, 64, 64), device=device, requires_grad=True)
            opt = torch.optim.Adam([z], lr=lr)
            history = []
            for step in range(steps + 1):
                if step == steps:
                    with torch.no_grad():
                        cand = torch.sigmoid(z)
                        pred = forward_observation(model, legacy, cand, batch_noise, channel)
                        fits = fit_per_image(pred, target)
                        tvs = tv_per_image(cand)
                        history.append((step, fits.detach().cpu().tolist(),
                                        tvs.detach().cpu().tolist(), None))
                    break
                opt.zero_grad(set_to_none=True)
                cand = torch.sigmoid(z)
                pred = forward_observation(model, legacy, cand, batch_noise, channel)
                fits = fit_per_image(pred, target)
                tvs = tv_per_image(cand)
                objective = fits.mean() + tv_weight * tvs.mean()
                objective.backward()
                grad_norm = float(z.grad.detach().norm().item())
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f'Nonfinite gradient: {channel}, batch={start}, restart={restart}')
                if step == 0 or step % log_every == 0 or step == steps - 1:
                    history.append((step, fits.detach().cpu().tolist(),
                                    tvs.detach().cpu().tolist(), grad_norm))
                opt.step()
            with torch.no_grad():
                candidate = torch.sigmoid(z).clamp(0, 1)
                exact_pred = forward_observation(model, legacy, candidate, batch_noise, channel)
                exact_fits = fit_per_image(exact_pred, target)
                best_images, best_fit, best_restart = select_per_image(
                    best_images, best_fit, best_restart, candidate, exact_fits, restart)
                for j in range(n):
                    per_restart[j].append({
                        'restart': restart,
                        'initial_fit_mse': float(history[0][1][j]),
                        'final_fit_mse': float(exact_fits[j].item()),
                        'initial_tv': float(history[0][2][j]),
                        'final_tv': float(history[-1][2][j]),
                        'initial_gradient_norm': history[0][3],
                    })
            for step, fits_h, tv_h, gn in history:
                for j in range(n):
                    curves.append({'channel': channel, 'id': ids[start + j],
                                   'restart': restart, 'step': step,
                                   'exact_observation_fit_mse': float(fits_h[j]),
                                   'tv': float(tv_h[j]),
                                   'batch_gradient_norm': gn})
        with torch.no_grad():
            mse = (best_images - originals).square().flatten(1).mean(1)
            for j in range(n):
                err = float(mse[j].item())
                records.append({
                    'id': ids[start + j], 'channel': channel,
                    'mse': err, 'psnr_db': float(-10 * math.log10(max(err, 1e-12))),
                    'selected_restart': int(best_restart[j].item()),
                    'selected_exact_fit_mse': float(best_fit[j].item()),
                    'restarts': per_restart[j],
                })
        print(f'{channel}: {end}/{len(ids)} images, mean selected fit={best_fit.mean().item():.6g}', flush=True)
    return records, curves


def summarize(rows):
    a = np.array([r['mse'] for r in rows], dtype=np.float64)
    p = np.array([r['psnr_db'] for r in rows], dtype=np.float64)
    f = np.array([r['selected_exact_fit_mse'] for r in rows], dtype=np.float64)
    return {'n': len(rows), 'mse_mean': float(a.mean()),
            'mse_sd': float(a.std(ddof=1)), 'psnr_mean_db': float(p.mean()),
            'exact_observation_fit_mse_mean': float(f.mean()),
            'exact_observation_fit_mse_median': float(np.median(f)),
            'selected_restart_counts': {str(i): sum(r['selected_restart'] == i for r in rows)
                                        for i in sorted({r['selected_restart'] for r in rows})}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--v4-root', type=Path)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--legacy-script', type=Path)
    p.add_argument('--baseline-dir', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--restarts', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--original-export-batch-size', type=int, default=128)
    p.add_argument('--tv-weight', type=float, default=1e-4)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--log-every', type=int, default=10)
    args = p.parse_args()
    test_selection()
    if args.self_test:
        return
    required = ('v4_root', 'data_root', 'checkpoint', 'legacy_script', 'baseline_dir', 'output')
    for field in required:
        if getattr(args, field) is None:
            p.error(f'--{field.replace("_", "-")} is required')
    if min(args.steps, args.restarts, args.batch_size, args.original_export_batch_size,
           args.log_every) < 1 or args.tv_weight < 0 or args.lr <= 0:
        p.error('Invalid numeric attack configuration')
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite output directory: {args.output}')
    for path in (args.checkpoint, args.legacy_script,
                 args.baseline_dir / 'gradient_inversion.json',
                 args.baseline_dir / 'celeba_unprotected.npz',
                 args.baseline_dir / 'celeba_protected.npz'):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    actual_sha = sha256(args.checkpoint)
    if actual_sha != EXPECTED_CHECKPOINT_SHA:
        raise ValueError(f'Frozen CelebA checkpoint SHA mismatch: {actual_sha}')
    baseline_files = [args.baseline_dir / n for n in
                      ('gradient_inversion.json', 'attribute_inference_report.json',
                       'celeba_unprotected.npz', 'celeba_protected.npz')]
    baseline_sha = {str(f.resolve()): sha256(f) for f in baseline_files if f.exists()}
    with (args.baseline_dir / 'gradient_inversion.json').open(encoding='utf-8') as f:
        old = json.load(f)
    ids = [r['id'] for r in old['unprotected']]
    protected_ids = [r['id'] for r in old['protected_noise_known_upper_bound']]
    if len(ids) != 32 or len(set(ids)) != 32 or ids != protected_ids:
        raise ValueError('Baseline 32 image IDs are not unique and matched')
    legacy = load_module('celeba_attack_legacy_validation', args.legacy_script.resolve())
    Model, attrs = load_v4_model(args.v4_root.resolve())
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if list(ckpt['attributes']) != attrs:
        raise ValueError('Checkpoint attribute order differs from original v4 training module')
    device = torch.device(args.device)
    model = Model().to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    # Reconstruct exact original 5,000-test-image export, including fixed noise.
    dataset = legacy.CelebAAllAttributes(args.data_root.resolve(), 'test')
    print('Reconstructing original test observations for exact noise/ID verification...', flush=True)
    split = legacy.export_split(model, dataset, 'test', 5000, 71017 + 2 * 1000003,
                                args.original_export_batch_size, device)
    for channel in ('unprotected', 'protected'):
        with np.load(args.baseline_dir / f'celeba_{channel}.npz', allow_pickle=False) as npz:
            if not np.array_equal(npz['test_ids'], split['ids']):
                raise ValueError(f'{channel}: original test IDs mismatch')
            original_obs = npz['test_obs']
            diff = float(np.max(np.abs(original_obs - split[channel])))
            if diff > 1e-6:
                raise ValueError(f'{channel}: original observation mismatch, max={diff}')
            print(f'{channel}: verified {len(original_obs)} matched observations; max diff={diff:g}', flush=True)
    pos = {name: i for i, name in enumerate(split['ids'].tolist())}
    if any(name not in pos for name in ids):
        raise ValueError('Baseline inversion ID absent from reconstructed official test subset')
    ix = np.array([pos[name] for name in ids], dtype=np.int64)
    original_by_id = {key: split[key][ix] for key in ('images', 'noise', 'unprotected', 'protected')}
    # New directory is created only after all provenance checks pass.
    args.output.mkdir(parents=True, exist_ok=False)
    config = {'baseline_dir': str(args.baseline_dir.resolve()),
              'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': actual_sha,
              'legacy_script_sha256': sha256(args.legacy_script),
              'baseline_artifact_sha256_before': baseline_sha,
              'matched_ids': ids, 'steps': args.steps, 'restarts': args.restarts,
              'batch_size': args.batch_size, 'original_export_batch_size': args.original_export_batch_size,
              'lr': args.lr, 'tv_weight': args.tv_weight,
              'attacker_knowledge': {'unprotected': 'white-box weights and released hidden representation',
                  'protected_noise_known_upper_bound': 'white-box weights, operator and exact realized noise'},
              'methodological_limitations': [
                  'BPDA/straight-through backward is not a true gradient of the quantized forward',
                  'Per-image best restart selected by exact observation fit, not reconstruction MSE',
                  'Fixed 32 images and one frozen target checkpoint; not a comprehensive SOTA attack benchmark',
                  'Noise-known protected attack is not public-only threat model',
                  'Optimization failure cannot be interpreted as security without stronger adaptive attacks']}
    (args.output / 'provenance.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    all_results = {}
    curves = []
    for channel in ('unprotected', 'protected_noise_known_upper_bound'):
        key = 'unprotected' if channel == 'unprotected' else 'protected'
        rows, c = run_attack(model, legacy, original_by_id[key], original_by_id['images'],
                             original_by_id['noise'], ids, channel=channel, device=device,
                             steps=args.steps, restarts=args.restarts, batch_size=args.batch_size,
                             tv_weight=args.tv_weight, log_every=args.log_every, lr=args.lr)
        all_results[channel] = rows
        all_results[channel + '_summary'] = summarize(rows)
        curves.extend(c)
        (args.output / f'{channel}_per_image.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    baseline = {k: old[k + '_summary'] for k in ('unprotected', 'protected_noise_known_upper_bound')}
    all_results['baseline_summary_unchanged'] = baseline
    diffs = np.array([p['mse'] - u['mse'] for u, p in zip(
        all_results['unprotected'], all_results['protected_noise_known_upper_bound'])])
    rng = np.random.default_rng(71017)
    boot = np.mean(diffs[rng.integers(0, len(diffs), (20000, len(diffs)))], axis=1)
    all_results['paired_comparison'] = {'n': len(diffs), 'mean_protected_minus_unprotected_mse': float(diffs.mean()),
        'bootstrap_95ci': [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        'protected_higher_mse': int((diffs > 0).sum()),
        'protected_lower_mse': int((diffs < 0).sum())}
    (args.output / 'gradient_validation_report.json').write_text(json.dumps(all_results, indent=2), encoding='utf-8')
    import csv
    with (args.output / 'convergence_curves.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    baseline_sha_after = {str(f.resolve()): sha256(f) for f in baseline_files if f.exists()}
    if baseline_sha != baseline_sha_after:
        raise RuntimeError('Baseline artifact hash changed unexpectedly')
    print(json.dumps({'status': 'PASS', 'output': str(args.output),
                      'baseline_sha256_unchanged': True,
                      'unprotected': all_results['unprotected_summary'],
                      'protected': all_results['protected_noise_known_upper_bound_summary'],
                      'paired_comparison': all_results['paired_comparison']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
