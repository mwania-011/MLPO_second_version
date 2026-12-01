"""Standalone, fail-closed DP-SGD candidate for MLPO-v5. Requires Opacus.
Training-record DP, not inference-time representation DP. Never modifies existing experiments.
"""
import argparse, hashlib, json, os, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

METHOD = 'dp_sgd_candidate_groupnorm'
TARGETS = (2.0, 4.0, 8.0)
SEED = 20261017
DELTA = 1e-5
EPOCHS = 50
BATCH = 128
CLIP = 1.0


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with open(temp, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_model():
    from scripts.run_published_baseline_candidates_v1 import Split64
    model = Split64()
    # Explicit GN architecture: no silent BatchNorm replacement during training.
    def replace(m):
        for name, child in list(m.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                channels = child.num_features
                groups = next(g for g in (32,16,8,4,2,1) if channels % g == 0)
                setattr(m, name, nn.GroupNorm(groups, channels, affine=True))
            else: replace(child)
    replace(model)

    # Opacus compatibility: disable in-place activation operations.
    for layer in model.modules():
        if isinstance(layer, nn.ReLU):
            layer.inplace = False

    # Avoid in-place residual additions in torchvision ResNet-18.
    from torchvision.models.resnet import BasicBlock

    def safe_basicblock_forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out

    for layer in model.modules():
        if isinstance(layer, BasicBlock):
            layer.forward = safe_basicblock_forward.__get__(
                layer, type(layer)
            )

    if any(isinstance(m, nn.ReLU) and m.inplace
           for m in model.modules()):
        raise RuntimeError("In-place ReLU remains")

    if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise RuntimeError('BatchNorm remains')
    return model


def load_train(dataset, data_root, seed):
    from scripts.verified_recovery.verified_core import make_datasets
    train, _val, _test, meta = make_datasets(dataset, data_root, seed, download=False)
    return train, meta


def calibrate(dataset_size, epsilon, delta=DELTA, epochs=EPOCHS, batch=BATCH):
    from opacus.accountants.utils import get_noise_multiplier
    rate = 1.0 / int(np.ceil(dataset_size / batch))
    sigma = get_noise_multiplier(target_epsilon=epsilon, target_delta=delta,
                                 sample_rate=rate, epochs=epochs, accountant='prv', epsilon_tolerance=0.005)
    if not (np.isfinite(sigma) and sigma > 0): raise RuntimeError('Invalid calibrated noise')
    return float(sigma), rate


def protocol(dataset, epsilon, data_root, output_root, seed, epochs, batch, lr, clip, delta, physical_batch):
    if epsilon not in TARGETS: raise ValueError('Target epsilon not frozen')
    if (seed, epochs, batch, clip, delta) != (SEED, EPOCHS, BATCH, CLIP, DELTA):
        raise ValueError('Frozen protocol mismatch')
    if not 0 < physical_batch <= batch: raise ValueError('Invalid physical batch')
    size = {'cifar10': 45000, 'svhn': 65932}[dataset]
    sigma, rate = calibrate(size, epsilon, delta, epochs, batch)
    return dict(protocol='DP_SGD_INTEGRATED_V1', method=METHOD, dataset=dataset,
                target_epsilon=epsilon, delta=delta, noise_multiplier=sigma,
                accountant='prv', sample_rate=rate, poisson_sampling=True,
                privacy_unit='one training image', train_count=size,
                seed=seed, epochs=epochs, expected_batch_size=batch,
                max_physical_batch_size=physical_batch, clipping='per-sample global L2',
                max_grad_norm=clip, optimizer='SGD', lr=lr,
                architecture='ResNet18 GroupNorm + 64-D adapter + receiver',
                selection='final epoch only; no private validation checkpoint selection',
                inference_privacy_guarantee=False,
                official_test_training_access=False,
                dataset_root=str(Path(data_root).resolve()), output_root=str(Path(output_root).resolve()))


def train(args):
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator
    from opacus.utils.batch_memory_manager import BatchMemoryManager
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    seed_all(args.seed)
    trainset, split = load_train(args.dataset, args.data_root, args.seed)
    cfg = protocol(args.dataset, args.epsilon, args.data_root, args.output_root,
                   args.seed, args.epochs, args.batch_size, args.lr, args.max_grad_norm,
                   args.delta, args.physical_batch_size)
    if len(trainset) != cfg['train_count']: raise RuntimeError('Train split size mismatch')
    cfg['split_index_sha256'] = split['split_index_sha256']
    model = make_model().to(args.device)
    errors = ModuleValidator.validate(model, strict=False)
    if errors: raise RuntimeError('Opacus model validation failed: '+repr(errors))
    base_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                             drop_last=False, pin_memory=args.device.startswith('cuda'))
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    engine = PrivacyEngine(accountant='prv', secure_mode=False)
    model, optimizer, loader = engine.make_private(
        module=model, optimizer=optimizer, data_loader=base_loader,
        noise_multiplier=cfg['noise_multiplier'], max_grad_norm=args.max_grad_norm,
        poisson_sampling=True)
    # The actual sample rate is determined by Opacus' loader; verify calibration assumption.
    actual_rate = 1 / len(loader)
    if abs(actual_rate - cfg['sample_rate']) > 1e-10:
        raise RuntimeError(f'Poisson sample rate mismatch: {actual_rate} != {cfg["sample_rate"]}')
    root = Path(args.output_root) / args.dataset / f'eps_{int(args.epsilon)}' / f'seed_{args.seed}'
    root.mkdir(parents=True, exist_ok=False)
    cfg['secure_mode'] = False
    cfg['privacy_claim_note'] = 'PRV accounting for sampled training records; non-cryptographic PRNG; not a certified deployment guarantee.'
    atomic_json(root / 'frozen_protocol.json', cfg)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); n_steps=0; loss_total=0.; n_examples=0
        with BatchMemoryManager(data_loader=loader, max_physical_batch_size=args.physical_batch_size,
                                optimizer=optimizer) as safe_loader:
            for x,y in safe_loader:
                x=x.to(args.device); y=y.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(x)
                loss = nn.functional.cross_entropy(logits, y)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward(); optimizer.step()
                loss_total += loss.item()*len(y); n_examples += len(y)
                n_steps += int(not optimizer._is_last_step_skipped) if hasattr(optimizer, '_is_last_step_skipped') else 0
        eps = float(engine.get_epsilon(args.delta))
        record = dict(epoch=epoch, epsilon=eps, delta=args.delta, physical_batches=n_examples,
                      optimizer_steps=n_steps, train_loss=loss_total/max(1,n_examples))
        history.append(record)
        atomic_json(root / f'epoch_{epoch:03d}_privacy.json', record)
        print(json.dumps(record), flush=True)
        if eps > args.epsilon + 0.05:
            raise RuntimeError(f'Privacy target exceeded: {eps} > {args.epsilon}')
    final_eps = float(engine.get_epsilon(args.delta))
    if not engine.accountant.history: raise RuntimeError('Empty privacy accountant')
    if final_eps > args.epsilon + 0.05: raise RuntimeError('Final epsilon exceeds target')
    checkpoint = root / 'final.pt'
    if checkpoint.exists(): raise FileExistsError(checkpoint)
    payload = dict(state_dict=model._module.state_dict(), epoch=args.epochs, dataset=args.dataset,
                   method=METHOD, seed=args.seed, split_index_sha256=split['split_index_sha256'],
                   protocol=cfg, achieved_epsilon=final_eps, delta=args.delta,
                   accountant_state=engine.accountant.state_dict(), history=history)
    torch.save(payload, checkpoint)
    atomic_json(root / 'training_complete.json', dict(status='TRAINING_COMPLETE',
        checkpoint_sha256=digest(checkpoint), achieved_epsilon=final_eps, delta=args.delta,
        accountant_steps=sum(int(s[2]) for s in engine.accountant.history),
        epochs=args.epochs, method=METHOD, official_test_evaluated=False))
    print('DP TRAINING COMPLETE', args.dataset, args.epsilon, final_eps, flush=True)


def evaluate(args):
    from scripts.verified_recovery.verified_core import make_datasets
    root = Path(args.output_root) / args.dataset / f'eps_{int(args.epsilon)}' / f'seed_{args.seed}'
    checkpoint = root / 'final.pt'
    completed = json.loads((root / 'training_complete.json').read_text(encoding='utf-8'))
    if digest(checkpoint) != completed['checkpoint_sha256']: raise RuntimeError('Checkpoint hash changed')
    out = root / 'official_test_classification.json'
    if out.exists(): raise FileExistsError('Official-test result already exists')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = payload['protocol']
    if cfg['dataset'] != args.dataset or cfg['target_epsilon'] != args.epsilon or payload['seed'] != args.seed:
        raise RuntimeError('Checkpoint identity mismatch')
    if payload['achieved_epsilon'] > args.epsilon + 0.05: raise RuntimeError('Unacceptable epsilon')
    _train, _val, test, meta = make_datasets(args.dataset, args.data_root, args.seed, download=False)
    if meta['split_index_sha256'] != payload['split_index_sha256']:
        raise RuntimeError('Dataset split hash mismatch')
    model = make_model().to(args.device)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.eval()
    loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=0)
    correct=total=0; loss_sum=0.
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(args.device); y=y.to(args.device)
            logits,_ = model(x)
            correct += int((logits.argmax(1)==y).sum().item()); total+=len(y)
            loss_sum += float(nn.functional.cross_entropy(logits,y,reduction='sum').item())
    if total != {'cifar10':10000,'svhn':26032}[args.dataset]: raise RuntimeError('Test size mismatch')
    atomic_json(out, dict(status='OFFICIAL_TEST_CLASSIFICATION_COMPLETE', method=METHOD,
        dataset=args.dataset, target_epsilon=args.epsilon, achieved_epsilon=payload['achieved_epsilon'],
        delta=payload['delta'], seed=args.seed, checkpoint_sha256=digest(checkpoint),
        correct_predictions=correct, evaluated_images=total, accuracy_pct=100*correct/total,
        cross_entropy=loss_sum/total, reconstruction_metrics=None,
        warning='Training-record DP only; not an inference-time feature privacy guarantee.'))
    print(out.read_text(encoding='utf-8'), flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode', choices=('preflight','train','evaluate'))
    p.add_argument('--dataset', required=True, choices=('cifar10','svhn'))
    p.add_argument('--epsilon', type=float, required=True, choices=TARGETS)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output-root', default='results_dp_sgd_integrated_v1')
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--batch-size', type=int, default=BATCH)
    p.add_argument('--physical-batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--max-grad-norm', type=float, default=CLIP)
    p.add_argument('--delta', type=float, default=DELTA)
    p.add_argument('--device', default='cuda:0')
    a=p.parse_args()
    if a.seed != SEED or a.epochs != EPOCHS or a.batch_size != BATCH or a.max_grad_norm != CLIP or a.delta != DELTA:
        p.error('Frozen protocol parameter changed')
    if a.lr <= 0: p.error('Invalid learning rate')
    if a.mode == 'preflight':
        from opacus.validators import ModuleValidator
        model=make_model()
        errors=ModuleValidator.validate(model, strict=False)
        if errors: raise RuntimeError(repr(errors))
        trainset, meta=load_train(a.dataset,a.data_root,a.seed)
        cfg=protocol(a.dataset,a.epsilon,a.data_root,a.output_root,a.seed,a.epochs,a.batch_size,a.lr,a.max_grad_norm,a.delta,a.physical_batch_size)
        if len(trainset) != cfg['train_count']: raise RuntimeError('Split mismatch')
        cfg['split_index_sha256']=meta['split_index_sha256']
        print(json.dumps(cfg, indent=2),flush=True)
    elif a.mode == 'train': train(a)
    else: evaluate(a)

if __name__=='__main__': main()
