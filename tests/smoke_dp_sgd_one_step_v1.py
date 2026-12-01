"""One real private logical optimizer step, no checkpoint writes, no official test access."""
import json, math, os, sys
import torch
from torch import nn
from torch.utils.data import DataLoader
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from opacus.utils.batch_memory_manager import BatchMemoryManager
from scripts.dp_sgd_integrated_v1 import make_model, load_train, protocol, seed_all


def main():
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG before launching Python')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable')
    seed_all(20261017)
    data_root = r'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data'
    dataset, target = 'cifar10', 2.0
    trainset, meta = load_train(dataset, data_root, 20261017)
    cfg = protocol(dataset, target, data_root, 'results_dp_sgd_integrated_v1',
                   20261017, 50, 128, 0.01, 1.0, 1e-5, 16)
    if len(trainset) != 45000 or meta['split_index_sha256'] != '5948d697f8c118c3f6bb66eb5fb289d9613dc387e17beb177d09cf8d8258166c':
        raise RuntimeError('Dataset identity/split mismatch')
    device = torch.device('cuda:0')
    model = make_model().to(device)
    ModuleValidator.validate(model, strict=True)
    base_loader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    engine = PrivacyEngine(accountant='prv', secure_mode=False)
    model, optimizer, loader = engine.make_private(
        module=model, optimizer=optimizer, data_loader=base_loader,
        noise_multiplier=cfg['noise_multiplier'], max_grad_norm=1.0, poisson_sampling=True)
    rate = 1 / len(loader)
    if abs(rate - cfg['sample_rate']) > 1e-12:
        raise RuntimeError(f'Sampling-rate mismatch: {rate} vs {cfg["sample_rate"]}')
    model.train()
    before = {k: v.detach().clone() for k, v in model._module.named_parameters()}
    physical_batches = 0
    observed = 0
    max_physical = 0
    logical_steps = 0
    finite_losses = True
    with BatchMemoryManager(data_loader=loader, max_physical_batch_size=16, optimizer=optimizer) as safe_loader:
        for x, y in safe_loader:
            physical_batches += 1
            max_physical = max(max_physical, len(y))
            observed += len(y)
            if len(y) > 16:
                raise RuntimeError('Physical batch exceeds limit')
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            # Opacus compatibility: disable in-place ReLU.
            for layer in model.modules():
                if isinstance(layer, torch.nn.ReLU):
                    layer.inplace = False

            # Opacus compatibility: avoid in-place residual additions.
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
                    layer.forward = (
                        safe_basicblock_forward.__get__(
                            layer, type(layer)
                        )
                    )

            logits, _ = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            if not any(hasattr(p, 'grad_sample') and p.grad_sample is not None for p in model.parameters()):
                raise RuntimeError('No per-sample gradients observed')
            optimizer.step()
            if not getattr(optimizer, '_is_last_step_skipped', False):
                logical_steps += 1
                break
    if logical_steps != 1:
        raise RuntimeError(f'Expected exactly one logical optimizer step, got {logical_steps}')
    if not engine.accountant.history or sum(int(t[2]) for t in engine.accountant.history) != 1:
        raise RuntimeError('Privacy accountant did not advance exactly one step')
    changed = sum(not torch.equal(p.detach(), before[name]) for name, p in model._module.named_parameters())
    if changed == 0:
        raise RuntimeError('Model parameters did not update')
    epsilon = float(engine.get_epsilon(1e-5))
    if not math.isfinite(epsilon) or epsilon <= 0 or epsilon > target:
        raise RuntimeError(f'Unexpected one-step epsilon: {epsilon}')
    print(json.dumps({
        'status': 'ONE_LOGICAL_DP_STEP_PASS', 'dataset': dataset, 'target_epsilon_full_run': target,
        'one_step_epsilon': epsilon, 'delta': 1e-5,
        'noise_multiplier': cfg['noise_multiplier'], 'sample_rate': rate,
        'physical_batches': physical_batches, 'max_physical_batch_observed': max_physical,
        'sampled_images': observed, 'logical_optimizer_steps': logical_steps,
        'accountant_steps': sum(int(t[2]) for t in engine.accountant.history),
        'parameters_changed': changed, 'device': str(device),
        'checkpoint_written': False, 'official_test_access': False,
        'note': 'Opacus DPOptimizer adds calibrated noise; stochastic noise realization not independently audited.'
    }, indent=2))


if __name__ == '__main__':
    main()
