import argparse,json,time,copy,random,hashlib
from contextlib import contextmanager
import numpy as np
from pathlib import Path
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from models.resnet_cifar import make_resnet18,encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.data import build_loaders
from training.common import seed_everything,resolve_device,save_json,atomic_torch_save,evaluate

class ProtectedModel(nn.Module):
    def __init__(self,encoder,adapter,operator,receiver): super().__init__(); self.encoder=encoder; self.adapter=adapter; self.operator=operator; self.receiver=receiver
    def forward(self,x,noise_generator=None):
        h=self.adapter(self.encoder(x))
        if getattr(self, 'adapter_bound', None) is not None:
            bound=float(self.adapter_bound)
            temperature=float(getattr(self, 'adapter_tanh_temperature', 1.0))
            if not (temperature > 0.0 and temperature < float('inf')):
                raise ValueError('adapter_tanh_temperature must be positive and finite')
            h=bound*torch.tanh(h/(bound*temperature))
        z=self.operator(h,generator=noise_generator)
        return self.receiver(z)

def load_encoder(path,device):
    ck=torch.load(path,map_location=device,weights_only=False); classifier=make_resnet18(); enc=encoder_from_classifier(classifier)
    state=ck.get('encoder_state',ck.get('model',ck))
    # Accept either the encoder-only export or a full Stage A classifier checkpoint.
    state={k:v for k,v in state.items() if not k.startswith('fc.')}
    missing,unexpected=enc.load_state_dict(state,strict=False)
    if unexpected or any(not k.startswith('fc.') for k in missing): raise RuntimeError(f'Encoder checkpoint mismatch; missing={missing}, unexpected={unexpected}')
    return enc

def configure_encoder_epoch(model, stage, epoch, freeze_epochs=0, encoder_bn_eval=True):
    """Set encoder gradients and BN mode independently at each epoch boundary."""
    if stage == 'C':
        train_encoder = epoch >= freeze_epochs
        for p in model.encoder.parameters():
            p.requires_grad_(train_encoder)
        if not train_encoder:
            model.encoder.eval()
        elif encoder_bn_eval:
            for module in model.encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return train_encoder
    if stage in ('B1', 'B2'):
        model.encoder.eval()
    return False


def module_gradient_norms(model):
    """Pre-clipping L2 norms by module; absent/frozen gradients contribute zero."""
    norms = {}
    for name in ('encoder', 'adapter', 'receiver'):
        gradients = [p.grad.detach().float() for p in getattr(model, name).parameters()
                     if p.grad is not None]
        norms[name] = float(torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g) for g in gradients])
        ).item()) if gradients else 0.0
    return norms


def clip_module_gradients(model, max_norm):
    """Clip each trainable module independently, leaving other modules untouched."""
    norms = {}
    for name in ('encoder', 'adapter', 'receiver'):
        params = [p for p in getattr(model, name).parameters() if p.grad is not None]
        if params:
            norms[name] = float(torch.nn.utils.clip_grad_norm_(
                params, max_norm=max_norm, error_if_nonfinite=True
            ).item())
        else:
            norms[name] = 0.0
    return norms


def clip_global_gradients(model, max_norm):
    """Apply the original single global norm bound across all trainable modules."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    return float(torch.nn.utils.clip_grad_norm_(
        params, max_norm=max_norm, error_if_nonfinite=True
    ).item())


@contextmanager
def isolated_diagnostic_rng(device):
    """Restore Python, NumPy, CPU and active CUDA RNG states after diagnostics."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def validation_release_diagnostics(model, loader, device, criterion, releases, seed):
    """Independent, seeded noisy releases; never changes the training objective."""
    if not isinstance(releases, int) or isinstance(releases, bool) or releases < 2:
        raise ValueError('validation_releases must be an integer >= 2')
    # DataLoader iterator creation can consume global torch RNG even with shuffle=False.
    # Forking also protects against future diagnostic operations using global RNG.
    with isolated_diagnostic_rng(device):
        result = evaluate(model, loader, device, criterion,
                          operator=model.operator, releases=releases, seed=seed)
    result.pop('modal_predictions')
    result.pop('majority_vote_accuracy')
    return result



def single_release_validation(model, loader, device, criterion):
    """Run the ordinary one-release validation without advancing training RNG streams.

    The protected operator samples noise when no generator is supplied. Validation
    must therefore be RNG-isolated so adding/changing validation batches cannot
    change the stochastic training trajectory of subsequent epochs.
    """
    with isolated_diagnostic_rng(device):
        model.eval()
        loss_sum = 0.0
        correct = 0
        count = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss_sum += float(criterion(logits, y)) * y.numel()
                correct += int((logits.argmax(1) == y).sum())
                count += y.numel()
        if count == 0:
            raise ValueError("Validation loader produced no examples")
        return {"val_loss": loss_sum / count, "val_accuracy": correct / count}



def _tensor_state_sha256(state):
    """Canonical SHA-256 over ordered tensor names, dtypes, shapes and bytes."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not torch.is_tensor(value):
            continue
        tensor = value.detach().to(device='cpu').contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit_encoder_artifact(path, encoder):
    """Read-only audit: compare the selected Stage A source tensors to loaded encoder."""
    artifact = torch.load(path, map_location='cpu', weights_only=False)
    source = artifact.get('encoder_state', artifact.get('model', artifact))
    source = {k: v for k, v in source.items() if not k.startswith('fc.')}
    source_hash = _tensor_state_sha256(source)
    loaded_hash = _tensor_state_sha256(encoder.state_dict())
    return {
        'path': str(path),
        'file_sha256': _file_sha256(path),
        'source_encoder_tensor_sha256': source_hash,
        'loaded_encoder_tensor_sha256': loaded_hash,
        'source_matches_loaded_encoder': source_hash == loaded_hash,
        'checkpoint_seed': artifact.get('seed', artifact.get('config', {}).get('seed') if isinstance(artifact.get('config', {}), dict) else None),
        'checkpoint_best_epoch': artifact.get('epoch', artifact.get('best_epoch')),
        'checkpoint_keys': sorted(str(k) for k in artifact.keys()),
    }


def audit_initialization_bundle(path, bundle, adapter, receiver, seed, matrix_seed):
    """Read-only audit of the exact B1 initialization bundle consumed by Stage C."""
    adapter_source_hash = _tensor_state_sha256(bundle['adapter'])
    receiver_source_hash = _tensor_state_sha256(bundle['receiver'])
    adapter_loaded_hash = _tensor_state_sha256(adapter.state_dict())
    receiver_loaded_hash = _tensor_state_sha256(receiver.state_dict())
    return {
        'path': str(path),
        'file_sha256': _file_sha256(path),
        'adapter_source_tensor_sha256': adapter_source_hash,
        'adapter_loaded_tensor_sha256': adapter_loaded_hash,
        'adapter_source_matches_loaded': adapter_source_hash == adapter_loaded_hash,
        'receiver_source_tensor_sha256': receiver_source_hash,
        'receiver_loaded_tensor_sha256': receiver_loaded_hash,
        'receiver_source_matches_loaded': receiver_source_hash == receiver_loaded_hash,
        'bundle_seed': bundle.get('seed'),
        'configured_seed': seed,
        'seed_matches': bundle.get('seed') == seed,
        'bundle_matrix_seed': bundle.get('matrix_seed'),
        'configured_matrix_seed': matrix_seed,
        'matrix_seed_matches': bundle.get('matrix_seed') == matrix_seed,
        'bundle_keys': sorted(str(k) for k in bundle.keys()),
        'bundle_has_initialization_only_schema': set(bundle.keys()) == {'adapter', 'receiver', 'matrix_seed', 'seed'},
    }


def snapshot_module_parameters(model):
    """Snapshot trainable tensors and module norms without touching gradients or RNG."""
    result = {}
    for name in ('encoder', 'adapter', 'receiver'):
        parameters = list(getattr(model, name).parameters())
        norms = [torch.linalg.vector_norm(p.detach().float()) for p in parameters]
        parameter_norm = float(torch.linalg.vector_norm(torch.stack(norms)).item()) if norms else 0.0
        result[name] = {
            'trainable_values': [(p, p.detach().clone()) for p in parameters if p.requires_grad],
            'parameter_l2_before_update': parameter_norm,
        }
    return result


def module_parameter_update_stats(model, before):
    """L2 parameter-update norm, full-module parameter norm, and relative update."""
    result = {}
    for name in ('encoder', 'adapter', 'receiver'):
        deltas = [
            (parameter.detach().float() - old_value.float()).reshape(-1)
            for parameter, old_value in before[name]['trainable_values']
        ]
        update_norm = (
            float(torch.linalg.vector_norm(torch.cat(deltas)).item())
            if deltas and sum(t.numel() for t in deltas) else 0.0
        )
        parameter_norm = before[name]['parameter_l2_before_update']
        result[name] = {
            'update_l2': update_norm,
            'parameter_l2_before_update': parameter_norm,
            'update_to_parameter_ratio': update_norm / max(parameter_norm, 1e-30),
        }
    return result


def _distribution_stats(value):
    value = value.detach().float()
    flat = value.reshape(-1)
    if flat.numel() == 0:
        return {'numel': 0}
    return {
        'numel': int(flat.numel()),
        'mean': float(flat.mean().item()),
        'std': float(flat.std(unbiased=False).item()),
        'rms': float(torch.sqrt(torch.mean(flat * flat)).item()),
        'min': float(flat.min().item()),
        'max': float(flat.max().item()),
        'abs_q01': float(torch.quantile(flat.abs(), 0.01).item()),
        'abs_median': float(torch.quantile(flat.abs(), 0.5).item()),
        'abs_q99': float(torch.quantile(flat.abs(), 0.99).item()),
        'finite_fraction': float(torch.isfinite(flat).float().mean().item()),
    }


def representation_diagnostics(model, inputs, seed, reference=None):
    """One fixed probe batch; explicit local noise RNG and global RNG/mode restoration."""
    modes = [(module, module.training) for module in model.modules()]
    with isolated_diagnostic_rng(inputs.device):
        try:
            model.eval()
            with torch.no_grad():
                features = model.encoder(inputs)
                raw_adapter = model.adapter(features)
                bound = getattr(model, 'adapter_bound', None)
                temperature = float(getattr(model, 'adapter_tanh_temperature', 1.0))
                if not (temperature > 0.0 and temperature < float('inf')):
                    raise ValueError('adapter_tanh_temperature must be positive and finite')
                if bound is None:
                    protected = raw_adapter
                    tanh_values = None
                    saturation_fraction = None
                    tanh_derivative_stats = None
                else:
                    normalized_pre_tanh = raw_adapter / (float(bound) * temperature)
                    tanh_values = torch.tanh(normalized_pre_tanh)
                    protected = float(bound) * tanh_values
                    # d[bound*tanh(raw/(bound*T))]/d(raw) = sech^2(raw/(bound*T))/T.
                    local_derivative = (1.0 - tanh_values.square()) / temperature
                    saturation_fraction = float((tanh_values.abs() >= 0.95).float().mean().item())
                    tanh_derivative_stats = {
                        'mean': float(local_derivative.mean().item()),
                        'median': float(torch.quantile(local_derivative.reshape(-1), 0.5).item()),
                        'q01': float(torch.quantile(local_derivative.reshape(-1), 0.01).item()),
                        'q99': float(torch.quantile(local_derivative.reshape(-1), 0.99).item()),
                        'fraction_le_0_1': float((local_derivative <= 0.1).float().mean().item()),
                    }
                local_generator = torch.Generator(device='cpu').manual_seed(int(seed))
                channel = model.operator(protected, generator=local_generator)
                logits = model.receiver(channel)
                stats = {
                    'encoder_features': _distribution_stats(features),
                    'adapter_pre_tanh': _distribution_stats(raw_adapter),
                    'protected_representation': _distribution_stats(protected),
                    'mlpo_output': _distribution_stats(channel),
                    'logits': _distribution_stats(logits),
                    'adapter_tanh_saturation_fraction_abs_ge_0_95': saturation_fraction,
                    'adapter_bound': bound,
                    'adapter_tanh_temperature': temperature,
                    'adapter_tanh_local_derivative': tanh_derivative_stats,
                }
                if tanh_values is not None:
                    stats['adapter_tanh_output'] = _distribution_stats(tanh_values)
                    stats['adapter_normalized_pre_tanh'] = _distribution_stats(
                        raw_adapter / (float(bound) * temperature)
                    )
                if reference is not None:
                    current_features = features.float().reshape(-1)
                    initial_features = reference['encoder_features'].to(
                        device=current_features.device, dtype=torch.float32
                    ).reshape(-1)
                    current_protected = protected.float().reshape(-1)
                    initial_protected = reference['protected_representation'].to(
                        device=current_protected.device, dtype=torch.float32
                    ).reshape(-1)
                    def drift(current, initial):
                        delta_norm = torch.linalg.vector_norm(current - initial)
                        initial_norm = torch.linalg.vector_norm(initial)
                        current_norm = torch.linalg.vector_norm(current)
                        denominator = initial_norm.clamp_min(1e-30)
                        return {
                            'relative_l2': float((delta_norm / denominator).item()),
                            'delta_l2': float(delta_norm.item()),
                            'initial_l2_denominator': float(initial_norm.item()),
                            'current_l2': float(current_norm.item()),
                            'initial_rms': float(torch.sqrt(torch.mean(initial.square())).item()),
                            'current_rms': float(torch.sqrt(torch.mean(current.square())).item()),
                            'delta_rms': float(torch.sqrt(torch.mean((current - initial).square())).item()),
                            'cosine_similarity': float(torch.nn.functional.cosine_similarity(
                                current.unsqueeze(0), initial.unsqueeze(0), dim=1
                            ).item()),
                            'relative_l2_denominator_sensitive': bool(initial_norm.item() < 1e-6),
                            'comparison_scope': 'same fixed probe inputs; protected representation is measured before stochastic MLPO release',
                        }
                    stats['encoder_feature_drift_from_initial'] = drift(current_features, initial_features)
                    stats['protected_representation_drift_from_initial'] = drift(current_protected, initial_protected)
                snapshot = {
                    'encoder_features': features.detach().cpu().clone(),
                    'protected_representation': protected.detach().cpu().clone(),
                }
                return stats, snapshot
        finally:
            for module, was_training in modes:
                module.training = was_training


def _get_fixed_probe_batch(loader, device):
    with isolated_diagnostic_rng(device):
        batch = next(iter(loader))
        return batch[0][:min(32, batch[0].shape[0])].to(device).detach()

def run(cfg):
    seed=cfg['seed']; seed_everything(seed); device=resolve_device(cfg.get('device','cuda')); stage=cfg['stage']
    out=Path(cfg['output_dir'])/f'seed_{seed}'/f'stage_{stage.lower()}'; out.mkdir(parents=True,exist_ok=True)
    # A fresh run must not silently replace an earlier experiment's checkpoints/history.
    if not cfg.get('resume') and any((out / name).exists() for name in ('best.pt', 'last.pt', 'history.json', 'summary.json')):
        raise FileExistsError(
            f'Existing Stage {stage} results in {out}. Archive/rename the output directory '
            'before starting a new run; use resume only to continue a compatible run.'
        )
    tr,va,te=build_loaders(cfg['data_root'],seed,cfg['batch_size'],cfg.get('num_workers',4),cfg.get('val_fraction',.1),Path(cfg['output_dir'])/f'seed_{seed}'/'splits')
    enc=load_encoder(cfg['stage_a_checkpoint'],device)
    initialization_audit={'stage_a_encoder':audit_encoder_artifact(cfg['stage_a_checkpoint'],enc)}
    adapter=RepresentationAdapter().to(device); receiver=Receiver(hidden=cfg.get('receiver_hidden',512)).to(device); op=MLPOOperator(cfg.get('matrix_seed',71017)).to(device)
    if stage=='B2':
        torch.manual_seed(cfg.get('adapter_seed',82017)); adapter=RepresentationAdapter().to(device)
    init_path=Path(cfg['output_dir'])/f'seed_{seed}'/'stage_b1_initialization.pt'
    if stage=='B1':
        bundle={'adapter':copy.deepcopy(adapter.state_dict()),'receiver':copy.deepcopy(receiver.state_dict()),'matrix_seed':cfg.get('matrix_seed',71017),'seed':seed}
        atomic_torch_save(bundle,init_path)
    elif stage=='B2' and cfg.get('fixed_adapter_checkpoint'):
        b=torch.load(cfg['fixed_adapter_checkpoint'],map_location=device,weights_only=False); adapter.load_state_dict(b['adapter'])
    elif stage=='C':
        init=cfg.get('initialization_bundle')
        if init and Path(init).exists():
            b=torch.load(init,map_location=device,weights_only=False); adapter.load_state_dict(b['adapter']); receiver.load_state_dict(b['receiver'])
            initialization_audit['b1_initialization_bundle']=audit_initialization_bundle(
                init,b,adapter,receiver,seed,cfg.get('matrix_seed',71017)
            )
        else: raise FileNotFoundError('Stage C requires Stage B1 initialization bundle for matched initial adapter/receiver weights.')
    model=ProtectedModel(enc,adapter,op,receiver).to(device)
    model.adapter_bound=cfg.get('adapter_bound',None); model.adapter_tanh_temperature=cfg.get('adapter_tanh_temperature',1.0)
    probe_x=_get_fixed_probe_batch(va,device)
    initial_representation_stats,initial_representation_snapshot=representation_diagnostics(
        model,probe_x,seed=seed+700001
    )
    save_json(out/'initialization_audit.json',initialization_audit)
    save_json(out/'representation_initial.json',initial_representation_stats)
    for p in model.encoder.parameters(): p.requires_grad=(stage=='C')
    for p in model.adapter.parameters(): p.requires_grad=(stage!='B2')
    if stage in ('B1','B2'):
        model.encoder.eval()
        for m in model.encoder.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm): m.eval()
    groups=[]
    if stage=='C': groups=[{'params':model.encoder.parameters(),'lr':cfg.get('encoder_lr',cfg['lr'])},{'params':model.adapter.parameters(),'lr':cfg.get('adapter_lr',cfg['lr'])},{'params':model.receiver.parameters(),'lr':cfg.get('receiver_lr',cfg['lr'])}]
    else:
        params=list(model.receiver.parameters())+(list(model.adapter.parameters()) if stage=='B1' else [])
        groups=[{'params':[p for p in params if p.requires_grad],'lr':cfg['lr']}]
    opt=AdamW(groups,weight_decay=cfg.get('weight_decay',5e-4)); sched=CosineAnnealingLR(opt,T_max=cfg['epochs']); criterion=nn.CrossEntropyLoss(); scaler=torch.amp.GradScaler('cuda',enabled=bool(cfg.get('amp',True) and device.type=='cuda'))
    best=0.; history=[]; start=0
    if cfg.get('resume'):
        ck=torch.load(cfg['resume'],map_location=device,weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); best=ck['best_val_acc']; history=ck.get('history',[]); start=ck['epoch']+1
    for epoch in range(start,cfg['epochs']):
        tic=time.time(); model.train()
        train_encoder=configure_encoder_epoch(model,stage,epoch,int(cfg.get('encoder_freeze_epochs',0)),cfg.get('encoder_bn_eval',True))
        loss_sum=0.; correct=0; count=0; grad_norm=0.
        grad_norm_sum=0.; grad_norm_max=0.; grad_batches=0; clipped_batches=0
        module_names=('encoder','adapter','receiver')
        module_grad_sums={name:0.0 for name in module_names}
        module_grad_max={name:0.0 for name in module_names}
        module_grad_last={name:0.0 for name in module_names}
        module_clipped_batches={name:0 for name in module_names}
        module_update_sums={name:0.0 for name in module_names}
        module_update_max={name:0.0 for name in module_names}
        module_update_last={name:{'update_l2':0.0,'parameter_l2_before_update':0.0,'update_to_parameter_ratio':0.0} for name in module_names}
        module_ratio_sums={name:0.0 for name in module_names}
        module_ratio_max={name:0.0 for name in module_names}
        effective_clip_scale_sum=0.0
        effective_clip_scale_min=1.0
        effective_clip_scale_max=1.0
        gradient_clip_norm=cfg.get('gradient_clip_norm', None)
        if gradient_clip_norm is not None:
            gradient_clip_norm=float(gradient_clip_norm)
            if not (0 < gradient_clip_norm < float('inf')):
                raise ValueError('gradient_clip_norm must be positive and finite')
        for x,y in tr:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()): logits=model(x); loss=criterion(logits,y)
            if not torch.isfinite(loss).all().item():
                raise FloatingPointError(f'Nonfinite loss: stage={stage}, epoch={epoch+1}, batch={grad_batches+1}')
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            for g in grads:
                if not torch.isfinite(g).all().item():
                    raise FloatingPointError(f'Nonfinite gradient: stage={stage}, epoch={epoch+1}, batch={grad_batches+1}')
            if grads:
                grad_norm=float(torch.linalg.vector_norm(
                    torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads])
                ).item())
                if not (grad_norm < float('inf')):
                    raise FloatingPointError(f'Nonfinite gradient norm: stage={stage}, epoch={epoch+1}, batch={grad_batches+1}')
                grad_norm_sum+=grad_norm
                grad_norm_max=max(grad_norm_max,grad_norm)
                grad_batches+=1
            module_grad_last=module_gradient_norms(model)
            for name, norm in module_grad_last.items():
                module_grad_sums[name]+=norm
                module_grad_max[name]=max(module_grad_max[name],norm)
                if gradient_clip_norm is not None:
                    module_clipped_batches[name]+=int(norm>gradient_clip_norm)
            if gradient_clip_norm is not None:
                clipped_batches += int(grad_norm > gradient_clip_norm)
                clip_pre_norm=clip_global_gradients(model, gradient_clip_norm)
                effective_scale=min(1.0,gradient_clip_norm/(clip_pre_norm+1e-6))
                effective_clip_scale_sum+=effective_scale
                effective_clip_scale_min=min(effective_clip_scale_min,effective_scale)
                effective_clip_scale_max=max(effective_clip_scale_max,effective_scale)
            before_update=snapshot_module_parameters(model)
            scaler.step(opt); scaler.update()
            update_stats=module_parameter_update_stats(model,before_update)
            for name, values in update_stats.items():
                module_update_last[name]=values
                module_update_sums[name]+=values['update_l2']
                module_update_max[name]=max(module_update_max[name],values['update_l2'])
                module_ratio_sums[name]+=values['update_to_parameter_ratio']
                module_ratio_max[name]=max(module_ratio_max[name],values['update_to_parameter_ratio'])
            loss_sum+=loss.detach().item()*y.numel()
            correct+=int((logits.argmax(1)==y).sum())
            count+=y.numel()
        validation_metrics = single_release_validation(model, va, device, criterion)
        vl = validation_metrics['val_loss']
        vc = validation_metrics['val_accuracy']
        vn = 1
        validation_releases=cfg.get('validation_releases', 5)
        validation_diagnostics=None
        if validation_releases is not None and validation_releases != 0:
            validation_diagnostics=validation_release_diagnostics(
                model, va, device, criterion, validation_releases,
                seed=seed+100000+epoch*1009
            )
        module_gradient_stats={
            name:{
                'mean':module_grad_sums[name]/max(grad_batches,1),
                'max':module_grad_max[name],
                'last_batch':module_grad_last[name],
                'batches_above_global_threshold':module_clipped_batches[name],
                'fraction_above_global_threshold':module_clipped_batches[name]/max(grad_batches,1),
            } for name in module_names
        }
        module_update_stats={
            name:{
                'mean_update_l2':module_update_sums[name]/max(grad_batches,1),
                'max_update_l2':module_update_max[name],
                'last_batch':module_update_last[name],
                'mean_update_to_parameter_ratio':module_ratio_sums[name]/max(grad_batches,1),
                'max_update_to_parameter_ratio':module_ratio_max[name],
            } for name in module_names
        }
        representation_stats,_=representation_diagnostics(
            model,probe_x,seed=seed+700001,reference=initial_representation_snapshot
        )
        sched.step(); row={'epoch':epoch+1,'train_loss':loss_sum/count,'train_accuracy':correct/count,'val_loss':vl/vn,'val_accuracy':vc/vn,'lr':[g['lr'] for g in opt.param_groups],'gradient_norm_last_batch':grad_norm,'gradient_norm_mean':grad_norm_sum/max(grad_batches,1),'gradient_norm_max':grad_norm_max,'gradient_clip_norm':gradient_clip_norm,'gradient_clip_scope':'global','module_gradient_norms_preclip':module_gradient_stats,'module_parameter_updates':module_update_stats,'effective_global_clip_scale':{'mean':effective_clip_scale_sum/max(grad_batches,1),'min':effective_clip_scale_min,'max':effective_clip_scale_max} if gradient_clip_norm is not None else None,'gradient_clipped_batches':clipped_batches,'gradient_clip_fraction':clipped_batches/max(grad_batches,1),'validation_multi_release':validation_diagnostics,'representation_diagnostics':representation_stats,'encoder_trainable_this_epoch':train_encoder,'encoder_bn_eval':bool(cfg.get('encoder_bn_eval',True)) if stage=='C' else True,'epoch_seconds':time.time()-tic}; history.append(row); print(row,flush=True)
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'epoch':epoch,'best_val_acc':max(best,row['val_accuracy']),'history':history,'config':cfg}
        atomic_torch_save(ck,out/'last.pt')
        if row['val_accuracy']>best: best=row['val_accuracy']; ck['best_val_acc']=best; atomic_torch_save(ck,out/'best.pt')
        save_json(out/'history.json',history)
    bestck=torch.load(out/'best.pt',map_location=device,weights_only=False); model.load_state_dict(bestck['model']); model.eval()
    res=evaluate(model,te,device,criterion,operator=op,releases=10,seed=seed+5000)
    preds=res.pop('modal_predictions'); res['majority_vote_accuracy']=float((preds.cpu()==torch.cat([y for _,y in te],dim=0)).float().mean())
    val_accuracies=[float(row['val_accuracy']) for row in history]
    largest_decline={'accuracy_points':0.0,'from_epoch':None,'to_epoch':None}
    for previous,current in zip(history,history[1:]):
        decline=float(previous['val_accuracy'])-float(current['val_accuracy'])
        if decline>largest_decline['accuracy_points']:
            largest_decline={'accuracy_points':decline,'from_epoch':int(previous['epoch']),'to_epoch':int(current['epoch'])}
    saturation_values=[
        float(row['representation_diagnostics']['adapter_tanh_saturation_fraction_abs_ge_0_95'])
        for row in history
        if row.get('representation_diagnostics',{}).get('adapter_tanh_saturation_fraction_abs_ge_0_95') is not None
    ]
    clip_values=[float(row['gradient_clip_fraction']) for row in history]
    effective_scales=[
        float(row['effective_global_clip_scale']['mean'])
        for row in history if row.get('effective_global_clip_scale') is not None
    ]
    bundle_audit=initialization_audit.get('b1_initialization_bundle',{})
    diagnostic_summary={
        'epochs_completed':len(history),
        'best_validation_accuracy':float(best),
        'best_epoch':int(bestck['epoch']+1),
        'final_validation_accuracy':val_accuracies[-1] if val_accuracies else None,
        'final_five_epoch_mean_validation_accuracy':float(np.mean(val_accuracies[-5:])) if val_accuracies else None,
        'largest_epoch_to_epoch_decline':largest_decline,
        'final_adapter_tanh_saturation_fraction_abs_ge_0_95':saturation_values[-1] if saturation_values else None,
        'mean_adapter_tanh_saturation_fraction_abs_ge_0_95':float(np.mean(saturation_values)) if saturation_values else None,
        'final_global_gradient_clip_fraction':clip_values[-1] if clip_values else None,
        'mean_global_gradient_clip_fraction':float(np.mean(clip_values)) if clip_values else None,
        'final_mean_effective_global_clip_scale':effective_scales[-1] if effective_scales else None,
        'mean_effective_global_clip_scale':float(np.mean(effective_scales)) if effective_scales else None,
        'stage_a_source_matches_loaded_encoder':initialization_audit.get('stage_a_encoder',{}).get('source_matches_loaded_encoder'),
        'b1_adapter_source_matches_loaded':bundle_audit.get('adapter_source_matches_loaded'),
        'b1_receiver_source_matches_loaded':bundle_audit.get('receiver_source_matches_loaded'),
        'b1_seed_matches':bundle_audit.get('seed_matches'),
        'b1_matrix_seed_matches':bundle_audit.get('matrix_seed_matches'),
        'configured_seed':seed,
        'adapter_tanh_temperature':cfg.get('adapter_tanh_temperature',1.0),
        'adapter_bound':cfg.get('adapter_bound',None),
    }
    report={'stage':stage,'seed':seed,'best_epoch':int(bestck['epoch']+1),'best_validation_accuracy':best,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'test':res,'history':history,'initialization_audit':initialization_audit,'initial_representation_diagnostics':initial_representation_stats,'diagnostic_summary':diagnostic_summary}
    save_json(out/'summary.json',report); return report
def load_experiment_config(config_path):
    """Load a full config or a small overlay with a relative base_config path."""
    config_path=Path(config_path).resolve()
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    base=cfg.pop('base_config',None)
    if base is not None:
        base_path=Path(base)
        if not base_path.is_absolute():
            base_path=(config_path.parent/base_path).resolve()
        if not base_path.exists():
            raise FileNotFoundError(
                f'Overlay base_config not found: {base_path}. Copy the exact corrected baseline config there first.'
            )
        base_cfg=json.loads(base_path.read_text(encoding='utf-8'))
        base_cfg.update(cfg)
        cfg=base_cfg
    return cfg

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--set',nargs='*',default=[]); a=p.parse_args(); cfg=load_experiment_config(a.config)
    for item in a.set:
        k,v=item.split('=',1); cfg[k]=json.loads(v)
    run(cfg)
