"""Create an isolated, auditable MLPO optimization experiment from the local matched-v2 script.
Run from the MLPO-v5-GitHub repository root. Does not modify original source or artifacts.
"""
from pathlib import Path
import hashlib

source = Path('scripts/run_matched_five_methods_v2.py')
target = Path('scripts/run_mlpo_stagec_recovery_v1.py')
if not source.is_file():
    raise SystemExit(f'Missing source: {source}')
if target.exists():
    raise SystemExit(f'Refusing to overwrite {target}')
s = source.read_text(encoding='utf-8')
original_hash = hashlib.sha256(s.encode()).hexdigest()

def replace_once(old, new):
    global s
    count = s.count(old)
    if count != 1:
        raise SystemExit(f'Source compatibility check failed: expected one occurrence, got {count}: {old[:100]!r}')
    s = s.replace(old, new, 1)

replace_once('"""MLPO matched five-method v2: validation-only, crash-safe, resumable training.', '"""MLPO Stage-C-style recovery v1: isolated, validation-only training.')
replace_once('p.add_argument("--output-root", default="results_matched_table_i_classification_v2")', 'p.add_argument("--output-root", default="results_mlpo_stagec_recovery_v1")')
replace_once('p.add_argument("--lr", type=float, default=0.01)', '''p.add_argument("--lr", type=float, default=0.01, help="Legacy argument retained for config compatibility")
    p.add_argument("--encoder-lr", type=float, default=0.0001)
    p.add_argument("--adapter-lr", type=float, default=0.001)
    p.add_argument("--receiver-lr", type=float, default=0.001)
    p.add_argument("--freeze-epochs", type=int, default=3)
    p.add_argument("--gradient-clip-norm", type=float, default=5.0)''')
replace_once('if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0 or a.workers != 0:', 'if a.epochs < 1 or a.batch_size < 1 or a.lr <= 0 or a.workers != 0 or a.freeze_epochs < 0 or any(v <= 0 for v in (a.encoder_lr, a.adapter_lr, a.receiver_lr, a.gradient_clip_norm)):')
replace_once('    return a\n\n\n\ndef same_json', '''    if a.method != "mlpo" or a.dataset != "cifar10":
        p.error("Recovery experiment is restricted to CIFAR-10 MLPO")
    if not a.artifact_root:
        p.error("Verified Stage A/B1 artifact-root is mandatory")
    return a



def same_json''')
replace_once('    optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4)\n    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)', '''    optimizer = torch.optim.AdamW([
        {"params": model.net.encoder.parameters(), "lr": a.encoder_lr, "name": "encoder"},
        {"params": model.net.adapter.parameters(), "lr": a.adapter_lr, "name": "adapter"},
        {"params": model.net.receiver.parameters(), "lr": a.receiver_lr, "name": "receiver"},
    ], weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)''')
replace_once('        model.train()\n        train_loss = 0.0', '''        model.train()
        freeze_encoder = epoch <= a.freeze_epochs
        for p in model.net.encoder.parameters():
            p.requires_grad_(not freeze_encoder)
        if freeze_encoder:
            model.net.encoder.eval()
        else:
            for module in model.net.encoder.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        train_loss = 0.0''')
replace_once('        train_count = 0\n        for x, y in train:', '''        train_count = 0
        grad_sum = {name: 0.0 for name in ("encoder", "adapter", "receiver")}
        grad_batches = 0
        clipped_batches = 0
        for x, y in train:''')
replace_once('            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)\n            optimizer.step()', '''            for name in grad_sum:
                params = getattr(model.net, name).parameters()
                squared = sum(float(p.grad.detach().float().square().sum().item())
                              for p in params if p.grad is not None)
                grad_sum[name] += squared ** 0.5
            total_norm = nn.utils.clip_grad_norm_(model.parameters(), a.gradient_clip_norm, error_if_nonfinite=True)
            clipped_batches += int(float(total_norm) > a.gradient_clip_norm)
            grad_batches += 1
            optimizer.step()''')
replace_once('        record = {"epoch": epoch, "train_loss": train_loss / train_count,\n                  "validation": validation, "elapsed_seconds": time.perf_counter() - started}', '''        record = {"epoch": epoch, "train_loss": train_loss / train_count,
                   "validation": validation, "elapsed_seconds": time.perf_counter() - started,
                   "encoder_frozen": freeze_encoder,
                   "module_grad_norm_mean": {k: v / max(1, grad_batches) for k, v in grad_sum.items()},
                   "gradient_clipped_fraction": clipped_batches / max(1, grad_batches),
                   "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}''')
replace_once('            "protocol": "validation_only_epoch_boundary_resume_v2",', '            "protocol": "stagec_style_recovery_v1_separate_optimization_budget",')
replace_once('            "note": "MLPO and baselines may have different architectures and initialization histories; do not infer causal accuracy gains.",', '            "note": "Separate AdamW staged optimization experiment; NOT the original matched-SGD baseline. No causal accuracy gains implied.",')
replace_once('    report = {\n        "status":', '    report = {\n        "source_sha256": "' + original_hash + '",\n        "status":')
# Preserve resume determinism: original latest.pt saves RNG, optimizer, scheduler and history.
target.write_text(s, encoding='utf-8')
compile(s, str(target), 'exec')
print('CREATED', target)
print('ORIGINAL_SOURCE_SHA256', original_hash)
print('NEW_SCRIPT_SHA256', hashlib.sha256(target.read_bytes()).hexdigest())
print('Original source and results were not modified.')
