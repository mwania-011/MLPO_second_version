"""Create a separate MLPO fine-tuning runner from the existing recovery runner.
Run at repository root. Never overwrites existing code or experiment artifacts.
"""
from pathlib import Path
import hashlib

src = Path('scripts/run_mlpo_stagec_recovery_v1.py')
dst = Path('scripts/run_mlpo_stabilized_finetuning_v1.py')
if not src.is_file():
    raise SystemExit(f'Missing source: {src}')
if dst.exists():
    raise SystemExit(f'Refusing to overwrite existing file: {dst}')
s = src.read_text(encoding='utf-8')
source_sha = hashlib.sha256(src.read_bytes()).hexdigest()

def swap(old, new):
    global s
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'Compatibility check failed: expected 1 match, got {n}: {old[:110]!r}')
    s = s.replace(old, new, 1)

swap('"""MLPO Stage-C-style recovery v1: isolated, validation-only training.',
     '"""MLPO stabilized fine-tuning v1: independent checkpoint-initialized experiment.')
swap('p.add_argument("--output-root", default="results_mlpo_stagec_recovery_v1")',
     'p.add_argument("--output-root", default="results_mlpo_stabilized_finetuning_v1")')
swap('p.add_argument("--encoder-lr", type=float, default=0.0001)',
     'p.add_argument("--encoder-lr", type=float, default=0.00001)')
swap('p.add_argument("--adapter-lr", type=float, default=0.001)',
     'p.add_argument("--adapter-lr", type=float, default=0.0003)')
swap('p.add_argument("--receiver-lr", type=float, default=0.001)',
     'p.add_argument("--receiver-lr", type=float, default=0.0003)')
swap('p.add_argument("--freeze-epochs", type=int, default=3)',
     'p.add_argument("--freeze-epochs", type=int, default=0)')
swap('    if not a.artifact_root:\n        p.error("Verified Stage A/B1 artifact-root is mandatory")',
     '''    if not a.init_checkpoint:
        p.error("Fine-tuning requires --init-checkpoint from the verified epoch-7 run")
    if a.artifact_root:
        p.error("Do not supply --artifact-root together with --init-checkpoint")
    import hashlib
    checkpoint_path = Path(a.init_checkpoint)
    if not checkpoint_path.is_file():
        p.error(f"Missing checkpoint: {checkpoint_path}")
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    expected = "a946e2028582044d86b674638af360d2563e5e549cc14433f68d5940e50419fa"
    if digest != expected:
        p.error(f"Checkpoint hash mismatch: {digest}")''')
swap('        if freeze_encoder:\n            model.net.encoder.eval()\n        else:\n            for module in model.net.encoder.modules():\n                if isinstance(module, nn.modules.batchnorm._BatchNorm):\n                    module.eval()',
     '''        # Keep BatchNorm running statistics fixed even when encoder weights are trainable.
        for module in model.net.encoder.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()''')
swap('"protocol": "stagec_style_recovery_v1_separate_optimization_budget",',
     '"protocol": "stabilized_finetuning_v1_independent_optimizer_from_verified_epoch7",')
swap('"note": "Separate AdamW staged optimization experiment; NOT the original matched-SGD baseline. No causal accuracy gains implied.",',
     '"note": "Independent fine-tuning from verified epoch-7 checkpoint; fresh AdamW optimizer and scheduler; BN statistics fixed; NOT matched-SGD baseline.",')
s = s.lstrip('\ufeff')
compile(s, str(dst), 'exec')
dst.write_text(s, encoding='utf-8')
print('CREATED:', dst)
print('SOURCE_SHA256:', source_sha)
print('NEW_SHA256:', hashlib.sha256(dst.read_bytes()).hexdigest())
print('Original training scripts and results were not changed.')
