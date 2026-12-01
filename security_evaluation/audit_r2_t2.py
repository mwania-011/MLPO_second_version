"""Read-only frozen R2 / T2 provenance audit. PASS requires checked local artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import torch
from models.mlpo_operator import MLPOOperator
from mlpo_v5.checkpoint_utility import v4_receiver_input
from mlpo_v5.keyed_release import sample_v4_noise, session_from_hidden_state
from security_evaluation.observation_export_r2 import (
    ADAPTER_TRANSFORM, OPERATOR_SPEC, adapter_transform, release_triplet,
    validate_channel_consistency,
)
from security_evaluation.reconstruction_r2 import CHANNELS
from training.data import MEAN, STD

EXPECTED_BUNDLE_SHA256 = '6ea7f6ce19512d96d2b7013f0eb132892f65648d390769373dedae9e737f0a62'
EXPECTED_CHECKPOINT_SHA256 = '8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74'

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def verify_bundle_report(bundle: dict, report: dict, checkpoint_hash: str) -> dict:
    """Pure artifact-contract checks; does not mutate tensors or open files."""
    provenance = bundle['provenance']
    if bundle.get('schema') != 'mlpo-reconstruction-r2-observation-bundle-v1':
        raise AssertionError('R2 bundle schema mismatch')
    if report.get('schema') != 'mlpo-v5-authorized-utility-t2-v1':
        raise AssertionError('T2 report schema mismatch')
    if report.get('status') != 'PASS' or report.get('test_images') != 10000:
        raise AssertionError('T2 report did not pass full 10,000-image test')
    for key in ('checkpoint_sha256_before', 'checkpoint_sha256_after'):
        if str(report.get(key, '')).lower() != checkpoint_hash:
            raise AssertionError(f'T2 {key} mismatch')
    if str(provenance.get('protected_checkpoint_sha256', '')).lower() != checkpoint_hash:
        raise AssertionError('R2 protected checkpoint provenance mismatch')
    if provenance.get('adapter_transform') != ADAPTER_TRANSFORM or report.get('adapter_transform') != ADAPTER_TRANSFORM:
        raise AssertionError('T2 transform metadata mismatch')
    if provenance.get('operator') != OPERATOR_SPEC or report.get('operator_spec') != OPERATOR_SPEC:
        raise AssertionError('MLPO operator specification mismatch')
    normal = provenance.get('model_input_normalization', {})
    if list(normal.get('mean', [])) != list(MEAN) or list(normal.get('std', [])) != list(STD):
        raise AssertionError('R2 normalization constants mismatch')
    config = report.get('checkpoint_config', {})
    for key, value in (('matrix_seed',71017), ('adapter_bound',1.0), ('adapter_tanh_temperature',2.0)):
        if config.get(key) != value:
            raise AssertionError(f'T2 checkpoint config mismatch: {key}')
    if not (report.get('receiver_inputs_bitwise_equal') == 10000 and
            report.get('receiver_logits_bitwise_equal') == 10000 and
            report.get('prediction_disagreements') == 0 and
            report.get('max_receiver_input_difference') == 0 and
            report.get('max_logit_difference') == 0):
        raise AssertionError('T2 authorized equivalence not established')
    channels = bundle.get('channels', {})
    if set(channels) != set(CHANNELS):
        raise AssertionError('Unexpected R2 channel set')
    validate_channel_consistency(channels)
    for split in ('train', 'val', 'test'):
        v4 = torch.as_tensor(channels['v4_public'][f'{split}_obs'])
        compromised = torch.as_tensor(channels['v5_compromised'][f'{split}_obs'])
        authorized = torch.as_tensor(channels['receiver_logits'][f'{split}_obs'])
        if not torch.equal(v4, compromised):
            raise AssertionError(f'V5 compromised != V4 public at {split}')
        if authorized.shape[1] != 10:
            raise AssertionError(f'Wrong receiver logits dimension at {split}')
    return {'channel_count':len(channels), 'splits':['train','val','test'], 'authorized_test_images':10000}

def controlled_checks() -> dict:
    op = MLPOOperator(matrix_seed=71017).cpu().eval()
    raw = torch.linspace(-3, 3, 64)
    h = adapter_transform(raw, bound=1.0, temperature=2.0)
    if not torch.equal(h, torch.tanh(raw / 2)) or torch.equal(h, torch.tanh(raw)):
        raise AssertionError('T1/T2 transform discrepancy')
    noise = sample_v4_noise(op, torch.Generator(device='cpu').manual_seed(20261027))
    v4 = v4_receiver_input(h, op, noise)
    session = session_from_hidden_state(h, op)
    try:
        v5 = session.trusted_input(session.release(noise), dtype=h.dtype)
    finally:
        session.close()
    if not torch.equal(v4, v5):
        raise AssertionError('Controlled matched-noise V4/V5 mismatch')
    triplet = release_triplet(h, op, torch.Generator(device='cpu').manual_seed(20261027))
    if not (torch.equal(triplet['v4_public'], triplet['v5_compromised']) and
            torch.equal(triplet['v4_public'], triplet['receiver_input'])):
        raise AssertionError('R2 exporter release recovery mismatch')
    return {'t2_transform_exact':True,'t1_t2_distinct':True,'matched_noise_receiver_equal':True,
            'r2_exporter_compromised_equal':True}

def audit(bundle_path: Path, checkpoint_path: Path, report_path: Path) -> dict:
    result = {'schema':'mlpo-r2-t2-provenance-audit-v1', 'verdict':'INCONCLUSIVE',
              'checks':{}, 'limitations':['Does not prove samplewise identity across independent noise draws.',
                 'Does not prove checkpoint was trained with T2; T2 is post-training evaluation.']}
    try:
        bundle_hash = sha256(bundle_path)
        checkpoint_hash = sha256(checkpoint_path)
        result['checks']['r2_bundle_sha256'] = bundle_hash
        result['checks']['checkpoint_sha256'] = checkpoint_hash
        if bundle_hash != EXPECTED_BUNDLE_SHA256 or checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
            raise AssertionError('Frozen artifact SHA-256 mismatch')
        # Only load the specifically pinned, trusted local research artifact.
        bundle = torch.load(bundle_path, map_location='cpu', weights_only=False)
        report = json.loads(report_path.read_text(encoding='utf-8'))
        result['checks']['artifacts'] = verify_bundle_report(bundle,report,checkpoint_hash)
        result['checks']['controlled'] = controlled_checks()
        if sha256(bundle_path) != bundle_hash or sha256(checkpoint_path) != checkpoint_hash:
            raise AssertionError('Frozen artifact modified during read-only audit')
        result['verdict'] = 'PASS'
    except (AssertionError, ValueError, KeyError, TypeError) as exc:
        result['verdict'] = 'FAIL'
        result['error'] = f'{type(exc).__name__}: {exc}'
    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        result['verdict'] = 'INCONCLUSIVE'
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--t2-report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite existing report')
    result = audit(args.bundle,args.checkpoint,args.t2_report)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as output:
        json.dump(result,output,indent=2,sort_keys=True)
        output.write('\n')
    print(json.dumps({'verdict':result['verdict'],'output':str(args.output),'error':result.get('error')},indent=2))
    return 0 if result['verdict'] == 'PASS' else 1

if __name__ == '__main__':
    raise SystemExit(main())
