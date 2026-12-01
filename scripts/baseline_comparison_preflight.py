"""Read-only inventory preflight for MLPO comparative baseline experiments.

Does not load checkpoints or claim implementations have been verified.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

METHODS = ('splitnn', 'nopeek', 'pan', 'dp_sgd', 'pnrf', 'mlpo')
DATASETS = ('cifar10', 'svhn')
ALIASES = {
    'splitnn': ('unprotected', 'splitnn'),
    'nopeek': ('nopeek',),
    'pan': ('pan',),
    'dp_sgd': ('dp_sgd', 'dpsgd', 'dp-sgd'),
    'pnrf': ('pnrf',),
    'mlpo': ('mlpo', 'stage_c'),
}


def classify(path, dataset, method):
    p = str(path).lower().replace('\\', '/')
    if dataset not in p and not (dataset == 'cifar10' and 'results_stage_c_' in p):
        return False
    if 'best_decoder' in p or '/artifacts/reconstruction_' in p:
        return False
    tokens = p.split('/')
    if method == 'mlpo' and 'stage_c' in p:
        return True
    return any(alias in tokens or alias in Path(p).stem for alias in ALIASES[method])


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run(inventory, hash_candidates=False):
    with inventory.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'FullName' not in rows[0]:
        raise ValueError('Inventory must have a FullName column and at least one row')
    report = {
        'status': 'INVENTORY_ONLY_NOT_EVALUATION',
        'inventory': str(inventory),
        'total_entries': len(rows),
        'methods': {},
        'requirements': [
            'Verify published baseline objective and code, not just filename',
            'Match backbone, data splits, preprocessing, and training budget',
            'Select checkpoints using validation only; evaluate official test after selection',
            'Run identical reconstruction attacks and compute MSE/PSNR/SSIM',
            'Report at least three seeds and utility-matched privacy',
            'DP-SGD requires documented epsilon, delta, clipping, and accountant',
            'Separate session linkability from unique-state identification',
            'Record source commit, configuration, checkpoint hash, and attacker budget',
        ],
    }
    for dataset in DATASETS:
        report['methods'][dataset] = {}
        for method in METHODS:
            matches = []
            for row in rows:
                p = Path(row['FullName'])
                if classify(p, dataset, method):
                    item = {
                        'path': str(p),
                        'reported_bytes': row.get('Length'),
                        'exists_on_this_machine': p.is_file(),
                    }
                    if hash_candidates and p.is_file():
                        item['sha256'] = digest(p)
                    matches.append(item)
            report['methods'][dataset][method] = {
                'candidates': matches,
                'implementation_verified': False,
                'evaluation_verified': False,
            }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hash-candidates', action='store_true')
    args = parser.parse_args()
    report = run(args.inventory, args.hash_candidates)
    if args.output.exists():
        parser.error('Output already exists; choose a new path to preserve artifacts')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    for dataset, methods in report['methods'].items():
        print(dataset, ' '.join(f"{m}={len(v['candidates'])}" for m, v in methods.items()))
    print('PRELIMINARY INVENTORY ONLY; no baseline verified')


if __name__ == '__main__':
    main()
