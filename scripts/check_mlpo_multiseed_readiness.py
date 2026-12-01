"""Read-only preflight for MLPO v4 independent-seed replication.

Run from repository root: python -m scripts.check_mlpo_multiseed_readiness
"""
import json
from pathlib import Path
from scripts.train_pretrained_mlpo import EXPECTED

SEEDS = (20261017, 20261018, 20261019)
ROOT = Path('results_mlpo_saturation_v4_seed20261017')


def main():
    rows = []
    for seed in SEEDS:
        expected = EXPECTED.get(seed)
        row = {'seed': seed, 'verified_initialization_hashes_registered': expected is not None}
        if expected is not None:
            row['initialization_hash_count'] = len(expected)
        if seed == 20261017:
            run = ROOT / 'cifar10' / f'seed_{seed}'
            row['existing_best_checkpoint'] = (run / 'best.pt').is_file()
            row['existing_summary'] = (run / 'summary.json').is_file()
        rows.append(row)
        print('SEED_PREFLIGHT:', json.dumps(row), flush=True)
    ready = all(r['verified_initialization_hashes_registered'] for r in rows)
    print('PREFLIGHT:', json.dumps({'all_seeds_registered': ready,
          'next_action': 'TRAIN_NEW_SEEDS' if ready else 'PREPARE_AND_VERIFY_MISSING_STAGE_A_B1_ARTIFACTS'}), flush=True)
    if not ready:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
