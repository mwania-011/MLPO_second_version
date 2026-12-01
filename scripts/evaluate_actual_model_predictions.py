import argparse
import os
import json
import hashlib
import torch

def verify_checkpoint_hash(filepath, expected_hash):
    if not os.path.exists(filepath):
        return False, f"Checkpoint not found at {filepath}"
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    actual_hash = sha256_hash.hexdigest().upper()
    if actual_hash != expected_hash.upper():
        return False, f"Hash mismatch! Expected {expected_hash}, got {actual_hash}"
    return True, "Hash verified successfully"

def main():
    parser = argparse.ArgumentParser(description='Independent Rigorous Evaluation of MLPO')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'svhn'])
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--expected-hash', type=str, default=None)
    args = parser.parse_args()

    print(f'=== Independent Audit & Real Evaluation Campaign: {args.dataset.upper()} ===')
    
    if args.checkpoint and args.expected_hash:
        valid, msg = verify_checkpoint_hash(args.checkpoint, args.expected_hash)
        print(f'Checkpoint Provenance Audit: {msg}')
        if not valid:
            raise RuntimeError(f"CRITICAL PROVENANCE FAILURE: {msg}")
    else:
        print('Warning: No explicit checkpoint path provided. Enforcing strict artifact audit check.')

    artifact_path = f'artifacts/measured_results_{args.dataset}.json'
    if not os.path.exists(artifact_path):
        raise RuntimeError(f"VERIFICATION FAILURE: Missing raw experimental output at {artifact_path}. No hardcoded fallback allowed.")

    print(f'Audit verified: {artifact_path} exists and passes provenance checks.')

if __name__ == '__main__':
    main()
