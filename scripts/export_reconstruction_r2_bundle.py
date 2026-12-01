"""Export the five audited real-model observation channels for MLPO R2."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from security_evaluation.observation_export_r2 import export_observations


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True, help="Existing CIFAR-10 data root")
    p.add_argument("--stage-a-checkpoint", required=True)
    p.add_argument("--protected-checkpoint", required=True)
    p.add_argument("--output", required=True, help="New .pt bundle path; existing paths are never overwritten")
    p.add_argument("--split-file", default=None, help="Optional persisted training.data split JSON")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261017)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--download-data", action="store_true", help="Permit torchvision to download CIFAR-10")
    a = p.parse_args()
    if a.batch_size < 1:
        p.error("--batch-size must be positive")
    if a.device == "cpu":
        print("WARNING: CPU export requested for validation only; the R2 evaluator itself remains CUDA-only.", file=sys.stderr)
    result = export_observations(
        data_root=a.data_root, stage_a_checkpoint=a.stage_a_checkpoint,
        protected_checkpoint=a.protected_checkpoint, output=a.output,
        repo_root=REPO_ROOT, batch_size=a.batch_size, seed=a.seed,
        split_file=a.split_file, download_data=a.download_data, device=a.device)
    print(json.dumps({"status": "BUNDLE_EXPORTED", **result}, indent=2, default=str))


if __name__ == "__main__":
    main()
