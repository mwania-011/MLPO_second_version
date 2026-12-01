"""Read-only R3 results analysis; never retrains attackers or modifies frozen R2/R3."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from security_evaluation.reconstruction_r4_analysis import write_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r3-results", required=True, help="path to frozen R3 results.json")
    parser.add_argument("--output-dir", default=None,
                        help="fresh output path under results_r4; defaults to a timestamped diagnostics directory")
    parser.add_argument("--bootstrap-seed", type=int, default=20261027)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    args = parser.parse_args()
    out = Path(args.output_dir) if args.output_dir else (
        ROOT / "results_r4" / ("diagnostics_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    out = out.resolve()
    results_root = (ROOT / "results_r4").resolve()
    if out == results_root or results_root not in out.parents:
        raise RuntimeError(f"analysis output must be a fresh child directory of {results_root}")
    report = write_analysis(Path(args.r3_results), out, bootstrap_seed=args.bootstrap_seed,
                            bootstrap_replicates=args.bootstrap_replicates)
    print(f"Analysis completed: {out}")
    print(f"Frozen source SHA-256: {report['source_results_sha256']}")
    print(f"Summary CSV: {out / 'metric_summary.csv'}")
    print(f"Per-image CSV: {out / 'per_image_metrics_long.csv'}")
    print(f"Figure: {out / 'reconstruction_mse_comparison.png'}")


if __name__ == "__main__":
    main()
