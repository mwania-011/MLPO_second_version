"""Build Table I exclusively from verified, matched experimental artifacts.

Input: JSON manifest with exactly ten rows, each containing:
dataset, method, accuracy_runs (three objects with seed, accuracy_pct,
checkpoint_sha256, artifact), reconstruction (mse, psnr_db, ssim,
artifact, attacker_protocol_id), overhead (ratio, artifact,
benchmark_protocol_id), and protocol_id.

This tool NEVER substitutes target values or fabricates missing measurements.
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

DATASETS = ("cifar10", "svhn")
METHODS = ("unprotected", "gaussian_perturbation",
           "learned_feature_obfuscation", "quantization_only", "mlpo")
SEEDS = (20261017, 20261018, 20261019)


def validate(data):
    if data.get("schema") != "table-i-measured-v1":
        raise ValueError("Expected schema table-i-measured-v1")
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) != 10:
        raise ValueError("Exactly ten measured method/dataset rows required")
    seen = set()
    protocols = set()
    attacker_protocols = set()
    benchmark_protocols = set()
    for row in rows:
        key = (row["dataset"], row["method"])
        if key in seen or key[0] not in DATASETS or key[1] not in METHODS:
            raise ValueError(f"Duplicate/unknown method-dataset: {key}")
        seen.add(key)
        runs = row["accuracy_runs"]
        if len(runs) != 3 or sorted(int(x["seed"]) for x in runs) != list(SEEDS):
            raise ValueError(f"Three distinct prescribed seeds required: {key}")
        for run in runs:
            v = float(run["accuracy_pct"])
            if not math.isfinite(v) or not 0 <= v <= 100:
                raise ValueError(f"Invalid accuracy: {key}")
            if len(run["checkpoint_sha256"]) != 64 or not run["artifact"]:
                raise ValueError(f"Missing checkpoint provenance: {key}")
            if run.get("status") != "MEASURED":
                raise ValueError(f"Accuracy must have MEASURED status: {key}")
        rec = row["reconstruction"]
        overhead = row["overhead"]
        for name, value, lo, hi in (
            ("mse", rec["mse"], 0, None),
            ("psnr_db", rec["psnr_db"], None, None),
            ("ssim", rec["ssim"], -1, 1),
            ("overhead_ratio", overhead["ratio"], 0, None),
        ):
            val = float(value)
            if not math.isfinite(val) or (lo is not None and val < lo) or (hi is not None and val > hi):
                raise ValueError(f"Invalid {name}: {key}")
        if not rec["artifact"] or not overhead["artifact"]:
            raise ValueError(f"Missing measurement artifacts: {key}")
        if rec.get("status") != "MEASURED" or overhead.get("status") != "MEASURED":
            raise ValueError(f"Unmeasured reconstruction or overhead: {key}")
        protocols.add(row["protocol_id"])
        attacker_protocols.add(rec["attacker_protocol_id"])
        benchmark_protocols.add(overhead["benchmark_protocol_id"])
    if seen != {(d, m) for d in DATASETS for m in METHODS}:
        raise ValueError("Incomplete method/dataset matrix")
    if len(protocols) != 1 or len(attacker_protocols) != 1 or len(benchmark_protocols) != 1:
        raise ValueError("Unmatched classification, attack, or benchmark protocols")
    if not all(protocols) or not all(attacker_protocols) or not all(benchmark_protocols):
        raise ValueError("Protocol identifiers must be nonempty")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    rows = validate(json.loads(Path(args.manifest).read_text(encoding="utf-8")))
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    result = []
    for dataset in DATASETS:
        for method in METHODS:
            r = next(x for x in rows if x["dataset"] == dataset and x["method"] == method)
            accuracies = [float(x["accuracy_pct"]) for x in r["accuracy_runs"]]
            result.append({
                "Dataset": dataset.upper(),
                "Method": method,
                "Accuracy (%)": f"{statistics.mean(accuracies):.2f} ± {statistics.stdev(accuracies):.2f}",
                "MSE": f"{float(r['reconstruction']['mse']):.4f}",
                "PSNR (dB)": f"{float(r['reconstruction']['psnr_db']):.2f}",
                "SSIM": f"{float(r['reconstruction']['ssim']):.2f}",
                "Overhead": f"{float(r['overhead']['ratio']):.2f}×",
            })
    columns = list(result[0])
    with (output / "table_i.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(result)
    lines = ["# Table I — Measured Privacy–Utility Performance", "",
             "| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(row[c] for c in columns) + " |" for row in result]
    (output / "table_i.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "source_manifest.json").write_text(
        json.dumps({"schema": "table-i-measured-v1", "rows": rows}, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({"status": "MEASURED_TABLE_CREATED", "output_dir": str(output),
                      "rows": len(result)}, indent=2))


if __name__ == "__main__":
    main()
