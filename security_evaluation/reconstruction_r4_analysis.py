"""Read-only, image-level analysis of a completed frozen R3 results.json.

This module never opens checkpoints or observation bundles and never writes to R2/R3.
It reports reconstruction evidence, not a formal privacy guarantee.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

METRICS = ("mse", "psnr_db", "ssim", "lpips_alex")
CONDITIONS = ("v4_public", "v5_public", "v5_compromised")
ARCHITECTURES = ("residual_mlp", "conv", "observation_unet")


def _metric_vector(container: dict, key: str, *, expected_n: int = 10000) -> np.ndarray:
    if key not in container:
        raise ValueError(f"missing per-image metric: {key}")
    values = np.asarray(container[key], dtype=np.float64)
    if values.ndim != 1 or len(values) != expected_n:
        raise ValueError(f"{key} must be a one-dimensional vector of {expected_n} image metrics")
    if not np.isfinite(values).all():
        raise ValueError(f"{key} contains non-finite values")
    return values


def _paired_bootstrap_ci(differences: np.ndarray, *, seed: int, replicates: int = 5000) -> tuple[float, float]:
    """Percentile CI for the mean paired difference; vectorized in bounded chunks."""
    x = np.asarray(differences, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("paired differences must be a finite, nonempty vector")
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    rng = np.random.default_rng(seed)
    means = np.empty(replicates, dtype=np.float64)
    for start in range(0, replicates, 32):
        count = min(32, replicates - start)
        idx = rng.integers(0, len(x), size=(count, len(x)))
        means[start:start + count] = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return float(lo), float(hi)


def _effect_size_dz(differences: np.ndarray) -> float | None:
    """Paired Cohen dz; undefined when paired differences have zero variance."""
    sd = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
    if sd == 0.0:
        return None
    return float(np.mean(differences) / sd)


def analyze_result(result: dict[str, Any], *, bootstrap_seed: int = 20261027,
                   bootstrap_replicates: int = 5000) -> tuple[list[dict], list[dict], dict]:
    """Create summary and image-level records from an already completed R3 result."""
    if result.get("schema") != "mlpo-reconstruction-r3-v1":
        raise ValueError("input is not an MLPO R3 result document")
    if result.get("status") != "PASS":
        raise ValueError("analysis requires a completed R3 result with status PASS")
    conditions = result.get("conditions")
    if not isinstance(conditions, dict) or not set(CONDITIONS).issubset(conditions):
        raise ValueError("R3 results are missing one or more required conditions")
    prior = result.get("image_prior", {}).get("per_image_metrics")
    if not isinstance(prior, dict):
        raise ValueError("R3 results do not contain per-image unconditional-prior metrics")

    vectors: dict[tuple[str, str, str], np.ndarray] = {}
    image_rows: list[dict] = []
    summary_rows: list[dict] = []
    diagnostics: dict[str, Any] = {
        "schema": "mlpo-r4-read-only-analysis-v1",
        "source_schema": result["schema"],
        "source_status": result["status"],
        "official_test_images": 10000,
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_seed": int(bootstrap_seed),
        "interpretation_limits": [
            "Reconstruction metrics are empirical attack outcomes, not a formal privacy guarantee.",
            "Bootstrap intervals are conditional on the already validation-selected R3 attackers.",
            "Intervals do not include training-seed or attacker-selection uncertainty.",
            "The unconditional pixel-mean baseline is observation-independent but is not a generative prior.",
            "No labels, membership inference, or attribute-inference claims are supported by this analysis.",
        ],
        "architectures": {},
    }

    for arch in ARCHITECTURES:
        diagnostics["architectures"][arch] = {}
        for condition in CONDITIONS:
            try:
                per_image = conditions[condition][arch]["selected_per_image_metrics"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"missing selected per-image metrics for {condition}/{arch}") from exc
            for metric in METRICS:
                v = _metric_vector(per_image, metric)
                vectors[(condition, arch, metric)] = v
                summary_rows.append({
                    "condition": condition, "architecture": arch, "metric": metric,
                    "mean": float(v.mean()), "std_image_level": float(v.std(ddof=1)),
                    "n_images": int(len(v)),
                    "mean_ci95_lower": _paired_bootstrap_ci(v, seed=bootstrap_seed + len(summary_rows),
                                                             replicates=bootstrap_replicates)[0],
                    "mean_ci95_upper": _paired_bootstrap_ci(v, seed=bootstrap_seed + len(summary_rows),
                                                             replicates=bootstrap_replicates)[1],
                })
                for i, value in enumerate(v):
                    image_rows.append({"architecture": arch, "condition": condition,
                                       "metric": metric, "image_index": i, "value": float(value)})

        for metric in METRICS:
            v4 = vectors[( "v4_public", arch, metric)]
            v5 = vectors[( "v5_public", arch, metric)]
            v5c = vectors[( "v5_compromised", arch, metric)]
            prior_v = _metric_vector(prior, metric)
            diff = v5 - v4
            prior_diff_v5 = v5 - prior_v
            ci_lo, ci_hi = _paired_bootstrap_ci(diff, seed=bootstrap_seed + 100 + METRICS.index(metric) + ARCHITECTURES.index(arch) * 10,
                                                 replicates=bootstrap_replicates)
            p_lo, p_hi = _paired_bootstrap_ci(prior_diff_v5, seed=bootstrap_seed + 300 + METRICS.index(metric) + ARCHITECTURES.index(arch) * 10,
                                               replicates=bootstrap_replicates)
            mean4, mean5 = float(v4.mean()), float(v5.mean())
            row = {
                "metric": metric,
                "v4_mean": mean4,
                "v5_mean": mean5,
                "v5_compromised_mean": float(v5c.mean()),
                "prior_mean": float(prior_v.mean()),
                "v5_minus_v4": float(diff.mean()),
                "v5_minus_v4_ci95_lower": ci_lo,
                "v5_minus_v4_ci95_upper": ci_hi,
                "v5_relative_change_percent_vs_v4": (100.0 * float(diff.mean()) / mean4) if mean4 != 0 else None,
                "paired_cohens_dz_v5_minus_v4": _effect_size_dz(diff),
                "v5_minus_prior": float(prior_diff_v5.mean()),
                "v5_minus_prior_ci95_lower": p_lo,
                "v5_minus_prior_ci95_upper": p_hi,
                "v4_minus_prior": float((v4 - prior_v).mean()),
                "v5_compromised_minus_v4": float((v5c - v4).mean()),
                "n_images": int(len(v4)),
            }
            diagnostics["architectures"][arch][metric] = row
    return summary_rows, image_rows, diagnostics


def write_analysis(result_path: Path, output_dir: Path, *, bootstrap_seed: int = 20261027,
                   bootstrap_replicates: int = 5000) -> dict:
    """Read the frozen result and write new analysis artifacts to a fresh output directory."""
    result_path = result_path.resolve()
    output_dir = output_dir.resolve()
    if not result_path.is_file():
        raise FileNotFoundError(f"R3 result file not found: {result_path}")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing analysis directory: {output_dir}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    summaries, image_rows, report = analyze_result(result, bootstrap_seed=bootstrap_seed,
                                                    bootstrap_replicates=bootstrap_replicates)
    output_dir.mkdir(parents=True, exist_ok=False)
    report["source_results_path"] = str(result_path)
    report["source_results_sha256"] = __import__("hashlib").sha256(result_path.read_bytes()).hexdigest()

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            raise ValueError(f"refusing to write empty CSV: {path.name}")
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(output_dir / "metric_summary.csv", summaries)
    write_csv(output_dir / "per_image_metrics_long.csv", image_rows)
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5.5))
        x = np.arange(len(ARCHITECTURES))
        width = 0.24
        means = {
            "V4 public": [report["architectures"][a]["mse"]["v4_mean"] for a in ARCHITECTURES],
            "V5 public": [report["architectures"][a]["mse"]["v5_mean"] for a in ARCHITECTURES],
            "Pixel-mean prior": [report["architectures"][a]["mse"]["prior_mean"] for a in ARCHITECTURES],
        }
        for j, (label, values) in enumerate(means.items()):
            ax.bar(x + (j - 1) * width, values, width, label=label)
        ax.set_xticks(x, ARCHITECTURES, rotation=10)
        ax.set_ylabel("Per-image reconstruction MSE (lower is better)")
        ax.set_title("Frozen R3 reconstruction results and observation-independent prior")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / "reconstruction_mse_comparison.png", dpi=300)
        plt.close(fig)
    except ImportError:
        report["plot_status"] = "skipped: matplotlib is unavailable"
        (output_dir / "analysis_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report
