"""Synthetic CPU-only tests for Phase 2B statistics."""
import json
import numpy as np
import pytest
from security_evaluation.phase2b_statistics import (
    SEEDS, CONDITIONS, CONTROLS, BUNDLE_SHA, analyze, image_bootstrap_ci, sha256,
)

def synthetic_fits(tmp_path):
    for condition in CONDITIONS:
        for control in CONTROLS:
            for seed in SEEDS:
                stem = f"{condition}_{control}_{seed}"
                checkpoint = tmp_path / f"{stem}.pt"
                checkpoint.write_bytes(b"synthetic checkpoint")
                values = np.array([0.10, 0.20, 0.30, 0.40], dtype=float)
                if condition == "v4_public" and control == "paired":
                    values -= 0.02
                error_path = tmp_path / f"{stem}_val_errors.json"
                error_path.write_text(json.dumps({
                    "schema": "mlpo-phase2b-validation-errors-v1",
                    "task": [condition, control, seed], "bundle_sha256": BUNDLE_SHA,
                    "official_test_accessed": False, "val_ids": ["a","b","c","d"],
                    "per_image_mse": values.tolist(), "mean_mse": float(values.mean())}))
                (tmp_path / f"{stem}.json").write_text(json.dumps({
                    "schema": "mlpo-phase2b-film-fit-v1",
                    "task": [condition, control, seed], "bundle_sha256": BUNDLE_SHA,
                    "benchmark_only": False, "official_test_accessed": False,
                    "checkpoint_sha256": sha256(checkpoint),
                    "validation_errors_sha256": sha256(error_path),
                    "metadata": {"best_validation_mse": float(values.mean())}}))

def test_synthetic_contrasts(tmp_path):
    synthetic_fits(tmp_path)
    result = analyze(tmp_path, expected_n=4, resamples=100)
    assert result["contrasts"]["v5_minus_v4_paired"]["mean"] == pytest.approx(0.02)
    assert result["contrasts"]["v4_shuffled_minus_paired"]["mean"] == pytest.approx(0.02)
    assert result["contrasts"]["v5_shuffled_minus_paired"]["mean"] == pytest.approx(0)
    assert result["contrasts"]["v5_minus_v4_paired"]["image_bootstrap_95pct_ci"] == pytest.approx([0.02, 0.02])

def test_modified_errors_fail_hash(tmp_path):
    synthetic_fits(tmp_path)
    p = tmp_path / "v5_public_paired_20261017_val_errors.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        analyze(tmp_path, expected_n=4, resamples=100)

def test_misaligned_validation_ids_fail(tmp_path):
    synthetic_fits(tmp_path)
    stem = "v5_public_paired_20261017"
    p = tmp_path / f"{stem}_val_errors.json"
    errors = json.loads(p.read_text())
    errors["val_ids"] = list(reversed(errors["val_ids"]))
    p.write_text(json.dumps(errors))
    report_path = tmp_path / f"{stem}.json"
    report = json.loads(report_path.read_text())
    report["validation_errors_sha256"] = sha256(p)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="IDs/order mismatch"):
        analyze(tmp_path, expected_n=4, resamples=100)

def test_invalid_bootstrap_input():
    with pytest.raises(ValueError):
        image_bootstrap_ci([float("nan"), 1.0], resamples=100)
