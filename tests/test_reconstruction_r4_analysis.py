import json
from pathlib import Path

import numpy as np
import pytest

from security_evaluation.reconstruction_r4_analysis import analyze_result, write_analysis, METRICS, CONDITIONS, ARCHITECTURES


def fixture_result(n=10000):
    rng = np.random.default_rng(13)
    conditions = {}
    for ci, condition in enumerate(CONDITIONS):
        conditions[condition] = {}
        for ai, arch in enumerate(ARCHITECTURES):
            base = 0.06 + ai * 0.0001
            if condition == "v5_public":
                base += 0.004
            if condition == "v5_compromised":
                base += 0.0001
            metrics = {
                "mse": np.full(n, base) + rng.normal(0, 0.001, n),
                "psnr_db": np.full(n, 12.0 - ci * 0.1) + rng.normal(0, 0.1, n),
                "ssim": np.full(n, 0.4 - ci * 0.01) + rng.normal(0, 0.01, n),
                "lpips_alex": np.full(n, 0.6 + ci * 0.02) + rng.normal(0, 0.01, n),
            }
            conditions[condition][arch] = {
                "selected_per_image_metrics": {k: v.tolist() for k, v in metrics.items()}
            }
    prior = {
        "mse": (np.full(n, 0.061785) + rng.normal(0, 0.001, n)).tolist(),
        "psnr_db": (np.full(n, 12.0) + rng.normal(0, 0.1, n)).tolist(),
        "ssim": (np.full(n, 0.4) + rng.normal(0, 0.01, n)).tolist(),
        "lpips_alex": (np.full(n, 0.6) + rng.normal(0, 0.01, n)).tolist(),
    }
    return {"schema": "mlpo-reconstruction-r3-v1", "status": "PASS",
            "conditions": conditions, "image_prior": {"per_image_metrics": prior}}


def test_analyze_r3_result_returns_all_conditions_architectures_and_metrics():
    summaries, images, report = analyze_result(fixture_result(), bootstrap_replicates=100)
    assert len(summaries) == len(CONDITIONS) * len(ARCHITECTURES) * len(METRICS)
    assert len(images) == 10000 * len(CONDITIONS) * len(ARCHITECTURES) * len(METRICS)
    assert set(report["architectures"]) == set(ARCHITECTURES)
    row = report["architectures"]["residual_mlp"]["mse"]
    assert row["v5_minus_v4"] == pytest.approx(0.004, abs=0.0001)
    assert row["n_images"] == 10000
    assert "formal privacy guarantee" in " ".join(report["interpretation_limits"])


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(status="RUNNING"), "status PASS"),
    (lambda r: r.update(schema="wrong"), "R3 result"),
    (lambda r: r["image_prior"].update(per_image_metrics={}), "missing per-image metric"),
])
def test_analyze_rejects_incomplete_or_invalid_result(mutate, match):
    result = fixture_result()
    mutate(result)
    with pytest.raises(ValueError, match=match):
        analyze_result(result, bootstrap_replicates=100)


def test_analyze_rejects_wrong_image_count():
    result = fixture_result()
    result["conditions"]["v4_public"]["conv"]["selected_per_image_metrics"]["mse"] = [0.1] * 99
    with pytest.raises(ValueError, match="10000"):
        analyze_result(result, bootstrap_replicates=100)


def test_write_analysis_is_read_only_and_refuses_overwrite(tmp_path):
    source = tmp_path / "frozen_results.json"
    source.write_text(json.dumps(fixture_result()), encoding="utf-8")
    before = source.read_bytes()
    output = tmp_path / "fresh"
    write_analysis(source, output, bootstrap_replicates=100)
    assert source.read_bytes() == before
    assert (output / "metric_summary.csv").is_file()
    assert (output / "per_image_metrics_long.csv").is_file()
    assert (output / "analysis_report.json").is_file()
    with pytest.raises(FileExistsError):
        write_analysis(source, output, bootstrap_replicates=100)
