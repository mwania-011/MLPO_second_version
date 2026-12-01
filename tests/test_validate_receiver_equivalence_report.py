import copy

import pytest

from mlpo_v5.validate_receiver_equivalence_report import (
    EXPECTED_EQUALITY_KEYS,
    ReportValidationError,
    validate_report,
)


def synthetic_report():
    seeds = [20261025 + i * 100003 for i in range(10)]
    fingerprint = {
        "dataset": "torchvision.datasets.CIFAR10(train=False)",
        "examples": 10000,
        "image_shape": [10000, 32, 32, 3],
        "image_dtype": "uint8",
        "raw_images_sha256": "a" * 64,
        "labels_sha256": "b" * 64,
        "combined_sha256": "c" * 64,
    }
    equality_counts = {key: 100000 for key in EXPECTED_EQUALITY_KEYS}
    row_counts = {key: 10000 for key in EXPECTED_EQUALITY_KEYS}
    return {
        "schema_version": 1,
        "experiment": "frozen_v4_v5_authorized_receiver_equivalence",
        "status": "PASS",
        "checkpoint": "best.pt",
        "checkpoint_sha256_before": "d" * 64,
        "checkpoint_sha256_after": "d" * 64,
        "checkpoint_unchanged": True,
        "replications": 10,
        "examples_per_replication": 10000,
        "total_example_replication_comparisons": 100000,
        "noise_seeds": seeds,
        "projection_matrix": {
            "matrix_seed": 71017,
            "matrix_shape": [64, 64],
            "matrix_dtype": "torch.int64",
            "matrix_sha256_int64_cpu": "e" * 64,
            "q": 17,
            "gamma": 4.0,
            "bound_B": 1.0,
            "alpha1_transform": "B*tanh(h/B)",
        },
        "dataset_fingerprint_before": fingerprint,
        "dataset_fingerprint_after": copy.deepcopy(fingerprint),
        "dataset_fingerprint_unchanged": True,
        "equality_counts": equality_counts,
        "required_equality_counts": copy.deepcopy(equality_counts),
        "maximum_absolute_receiver_input_difference": 0.0,
        "maximum_absolute_logit_difference": 0.0,
        "prediction_disagreements": 0,
        "v4_accuracy_over_all_replications": 0.88596,
        "authorized_v5_accuracy_over_all_replications": 0.88596,
        "per_replication": [
            {
                "replication": i,
                "noise_seed": seeds[i],
                "examples": 10000,
                "v4_accuracy": 0.88596,
                "authorized_v5_accuracy": 0.88596,
                "prediction_disagreements": 0,
                "equality_counts": copy.deepcopy(row_counts),
            }
            for i in range(10)
        ],
        "checks": {
            "all_test_examples_per_replication": True,
            "checkpoint_sha256_unchanged": True,
            "dataset_fingerprint_unchanged": True,
            "projection_matrix_matches_configured_seed": True,
            "all_required_equality_counts": True,
            "zero_prediction_disagreements": True,
            "zero_max_input_difference": True,
            "zero_max_logit_difference": True,
        },
    }


def test_report_validator_accepts_consistent_synthetic_report():
    result = validate_report(synthetic_report())
    assert result["status"] == "PASS"
    assert result["comparisons"] == 100000
    assert result["equality_checks"] == 8


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda r: r.update(status="FAIL"), "status is not PASS"),
        (lambda r: r["equality_counts"].update(quantized_state=99999), "equality count"),
        (lambda r: r["noise_seeds"].__setitem__(0, 7), "noise seeds differ"),
        (lambda r: r.update(checkpoint_sha256_after="z" * 64), "invalid checkpoint SHA-256 after run"),
        (lambda r: r.update(maximum_absolute_logit_difference=1e-8), "logit difference"),
        (lambda r: r["dataset_fingerprint_after"].update(labels_sha256="f" * 64), "dataset fingerprint changed"),
        (lambda r: r["checks"].update(zero_max_logit_difference=False), "gate checks"),
    ],
)
def test_report_validator_rejects_invalid_reports(mutate, match):
    report = synthetic_report()
    mutate(report)
    with pytest.raises(ReportValidationError, match=match):
        validate_report(report)
