"""Freeze validation selection without rerunning experiments or accessing test data.

The independent Gaussian comparator is a documented unmatched negative result,
not a utility-matched reconstruction baseline. No model/data loading is performed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from security_evaluation.mlpo_final_evidence import (
    BUNDLE_SHA, CHECKPOINT_SHA, SPLIT_SHA, canonical_hash, digest,
    read_json, verify_manifest, write_new,
)

SCHEMA = "mlpo-final-validation-selection-v1"
GAUSSIAN_SCHEMA = "mlpo-independent-gaussian-validation-v1"
EXPECTED_EPSILONS = [0.1, 0.25, 0.5, 1.0]


def verify_gaussian_report(path: Path) -> dict:
    report = read_json(path)
    if report.get("schema") != GAUSSIAN_SCHEMA or report.get("status") != "UNMATCHED":
        raise ValueError("expected independently evaluated UNMATCHED Gaussian report")
    if report.get("checkpoint_sha256") != CHECKPOINT_SHA or report.get("split_sha256") != SPLIT_SHA:
        raise ValueError("Gaussian frozen provenance mismatch")
    if report.get("official_test_used") is not False or report.get("training_performed") is not False:
        raise PermissionError("Gaussian report must be validation-only without training")
    if report.get("attacker_training_performed") is not False:
        raise PermissionError("Gaussian report reports attacker training")
    if report.get("formal_mlpo_dp_claim") is not False:
        raise ValueError("invalid MLPO DP claim")
    if report.get("comparison") != "independent_clipped_gaussian_clean_64d_projection":
        raise ValueError("wrong Gaussian comparison boundary")
    if report.get("n_validation") != 5000 or report.get("selected") is not None:
        raise ValueError("invalid Gaussian validation count or selected candidate")
    if report.get("clipping_norm") != 2.0 or report.get("delta") != 1e-5:
        raise ValueError("unexpected Gaussian parameters")
    if report.get("epsilons") != EXPECTED_EPSILONS:
        raise ValueError("unexpected Gaussian epsilon grid")
    if report.get("target_accuracy_percent") != 86.68 or report.get("tolerance_pp") != 0.5:
        raise ValueError("utility selection policy drift")
    rows = report.get("candidates")
    if not isinstance(rows, list) or len(rows) != len(EXPECTED_EPSILONS):
        raise ValueError("incomplete Gaussian candidates")
    for epsilon, row in zip(EXPECTED_EPSILONS, rows):
        accuracy = row.get("validation_accuracy_percent")
        correct = row.get("correct")
        if (row.get("epsilon") != epsilon or type(correct) is not int or
            not 0 <= correct <= 5000 or not isinstance(accuracy, (int, float)) or
            not math.isfinite(accuracy) or
            not math.isclose(accuracy, 100 * correct / 5000, abs_tol=1e-8) or
            row.get("matched") is not False or abs(accuracy - 86.68) <= 0.5):
            raise ValueError("inconsistent Gaussian candidate evidence")
    return report


def freeze(evidence_path: Path, gaussian_path: Path, *, git_revision: str) -> dict:
    evidence = verify_manifest(evidence_path)
    if evidence.get("schema") != "mlpo-final-selection-manifest-v1":
        raise ValueError("unexpected evidence schema")
    if evidence.get("git_revision") != git_revision:
        raise ValueError("git revision must match audited evidence revision")
    if evidence.get("frozen") != {
        "stage_c_checkpoint_sha256": CHECKPOINT_SHA,
        "bundle_sha256": BUNDLE_SHA,
        "split_sha256": SPLIT_SHA,
    }:
        raise ValueError("frozen provenance mismatch")
    if evidence.get("independent_gaussian_status") != "NOT_VALIDATED":
        raise ValueError("unexpected pre-Gaussian evidence status")
    if evidence.get("official_test_status") != "LOCKED_AWAITING_SEPARATE_AUTHORIZATION":
        raise PermissionError("evidence official-test gate must be locked")
    if evidence.get("formal_dp_claim") is not False:
        raise ValueError("formal MLPO DP claim not allowed")
    if len(evidence.get("film_verified_fits", [])) != 12:
        raise ValueError("incomplete FiLM audit")
    residual = evidence.get("residual_validation", {})
    if len(residual.get("fits", [])) != 6 or residual.get("official_test_accessed") is not False:
        raise ValueError("incomplete residual validation")
    gaussian = verify_gaussian_report(gaussian_path)
    core = {
        "schema": SCHEMA,
        "status": "FROZEN_VALIDATION_SELECTION_GAUSSIAN_UNMATCHED",
        "evidence_manifest_sha256": digest(evidence_path),
        "evidence_content_sha256": canonical_hash(evidence),
        "evidence_git_revision": git_revision,
        "frozen_artifacts": evidence["frozen"],
        "film_verified_fits": evidence["film_verified_fits"],
        "residual_validation": residual,
        "receiver_input_gaussian_diagnostic": evidence["receiver_input_gaussian_diagnostic"],
        "independent_gaussian": {
            "status": "UNMATCHED",
            "report_sha256": digest(gaussian_path),
            "comparison": gaussian["comparison"],
            "clip_norm": gaussian["clipping_norm"],
            "delta": gaussian["delta"],
            "epsilons": gaussian["epsilons"],
            "candidate_validation_accuracies_percent": [
                row["validation_accuracy_percent"] for row in gaussian["candidates"]
            ],
            "utility_target_percent": gaussian["target_accuracy_percent"],
            "tolerance_pp": gaussian["tolerance_pp"],
            "selected": None,
            "reconstruction_comparison": "EXCLUDED_NOT_UTILITY_MATCHED",
        },
        "official_test_status": "LOCKED_REQUIRES_SEPARATE_AUTHORIZATION_AND_RUNNER",
        "official_test_accessed": False,
        "training_performed": False,
        "selection_frozen": True,
        "formal_mlpo_dp_claim": False,
        "limitations": [
            "No utility-matched independent Gaussian comparator was found in the evaluated parameter grid.",
            "No independent Gaussian reconstruction attacker was trained or evaluated.",
            "The frozen Stage-C receiver is out-of-distribution on Gaussian releases.",
            "The Phase 2C Gaussian result is a post-unmask receiver-input diagnostic, not an independent public mechanism.",
            "Official-test evaluation remains unexecuted and requires separate authorization.",
        ],
    }
    return {**core, "content_sha256": canonical_hash(core)}


def verify_selection(path: Path) -> dict:
    manifest = read_json(path)
    hash_value = manifest.pop("content_sha256", None)
    if hash_value != canonical_hash(manifest) or manifest.get("schema") != SCHEMA:
        raise ValueError("invalid frozen selection hash or schema")
    if (manifest.get("selection_frozen") is not True or
        manifest.get("official_test_status") != "LOCKED_REQUIRES_SEPARATE_AUTHORIZATION_AND_RUNNER" or
        manifest.get("independent_gaussian", {}).get("status") != "UNMATCHED"):
        raise ValueError("invalid frozen selection state")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--gaussian-report", type=Path, required=True)
    p.add_argument("--git-revision", required=True, help="original audited evidence git revision")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = freeze(args.evidence, args.gaussian_report, git_revision=args.git_revision)
    write_new(args.output, result)
    print(json.dumps({
        "status": result["status"], "output": str(args.output),
        "content_sha256": result["content_sha256"],
        "official_test_status": result["official_test_status"],
    }, indent=2))


if __name__ == "__main__":
    main()
