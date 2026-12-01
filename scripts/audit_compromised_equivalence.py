"""Read-only audit of exact V4-public / V5-compromised observation equivalence.

This script never edits the frozen bundle. It verifies the original bundle hash, compares
train/validation/test observation tensors bitwise, and confirms that IDs and target images
remain aligned. The public-channel equation predicts exact equality when both conditions
use the same quantized state and same noise sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from security_evaluation.reconstruction_r3 import EXPECTED_BUNDLE_SHA256


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_tensor(a, b, label: str) -> dict:
    x, y = torch.as_tensor(a), torch.as_tensor(b)
    if x.shape != y.shape:
        return {"label": label, "shape_equal": False, "bitwise_equal": False,
                "shape_a": list(x.shape), "shape_b": list(y.shape),
                "mismatch_elements": None, "max_abs_difference": None}
    equal = torch.equal(x, y)
    if x.is_floating_point() or y.is_floating_point():
        diff = (x.to(torch.float64) - y.to(torch.float64)).abs()
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        mismatch = int((x != y).sum().item())
    else:
        diff = (x.to(torch.int64) - y.to(torch.int64)).abs()
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        mismatch = int((x != y).sum().item())
    return {"label": label, "shape_equal": True, "bitwise_equal": bool(equal),
            "shape": list(x.shape), "mismatch_elements": mismatch,
            "max_abs_difference": max_diff, "dtype_a": str(x.dtype), "dtype_b": str(y.dtype)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, help="Existing frozen R2 observation bundle")
    p.add_argument("--output", required=True, help="New audit JSON path; must not exist")
    p.add_argument("--require-frozen-hash", action="store_true", default=True)
    a = p.parse_args()
    bundle_path, output = Path(a.bundle).resolve(), Path(a.output).resolve()
    if not bundle_path.is_file():
        raise FileNotFoundError(bundle_path)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    before = sha256_file(bundle_path)
    if a.require_frozen_hash and before.lower() != EXPECTED_BUNDLE_SHA256.lower():
        raise RuntimeError(f"frozen bundle hash mismatch: {before}")
    started = time.perf_counter()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    channels = bundle.get("channels", {})
    if "v4_public" not in channels or "v5_compromised" not in channels:
        raise ValueError("bundle must contain v4_public and v5_compromised channels")
    v4, compromised = channels["v4_public"], channels["v5_compromised"]
    comparisons = []
    for split in ("train", "val", "test"):
        comparisons.append(compare_tensor(v4[f"{split}_obs"], compromised[f"{split}_obs"],
                                          f"{split}_observations"))
        comparisons.append(compare_tensor(v4[f"{split}_images"], compromised[f"{split}_images"],
                                          f"{split}_target_images"))
        ids4 = np.asarray(v4[f"{split}_ids"]).astype(str)
        ids5 = np.asarray(compromised[f"{split}_ids"]).astype(str)
        comparisons.append({
            "label": f"{split}_image_ids",
            "shape_equal": bool(ids4.shape == ids5.shape),
            "bitwise_equal": bool(np.array_equal(ids4, ids5)),
            "count": int(len(ids4)),
            "mismatch_elements": int(np.count_nonzero(ids4 != ids5)) if ids4.shape == ids5.shape else None,
        })
    all_obs_exact = all(
        item["bitwise_equal"] for item in comparisons
        if item["label"].endswith("_observations")
    )
    all_targets_aligned = all(
        item["bitwise_equal"] for item in comparisons
        if item["label"].endswith("_target_images") or item["label"].endswith("_image_ids")
    )
    after = sha256_file(bundle_path)
    report = {
        "schema": "mlpo-v5-compromised-equivalence-audit-v1",
        "status": "PASS" if all_obs_exact and all_targets_aligned and before == after else "FAIL",
        "bundle_path": str(bundle_path),
        "bundle_sha256_before": before,
        "bundle_sha256_after": after,
        "bundle_unchanged": before == after,
        "frozen_bundle_hash_verified": before.lower() == EXPECTED_BUNDLE_SHA256.lower(),
        "mathematical_relation": {
            "v4_residue": "(A s + e) mod 17",
            "v5_public_residue": "(A s + K + e) mod 17",
            "v5_compromised_unmask": "(v5_public_residue - K) mod 17",
            "expected_result": "exactly (A s + e) mod 17; not merely functionally equivalent",
        },
        "artifact_observation_tensors_bitwise_equal_all_splits": all_obs_exact,
        "artifact_ids_and_targets_aligned_all_splits": all_targets_aligned,
        "comparisons": comparisons,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "This verifies the frozen serialized bundle, not a new export and not the unavailable original run logs.",
            "A PASS establishes artifact-level equality for these channels only; it does not establish public-channel privacy or production key isolation.",
        ],
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output),
                      "bundle_unchanged": report["bundle_unchanged"],
                      "all_observation_tensors_bitwise_equal": all_obs_exact,
                      "all_ids_and_targets_aligned": all_targets_aligned}, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
