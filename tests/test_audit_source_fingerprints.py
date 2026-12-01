import hashlib
import numpy as np
import pytest
import torch

from mlpo_v5.audit_source_fingerprints import (
    AuditFailure,
    canonical_matrix_sha256,
    dataset_fingerprints,
    digest_matches,
    regenerate_matrix,
)


class TinyCIFARLike:
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets

    def __len__(self):
        return len(self.targets)


def test_dataset_fingerprints_match_canonical_bytes():
    pixels = np.arange(2 * 2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 2, 3)
    labels = [3, 7]
    ds = TinyCIFARLike(pixels, labels)
    result = dataset_fingerprints(ds)
    image_bytes = np.ascontiguousarray(pixels, dtype=np.uint8).tobytes()
    label_bytes = np.ascontiguousarray(np.asarray(labels, dtype=np.int64)).tobytes()
    assert result["raw_images_sha256"] == hashlib.sha256(image_bytes).hexdigest()
    assert result["labels_sha256"] == hashlib.sha256(label_bytes).hexdigest()
    assert result["combined_sha256"] == hashlib.sha256(image_bytes + label_bytes).hexdigest()


@pytest.mark.parametrize("field", ["raw_images_sha256", "labels_sha256", "combined_sha256"])
def test_corrupted_dataset_fingerprint_is_detectable(field):
    pixels = np.zeros((1, 32, 32, 3), dtype=np.uint8)
    ds = TinyCIFARLike(pixels, [0])
    actual = dataset_fingerprints(ds)
    expected = dict(actual)
    expected[field] = "0" * 64 if actual[field] != "0" * 64 else "1" * 64
    assert expected[field] != actual[field]
    assert not digest_matches(expected[field], actual[field])
    assert digest_matches(actual[field], actual[field])


def test_regenerated_matrix_is_deterministic_and_int64():
    first = regenerate_matrix(71017)
    second = regenerate_matrix(71017)
    assert first.dtype == torch.int64
    assert list(first.shape) == [64, 64]
    assert torch.equal(first, second)
    assert int(first.min()) >= 0 and int(first.max()) < 17


def test_matrix_hash_rejects_wrong_dtype():
    with pytest.raises(AuditFailure, match="must be torch.int64"):
        canonical_matrix_sha256(torch.zeros((64, 64), dtype=torch.int32))


def test_matrix_hash_changes_when_element_corrupted():
    matrix = regenerate_matrix(71017)
    original = canonical_matrix_sha256(matrix)
    corrupted = matrix.clone()
    corrupted[0, 0] = (corrupted[0, 0] + 1) % 17
    assert canonical_matrix_sha256(corrupted) != original


def test_digest_comparison_fails_closed_on_malformed_expected_hash():
    actual = "a" * 64
    assert digest_matches(actual, actual)
    assert not digest_matches("a" * 65, actual)
    assert not digest_matches("A" * 64, actual)
    assert not digest_matches(None, actual)
