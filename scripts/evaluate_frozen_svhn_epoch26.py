import hashlib
import json
from pathlib import Path

import torch

from scripts.run_mlpo_stagec_recovery_v1 import (
    MatchedModel,
    evaluate,
)
from scripts.verified_recovery.verified_core import loaders

SEED = 20261017
EPOCH = 26

EXPECTED_SHA256 = (
    "4bcfe352cb16c9a60b1e32bb6695ff66c60f8eb7ea98bf96c3a2371c40fb449d"
)

ROOT = Path(
    "results_svhn_stagea_recovery_v1/"
    "training/svhn/mlpo/seed_20261017"
)

DATA_ROOT = (
    r"C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data"
)

CHECKPOINT_PATH = ROOT / "best.pt"
OUTPUT_PATH = ROOT / "frozen_epoch26_official_test.json"

assert CHECKPOINT_PATH.is_file(), "Frozen checkpoint missing"
assert not OUTPUT_PATH.exists(), (
    "Official test result already exists. Refusing to overwrite."
)

digest = hashlib.sha256(
    CHECKPOINT_PATH.read_bytes()
).hexdigest()

assert digest == EXPECTED_SHA256, (
    f"Checkpoint SHA256 mismatch: {digest}"
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True,
)

assert checkpoint["epoch"] == EPOCH
assert checkpoint["seed"] == SEED
assert checkpoint["dataset"] == "svhn"
assert checkpoint["method"] == "mlpo"

assert torch.cuda.is_available(), "CUDA GPU unavailable"

device = torch.device("cuda:0")

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

model = MatchedModel("mlpo")

model.load_state_dict(
    checkpoint["state_dict"],
    strict=True,
)

model = model.to(device)
model.eval()

_, _, test_loader, metadata = loaders(
    "svhn",
    DATA_ROOT,
    SEED,
    128,
    workers=0,
    download=False,
)

assert test_loader is not None
assert len(test_loader.dataset) == 26032

# Match the training runner's validation noise seed.
noise_seed = SEED + 100000

metrics = evaluate(
    model,
    test_loader,
    device,
    noise_seed,
)

assert metrics["evaluated_images"] == 26032

result = {
    "status": "OFFICIAL_TEST_COMPLETE",
    "dataset": "svhn",
    "split": "official_test",
    "method": "mlpo",
    "seed": SEED,
    "checkpoint_epoch": EPOCH,
    "checkpoint_sha256": digest,
    "validation_accuracy_pct": checkpoint["validation"]["accuracy_pct"],
    "test_accuracy_pct": metrics["accuracy_pct"],
    "test_cross_entropy": metrics["cross_entropy"],
    "evaluated_images": metrics["evaluated_images"],
    "noise_seed": noise_seed,
    "training_performed": False,
    "checkpoint_selection_modified": False,
}

# Atomic creation without overwriting an existing report.
with OUTPUT_PATH.open("x", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

assert hashlib.sha256(
    CHECKPOINT_PATH.read_bytes()
).hexdigest() == EXPECTED_SHA256

print("\n=== FROZEN SVHN OFFICIAL TEST ===")
print(json.dumps(result, indent=2))
print("\nFrozen checkpoint integrity verified.")
print("No model weights modified.")
