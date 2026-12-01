"""Validation-only Phase 2B statistics; no observation bundle or test access."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

SEEDS = (20261017, 20261018, 20261019)
CONDITIONS = ("v4_public", "v5_public")
CONTROLS = ("paired", "shuffled")
BUNDLE_SHA = "6ea7f6ce19512d96d2b7013f0eb132892f65648d390769373dedae9e737f0a62"

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_fit(root, condition, control, seed, expected_n=5000):
    stem = f"{condition}_{control}_{seed}"
    report = json.loads((root / f"{stem}.json").read_text(encoding="utf-8"))
    errors_path = root / f"{stem}_val_errors.json"
    errors = json.loads(errors_path.read_text(encoding="utf-8"))
    task = [condition, control, seed]
    if report.get("schema") != "mlpo-phase2b-film-fit-v1" or errors.get("schema") != "mlpo-phase2b-validation-errors-v1":
        raise ValueError(f"{stem}: schema mismatch")
    if report.get("task") != task or errors.get("task") != task:
        raise ValueError(f"{stem}: task mismatch")
    if report.get("bundle_sha256") != BUNDLE_SHA or errors.get("bundle_sha256") != BUNDLE_SHA:
        raise ValueError(f"{stem}: bundle mismatch")
    if report.get("benchmark_only") is not False or report.get("official_test_accessed") is not False or errors.get("official_test_accessed") is not False:
        raise ValueError(f"{stem}: invalid evaluation policy")
    if sha256(root / f"{stem}.pt") != report.get("checkpoint_sha256") or sha256(errors_path) != report.get("validation_errors_sha256"):
        raise ValueError(f"{stem}: artifact hash mismatch")
    ids = list(map(str, errors["val_ids"]))
    values = np.asarray(errors["per_image_mse"], dtype=np.float64)
    if len(ids) != expected_n or len(set(ids)) != expected_n or values.shape != (expected_n,):
        raise ValueError(f"{stem}: invalid validation IDs/count")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{stem}: invalid MSE values")
    if abs(values.mean() - float(errors["mean_mse"])) > 1e-8 or abs(values.mean() - float(report["metadata"]["best_validation_mse"])) > 1e-5:
        raise ValueError(f"{stem}: inconsistent MSE")
    return ids, values

def image_bootstrap_ci(image_differences, *, resamples=2000, seed=20261027):
    values = np.asarray(image_differences, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or resamples < 100:
        raise ValueError("invalid bootstrap input")
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for i in range(resamples):
        draws[i] = values[rng.integers(len(values), size=len(values))].mean()
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]

def analyze(root, *, resamples=2000, expected_n=5000):
    arrays, reference_ids = {}, None
    for condition in CONDITIONS:
        for control in CONTROLS:
            for seed in SEEDS:
                ids, values = read_fit(root, condition, control, seed, expected_n)
                if reference_ids is None:
                    reference_ids = ids
                if ids != reference_ids:
                    raise ValueError("cross-fit validation image IDs/order mismatch")
                arrays[condition, control, seed] = values
    summaries = {}
    for condition in CONDITIONS:
        for control in CONTROLS:
            means = [float(arrays[condition, control, seed].mean()) for seed in SEEDS]
            summaries[f"{condition}_{control}"] = {
                "mean_mse": float(np.mean(means)),
                "seed_means": dict(zip(map(str, SEEDS), means)),
                "seed_sd": float(np.std(means, ddof=1))}
    contrasts = {
        "v5_minus_v4_paired": lambda s: arrays["v5_public","paired",s] - arrays["v4_public","paired",s],
        "v4_shuffled_minus_paired": lambda s: arrays["v4_public","shuffled",s] - arrays["v4_public","paired",s],
        "v5_shuffled_minus_paired": lambda s: arrays["v5_public","shuffled",s] - arrays["v5_public","paired",s],
    }
    results = {}
    for index, (name, contrast) in enumerate(contrasts.items()):
        per_seed = {str(s): float(contrast(s).mean()) for s in SEEDS}
        per_image = np.mean(np.stack([contrast(s) for s in SEEDS]), axis=0)
        results[name] = {
            "mean": float(per_image.mean()),
            "seed_means": per_seed,
            "seed_sd": float(np.std(list(per_seed.values()), ddof=1)),
            "image_bootstrap_95pct_ci": image_bootstrap_ci(per_image, resamples=resamples, seed=20261027+index)}
    return {
        "schema": "mlpo-phase2b-validation-statistics-v1",
        "source": "12 verified validation-error files only; no official test or observation bundle",
        "validation_images": expected_n, "training_seeds": list(SEEDS),
        "bootstrap_resamples": resamples,
        "bootstrap_unit": "validation image identity, after averaging within-image contrast across seeds",
        "caveat": "Image bootstrap does not capture uncertainty across independently trained attackers; only three training seeds.",
        "summaries": summaries, "contrasts": results}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    a = p.parse_args()
    if a.output.exists():
        p.error("output exists; refusing overwrite")
    result = analyze(a.input_dir, resamples=a.bootstrap_resamples)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({"status":"PASS", "fits":12, "contrasts":result["contrasts"]}, indent=2))

if __name__ == "__main__":
    main()
