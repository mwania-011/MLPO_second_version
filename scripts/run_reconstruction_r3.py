"""R3 runner: strict integrity/preflight by default; training requires explicit opt-in."""
from __future__ import annotations
import argparse, hashlib, json, time, platform
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from security_evaluation.reconstruction_r3 import (
    R3_CHANNELS, R3_SEEDS, EXPECTED_BUNDLE_SHA256, EXPECTED_STAGE_A_SHA256,
    EXPECTED_STAGE_C_SHA256, EXPECTED_OPERATOR, validate_r3_bundle, train_one,
    predict_batched, metric_summary, build_decoder, paired_bootstrap_summary,
    select_seed_by_validation,
)
from security_evaluation.reconstruction_r3_recovery import (
    RECOVERY_VERSION, atomic_json, canonical_hash, load_epoch_checkpoint,
    train_resumable, transition_manifest, validate_resume_directory,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    actual = sha256(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def load_lpips():
    import lpips
    return lpips.LPIPS(net="alex", pretrained=True, verbose=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--stage-a-checkpoint", required=True)
    p.add_argument("--stage-c-checkpoint", required=True)
    p.add_argument("--config", default="configs/reconstruction_r3.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--validation-only", action="store_true",
                   help="train/select on train and validation only; never evaluate official test")
    p.add_argument("--execute-training", action="store_true",
                   help="explicitly opt in to full GPU training; omitted means preflight only")
    p.add_argument("--resume", action="store_true",
                   help="resume an existing incomplete R3 run; never starts a new run")
    args = p.parse_args()

    cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if cfg.get("attacker_seeds") != list(R3_SEEDS):
        raise RuntimeError("seed list differs from the preregistered R3 seeds")
    if cfg.get("max_epochs") != 40 or cfg.get("batch_size") != 128:
        raise RuntimeError("R3 fixed budget requires max_epochs=40 and batch_size=128")
    if cfg.get("operator_specification") != EXPECTED_OPERATOR:
        raise RuntimeError("R3 config operator specification mismatch")
    if cfg.get("bootstrap_replicates") != 5000 or cfg.get("bootstrap_seed") != 20261017:
        raise RuntimeError("R3 paired bootstrap requires 5000 replicates and seed 20261017")
    if cfg.get("primary_paired_metrics") != ["mse", "psnr_db", "ssim", "lpips_alex"]:
        raise RuntimeError("R3 primary paired metric list differs from the fixed protocol")
    if cfg.get("channels") != list(R3_CHANNELS):
        raise RuntimeError("R3 config channel list mismatch")

    bundle_path = Path(args.bundle).resolve()
    stage_a = Path(args.stage_a_checkpoint).resolve()
    stage_c = Path(args.stage_c_checkpoint).resolve()
    bundle_hash = require_hash(bundle_path, EXPECTED_BUNDLE_SHA256, "frozen R2 observation bundle")
    stage_a_hash = require_hash(stage_a, EXPECTED_STAGE_A_SHA256, "Stage A checkpoint")
    stage_c_hash = require_hash(stage_c, EXPECTED_STAGE_C_SHA256, "Stage C checkpoint")

    # Prevent output writes outside a fresh results_r3 subdirectory.
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    else:
        out = out.resolve()
    results_root = (ROOT / "results_r3").resolve()
    if out == results_root or results_root not in out.parents:
        raise RuntimeError(f"output must be a new child directory of {results_root}")
    manifest_path = out / "run_manifest.json"
    if args.resume:
        prior_manifest = validate_resume_directory(out)
    elif out.exists():
        raise FileExistsError(f"refusing existing output directory: {out}")

    if args.execute_training and not args.validation_only:
        raise RuntimeError("official-test evaluation is LOCKED; training requires --validation-only")

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    provenance = validate_r3_bundle(bundle)
    if provenance["stage_a_checkpoint_sha256"] != stage_a_hash:
        raise RuntimeError("bundle Stage A checkpoint provenance mismatch")
    if provenance["protected_checkpoint_sha256"] != stage_c_hash:
        raise RuntimeError("bundle Stage C checkpoint provenance mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; R3 does not fall back to CPU")
    device = "cuda"
    # Synthetic model-shape gate runs before any output directory is created.
    dims = {k: int(torch.as_tensor(bundle["channels"][k]["train_obs"]).shape[1]) for k in R3_CHANNELS}
    if len(set(dims.values())) != 1:
        raise RuntimeError("all R3 channels must have matching observation dimensionality")
    parameter_counts = {}
    for arch in cfg["architectures"]:
        model = build_decoder(arch, next(iter(dims.values()))).to(device)
        parameter_counts[arch] = sum(int(p.numel()) for p in model.parameters())
        xb = torch.zeros(2, next(iter(dims.values())), device=device)
        y = model(xb)
        if tuple(y.shape) != (2, 3, 32, 32) or not torch.isfinite(y).all():
            raise RuntimeError(f"synthetic forward check failed for {arch}")
        loss = y.square().mean()
        loss.backward()
        if not all(param.grad is None or torch.isfinite(param.grad).all() for param in model.parameters()):
            raise RuntimeError(f"synthetic backward check failed for {arch}")
        del model, xb, y, loss
        torch.cuda.empty_cache()

    estimated_checkpoint_bytes_per_attacker = {
        arch: int(parameter_counts[arch] * 16 + 5 * 1024 * 1024) for arch in cfg["architectures"]
    }
    estimated_total_checkpoint_bytes = sum(estimated_checkpoint_bytes_per_attacker[a] *
                                           len(R3_SEEDS) * len(R3_CHANNELS) for a in cfg["architectures"])
    config_sha256 = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    experiment_identity = {
        "config_sha256": config_sha256, "bundle_sha256": bundle_hash,
        "stage_a_sha256": stage_a_hash, "stage_c_sha256": stage_c_hash,
        "recovery_version": RECOVERY_VERSION,
        "code_revision": "3de2db4d2cfdc7606ab14830eda4c07f3ce39db7+patch2-compatible-v1",
        "source_revision": provenance["source_revision"],
        "bundle_provenance_sha256": canonical_hash(provenance),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(), "architectures": cfg["architectures"],
        "conditions": cfg["channels"], "attacker_seeds": cfg["attacker_seeds"],
        "max_epochs": cfg["max_epochs"], "batch_size": cfg["batch_size"],
        "optimizer": cfg["optimizer"], "learning_rate": cfg["learning_rate"],
        "operator_specification": cfg["operator_specification"],
    }
    if args.resume and prior_manifest.get("experiment_identity") != experiment_identity:
        raise RuntimeError("resume experiment identity mismatch; config, frozen inputs, code version, or runtime differs")

    print(json.dumps({
        "status": "PREFLIGHT_PASS",
        "training_started": False,
        "bundle_sha256": bundle_hash,
        "stage_a_sha256": stage_a_hash,
        "stage_c_sha256": stage_c_hash,
        "device": torch.cuda.get_device_name(0),
        "output_dir": str(out),
        "observation_dimensions": dims,
        "architectures": cfg["architectures"],
        "seeds": cfg["attacker_seeds"],
        "parameter_counts": parameter_counts,
        "estimated_checkpoint_bytes_per_attacker": estimated_checkpoint_bytes_per_attacker,
        "estimated_total_checkpoint_bytes": estimated_total_checkpoint_bytes,
    }, indent=2))
    if not args.execute_training:
        print("STOP: preflight only. Re-run with --execute-training only after explicit review.")
        return

    # Output creation is delayed until all integrity and CUDA shape checks pass.
    before_hashes = {"bundle": sha256(bundle_path), "stage_a": sha256(stage_a), "stage_c": sha256(stage_c)}
    if before_hashes != {"bundle": bundle_hash, "stage_a": stage_a_hash, "stage_c": stage_c_hash}:
        raise RuntimeError("frozen inputs changed after preflight")
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        manifest = {"schema": "mlpo-r3-run-manifest-v1", "status": "INCOMPLETE",
                    "experiment_identity": experiment_identity, "created_at": time.time(), "runs": {},
                    "parameter_counts": parameter_counts,
                    "estimated_checkpoint_bytes_per_attacker": estimated_checkpoint_bytes_per_attacker,
                    "estimated_total_checkpoint_bytes": estimated_total_checkpoint_bytes}
        for condition in R3_CHANNELS:
            for arch in cfg["architectures"]:
                for seed in R3_SEEDS:
                    key = f"{condition}|{arch}|{seed}"
                    manifest["runs"][key] = {"state": "PENDING", "condition": condition,
                                             "architecture": arch, "seed": seed, "timestamps": {}}
        atomic_json(manifest_path, manifest)
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        lpips_model = load_lpips().to(device).eval() if cfg.get("lpips_alex", True) else None
    except Exception as exc:
        raise RuntimeError(f"LPIPS-AlexNet unavailable; refusing partial confirmatory run: {exc}") from exc
    ch0 = bundle["channels"]["v4_public"]
    train_images = torch.as_tensor(ch0["train_images"])
    val_images = torch.as_tensor(ch0["val_images"])
    start_all = time.perf_counter()
    result = {
        "schema": "mlpo-reconstruction-r3-v1", "status": "RUNNING",
        "bundle_sha256": bundle_hash, "stage_a_sha256": stage_a_hash,
        "stage_c_sha256": stage_c_hash, "operator": provenance["operator"],
        "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "config": cfg,
        "conditions": {}, "image_prior": {}, "paired_v5_public_minus_v4_public": {},
        "selection_protocol": {
            "criterion": "minimum validation MSE", "tie_break": "lowest integer seed ID",
            "test_access_during_selection": False,
            "test_inference": "only after every condition/architecture/seed selection is finalized",
            "secondary_across_seed_test_metrics": False,
        },
    }

    # Phase 1: one active attacker model at a time; recover each seed from its epoch checkpoint.
    for condition in R3_CHANNELS:
        c = bundle["channels"][condition]
        tx, vx = (torch.as_tensor(c[f"{split}_obs"]) for split in ("train", "val"))
        for arch in cfg["architectures"]:
            for seed in R3_SEEDS:
                key = f"{condition}|{arch}|{seed}"
                item = manifest["runs"][key]
                checkpoint = out / "attacks" / condition / arch / f"seed_{seed}" / "epoch_checkpoint.pt"
                meta_path = checkpoint.parent / "metadata.json"
                identity = {
                    **experiment_identity, "condition": condition, "architecture": arch, "seed": seed,
                    "epoch_budget": cfg["max_epochs"], "optimizer": cfg["optimizer"],
                    "batch_size": cfg["batch_size"], "learning_rate": cfg["learning_rate"],
                    "training_config_sha256": config_sha256,
                }
                if item["state"] in {"TRAINED", "SELECTED", "EVALUATED", "COMPLETED"}:
                    if not checkpoint.is_file() or not meta_path.is_file():
                        raise RuntimeError(f"manifest says {key} is trained but its checkpoint/metadata is missing")
                    load_epoch_checkpoint(checkpoint, expected_identity=identity)
                    continue
                has_checkpoint = checkpoint.is_file()
                if args.resume and item["state"] in {"RUNNING", "INTERRUPTED"} and not has_checkpoint:
                    raise RuntimeError(f"cannot resume {key}: manifest indicates progress but checkpoint is missing")
                transition_manifest(manifest, key, "RUNNING", checkpoint_path=str(checkpoint.relative_to(out)))
                atomic_json(manifest_path, manifest)
                t0 = time.perf_counter()
                try:
                    model, meta = train_resumable(
                        arch, tx, train_images, vx, val_images, device=device, seed=seed,
                        epochs=cfg["max_epochs"], batch_size=cfg["batch_size"],
                        learning_rate=cfg["learning_rate"], checkpoint_path=checkpoint,
                        identity=identity, resume=bool(args.resume and has_checkpoint))
                    meta["runtime_seconds_this_invocation"] = time.perf_counter() - t0
                    meta["condition"], meta["architecture"] = condition, arch
                    atomic_json(meta_path, meta)
                    transition_manifest(manifest, key, "TRAINED",
                                        selected_epoch=meta["selected_epoch"],
                                        selected_val_mse=meta["selected_val_mse"],
                                        checkpoint_path=str(checkpoint.relative_to(out)),
                                        metadata_path=str(meta_path.relative_to(out)),
                                        checkpoint_size_bytes=checkpoint.stat().st_size)
                    atomic_json(manifest_path, manifest)
                    del model
                    torch.cuda.empty_cache()
                except Exception:
                    if manifest["runs"][key]["state"] == "RUNNING":
                        transition_manifest(manifest, key, "INTERRUPTED",
                                            checkpoint_path=str(checkpoint.relative_to(out)))
                        atomic_json(manifest_path, manifest)
                    raise

    # Persist all nine decisions before touching official test observations or targets.
    selection_path = out / "selection.json"
    if selection_path.exists():
        selection_doc = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection_doc.get("experiment_identity_hash") != canonical_hash(experiment_identity):
            raise RuntimeError("persisted selection does not match this experiment identity")
        if selection_doc.get("finalized_before_any_test_inference") is not True:
            raise RuntimeError("persisted selection lacks the pre-test finalization marker")
        for condition in R3_CHANNELS:
            for arch in cfg["architectures"]:
                candidates = []
                for seed in R3_SEEDS:
                    meta_path = out / "attacks" / condition / arch / f"seed_{seed}" / "metadata.json"
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    candidates.append({"seed": seed, "selected_epoch": meta["selected_epoch"],
                                       "selected_val_mse": meta["selected_val_mse"]})
                expected_idx = select_seed_by_validation(candidates)
                expected = candidates[expected_idx]
                saved = selection_doc.get("selections", {}).get(condition, {}).get(arch, {})
                if (int(saved.get("selected_seed", -1)) != int(expected["seed"])
                        or int(saved.get("selected_epoch", -1)) != int(expected["selected_epoch"])
                        or float(saved.get("selected_val_mse", float("nan"))) != float(expected["selected_val_mse"])):
                    raise RuntimeError(f"persisted validation selection mismatch for {condition}/{arch}")
    else:
        selection_doc = {"experiment_identity_hash": canonical_hash(experiment_identity),
                         "criterion": "minimum validation MSE", "tie_break": "lowest integer seed ID",
                         "finalized_before_any_test_inference": True, "selections": {}}
        for condition in R3_CHANNELS:
            selection_doc["selections"][condition] = {}
            for arch in cfg["architectures"]:
                candidates = []
                for seed in R3_SEEDS:
                    meta_path = out / "attacks" / condition / arch / f"seed_{seed}" / "metadata.json"
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    candidates.append({"seed": seed, "selected_epoch": meta["selected_epoch"],
                                       "selected_val_mse": meta["selected_val_mse"],
                                       "history": meta["history"],
                                       "checkpoint_path": str((out / "attacks" / condition / arch /
                                                               f"seed_{seed}" / "epoch_checkpoint.pt").relative_to(out))})
                selected_idx = select_seed_by_validation(candidates)
                winner = candidates[selected_idx]
                selection_doc["selections"][condition][arch] = {
                    "selected_seed": int(winner["seed"]), "selected_epoch": int(winner["selected_epoch"]),
                    "selected_val_mse": float(winner["selected_val_mse"]),
                    "validation_scores": [
                        {"seed": int(x["seed"]), "selected_epoch": int(x["selected_epoch"]),
                         "selected_val_mse": float(x["selected_val_mse"])}
                        for x in sorted(candidates, key=lambda x: int(x["seed"]))],
                    "candidate_validation_results": [
                        {"seed": int(x["seed"]), "selected_epoch": int(x["selected_epoch"]),
                         "selected_val_mse": float(x["selected_val_mse"]), "history": x["history"]}
                        for x in sorted(candidates, key=lambda x: int(x["seed"]))],
                    "checkpoint_path": winner["checkpoint_path"],
                }
        atomic_json(selection_path, selection_doc)
    result["selection_protocol"]["all_decisions_finalized_before_test_inference"] = True
    manifest["selection_path"] = str(selection_path.relative_to(out))
    manifest["selection_finalized_at"] = time.time()
    atomic_json(manifest_path, manifest)
    for condition in R3_CHANNELS:
        for arch in cfg["architectures"]:
            selected_seed = int(selection_doc["selections"][condition][arch]["selected_seed"])
            key = f"{condition}|{arch}|{selected_seed}"
            if manifest["runs"][key]["state"] == "TRAINED":
                transition_manifest(manifest, key, "SELECTED", selected_seed=selected_seed,
                                    selected_epoch=selection_doc["selections"][condition][arch]["selected_epoch"])
    atomic_json(manifest_path, manifest)

    if args.validation_only:
        manifest["status"] = "VALIDATION_COMPLETE_OFFICIAL_TEST_LOCKED"
        manifest["validation_completed_at"] = time.time()
        manifest["official_test_accessed_by_runner"] = False
        atomic_json(manifest_path, manifest)
        print(json.dumps({"status":"VALIDATION_COMPLETE_OFFICIAL_TEST_LOCKED",
                          "selection_path":str(selection_path),
                          "official_test_evaluation":False,
                          "output_dir":str(out)},indent=2))
        return

    # Explicit fail-closed gate: this runner has no official-test authorization interface.
    raise RuntimeError("official-test evaluation remains LOCKED")

    # Phase 2: official test tensors are first accessed only after selection.json is durable.
    test_ids = np.asarray(bundle["channels"]["v4_public"]["test_ids"]).astype(str)
    if len(test_ids) != 10000 or len(np.unique(test_ids)) != 10000:
        raise RuntimeError("official test IDs must be 10000 unique IDs")
    test_images = torch.as_tensor(ch0["test_images"])
    ids5 = np.asarray(bundle["channels"]["v5_public"]["test_ids"]).astype(str)
    if not np.array_equal(test_ids, ids5):
        raise RuntimeError("v4_public and v5_public test IDs differ in order")
    eval_dir = out / "evaluations"
    for condition in R3_CHANNELS:
        c = bundle["channels"][condition]
        test_obs = torch.as_tensor(c["test_obs"])
        result["conditions"][condition] = {}
        for arch in cfg["architectures"]:
            selected = selection_doc["selections"][condition][arch]
            eval_path = eval_dir / condition / f"{arch}.json"
            if eval_path.is_file():
                evaluated = json.loads(eval_path.read_text(encoding="utf-8"))
            else:
                seed = int(selected["selected_seed"])
                checkpoint = out / selected["checkpoint_path"]
                identity = {
                    **experiment_identity, "condition": condition, "architecture": arch, "seed": seed,
                    "epoch_budget": cfg["max_epochs"], "optimizer": cfg["optimizer"],
                    "batch_size": cfg["batch_size"], "learning_rate": cfg["learning_rate"],
                    "training_config_sha256": config_sha256,
                }
                saved = load_epoch_checkpoint(checkpoint, expected_identity=identity)
                model = build_decoder(arch, int(torch.as_tensor(c["train_obs"]).shape[1])).to(device)
                model.load_state_dict(saved["best_model_state"], strict=True)
                model.eval()
                pred = predict_batched(model, test_obs, device)
                metrics, per_image = metric_summary(test_images, pred, device=device, lpips_model=lpips_model)
                evaluated = {
                    "candidate_validation_results": selected["candidate_validation_results"],
                    "selection": {k: selected[k] for k in ("selected_seed", "selected_epoch", "selected_val_mse",
                                                           "validation_scores")},
                    "selected_seed": seed, "selected_epoch": selected["selected_epoch"],
                    "selected_val_mse": selected["selected_val_mse"],
                    "selected_test_metrics": metrics,
                    "selected_per_image_metrics": {k: v.tolist() for k, v in per_image.items()},
                }
                atomic_json(eval_path, evaluated)
                del model, pred
                torch.cuda.empty_cache()
            key = f"{condition}|{arch}|{int(selected['selected_seed'])}"
            if manifest["runs"][key]["state"] == "SELECTED":
                transition_manifest(manifest, key, "EVALUATED", evaluation_path=str(eval_path.relative_to(out)))
                atomic_json(manifest_path, manifest)
            result["conditions"][condition][arch] = evaluated
    prior = train_images.mean(dim=0).clamp(0, 1)
    prior_pred = prior.unsqueeze(0).expand(len(test_images), -1, -1, -1)
    prior_summary, prior_per_image = metric_summary(test_images, prior_pred, device=device, lpips_model=lpips_model)
    result["image_prior"] = {
        "description": "unconditional per-pixel mean computed from training targets only; no observations or labels",
        "metrics": prior_summary, "per_image_metrics": {k: v.tolist() for k, v in prior_per_image.items()},
    }
    result["paired_v5_public_minus_v4_public"] = {}
    for ai, arch in enumerate(cfg["architectures"]):
        v4 = result["conditions"]["v4_public"][arch]["selected_per_image_metrics"]
        v5 = result["conditions"]["v5_public"][arch]["selected_per_image_metrics"]
        paired = {}
        for mi, metric in enumerate(("mse", "psnr_db", "ssim", "lpips_alex")):
            paired[metric] = paired_bootstrap_summary(
                test_ids, ids5, v4[metric], v5[metric],
                seed=int(cfg["bootstrap_seed"]) + ai * 10 + mi,
                replicates=cfg["bootstrap_replicates"], metric_name=metric)
        result["paired_v5_public_minus_v4_public"][arch] = paired
    result["runtime_seconds_total"] = time.perf_counter() - start_all
    result["status"] = "PASS"
    after_hashes = {"bundle": sha256(bundle_path), "stage_a": sha256(stage_a), "stage_c": sha256(stage_c)}
    if after_hashes != before_hashes:
        raise RuntimeError("frozen inputs changed during R3")
    atomic_json(out / "configuration.json", cfg)
    atomic_json(out / "integrity_after.json", after_hashes)
    atomic_json(out / "results.json", result)
    for run_key, run_item in manifest["runs"].items():
        if run_item["state"] in {"TRAINED", "EVALUATED"}:
            transition_manifest(manifest, run_key, "COMPLETED")
    manifest["status"] = "COMPLETED"
    manifest["completed_at"] = time.time()
    atomic_json(manifest_path, manifest)
    print(json.dumps({"status": "PASS", "output_dir": str(out), "training_started": True}, indent=2))


if __name__ == "__main__":
    main()
