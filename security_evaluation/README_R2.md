# MLPO R2 reconstruction evaluation

R2 adds attacker-only reconstruction evaluation to the existing mwania-011/MLPO-v4 repository. It does not retrain the classifier, modify target checkpoints, change the MLPO operator, or overwrite prior experiment directories.

## Status and scientific guardrails

- security_evaluation/reconstruction_r2.py contains MLP and convolutional attackers, a pixel-mean image prior, MSE/PSNR/windowed SSIM, image-level bootstrap intervals, paired comparisons, per-image arrays, and a deterministic reconstruction grid.
- scripts/run_reconstruction_r2.py requires CUDA and a provenance-bearing observation bundle. It fails closed if checkpoint hashes, operator settings, adapter transform, target range, or five channel descriptions are missing or inconsistent.
- The inspected repository source does not provide an audited V5 public-mask and compromised-mask observation exporter. This commit does not fabricate those observations. An authoritative exporter must generate the bundle and record exact channel semantics before R2 can execute.
- R1 numbers remain preliminary and are not imported as R2 measurements.
- The image-prior baseline is a pixel-wise training-set mean, not a learned generative prior. The optional class-conditional version is also a pixel-mean baseline.
- LPIPS is optional at runtime; missing package/weights are recorded as BLOCKED.
- Unit tests are synthetic contract tests, not checkpoint validation or evidence of privacy/security.

## Required observation bundle contract

The bundle is a torch.save dictionary with:

- channels: mapping containing exactly unprotected, v4_public, v5_public, v5_compromised, receiver_logits.
- Each channel has train_obs, val_obs, test_obs shaped [N,D]; train_images, val_images, test_images shaped [N,3,32,32] in raw RGB [0,1]; and matching train_ids, val_ids, test_ids. Optional labels may support the additional class-conditional pixel-mean baseline.
- provenance: stage_a_checkpoint_sha256, protected_checkpoint_sha256, operator, adapter_transform, model_input_normalization, metric_target_range, noise_policy, source_revision, and channel_semantics.

All five channel arrays must refer to identical image IDs and exact raw target tensors for each split. Train and validation images must come from the training partition; test images must be from the official test partition. Do not place labels, target latent states, sampled noise, or other ground-truth-only fields in attacker observations. Generate model inputs using the repository's existing normalization transform; convert metric targets to raw RGB [0,1]. The adapter transform must be h = b*tanh(h/(b*T)) with frozen b=1.0, T=2.0. Record actual noise generator and seeds in noise_policy.

The runner checks checkpoint hashes and core operator/adapter metadata. It cannot independently prove the truth of a bundle's channel semantics; exporter/source review remains part of the audit trail.

## Tests

From repository root:

```powershell
python -m pip install pytest
python -m pytest -q tests/test_reconstruction_r2.py
```

These tests are CPU-safe unit tests only. They do not execute the R2 experiment.

## GPU execution

First ensure the local environment has CUDA-enabled PyTorch, frozen checkpoints, CIFAR-10 files, and an audited exporter that writes the observation bundle described above. Do not train the classifier or download replacement checkpoints.

Verify GPU access:

```powershell
python -c "import torch; print('cuda_available=', torch.cuda.is_available()); print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); assert torch.cuda.is_available(), 'R2 requires CUDA'"
```

Install required packages in the existing project environment (LPIPS may require pre-cached AlexNet weights or permitted weight access):

```powershell
python -m pip install numpy matplotlib lpips
```

Then run only on CUDA, using a new, nonexistent result path:

```powershell
python scripts/run_reconstruction_r2.py `
  --bundle ".\results_r2\observation_bundle.pt" `
  --config ".\configs\reconstruction_r2.json" `
  --stage-a-checkpoint ".\results\seed_20261017\stage_a\best.pt" `
  --protected-checkpoint ".\results_stage_c_adapter_tanh_T2_20261024\seed_20261017\stage_c\best.pt" `
  --output-dir ".\results_r2\run_20261026_gpu01"
```

The command fails closed if CUDA is unavailable, if the output directory already exists, if checkpoint hashes mismatch, or if required provenance is missing. It does not generate the observation bundle: that step is intentionally blocked until the V4/V5 public and compromised observation functions are audited and connected. Do not interpret a blocked run as a security result.

## Outputs

Successful run outputs include results.json, per_image_metrics.npz, reconstruction_grid.png, configuration.json, and provenance.json. Keep generated images and results out of Git. Store only source, tests, configuration, and documentation in the repository.
