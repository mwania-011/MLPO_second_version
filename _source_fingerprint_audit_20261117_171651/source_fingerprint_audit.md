# MLPO-v5 Source-Artifact Fingerprint Audit

- **Overall status:** PASS
- **Timestamp (UTC):** 2026-11-17T08:16:56.708024+00:00
- **Source revision:** 53c7970d3cdbdb407a052f764db5f58e5b673745
- **Receiver report:** `C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub\results_v5\receiver_equivalence\run_20261025_seed20261025\receiver_equivalence.json`
- **Frozen checkpoint:** `C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\results_stage_c_adapter_tanh_T2_20261024\seed_20261017\stage_c\best.pt`
- **Checkpoint SHA-256:** `8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74`
- **CIFAR-10 data root:** `C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data`
- **Matrix seed:** 71017

## Fingerprint comparison

| Artifact / field | Expected from original report | Recomputed from source | Status |
|---|---|---|---|
| projection_matrix_sha256_int64_cpu | `1da62cb95291f29bc10243788f8d744b23eea7b1bb81d538cc5369610e9d19c7` | `1da62cb95291f29bc10243788f8d744b23eea7b1bb81d538cc5369610e9d19c7` | **PASS** |
| raw_images_sha256 | `f9b1e2130bab680db56eb06d886f7f1ad0f1183907ceff4659d1735c890f5b04` | `f9b1e2130bab680db56eb06d886f7f1ad0f1183907ceff4659d1735c890f5b04` | **PASS** |
| labels_sha256 | `cbb7365de8ed11f05cc4c3a1e7f78144127c5e851efd83762fb18202461230bb` | `cbb7365de8ed11f05cc4c3a1e7f78144127c5e851efd83762fb18202461230bb` | **PASS** |
| combined_sha256 | `e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304` | `e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304` | **PASS** |

## Individual checks

| Check | Status | Detail |
|---|---|---|
| receiver_report_exists | **PASS** | C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub\results_v5\receiver_equivalence\run_20261025_seed20261025\receiver_equivalence.json |
| checkpoint_exists | **PASS** | C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\results_stage_c_adapter_tanh_T2_20261024\seed_20261017\stage_c\best.pt |
| dataset_root_exists | **PASS** | C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data |
| report_is_object | **PASS** | Top-level JSON object |
| report_has_checkpoint_sha256_before | **PASS** | Required field checkpoint_sha256_before |
| report_has_checkpoint_sha256_after | **PASS** | Required field checkpoint_sha256_after |
| report_has_projection_matrix | **PASS** | Required field projection_matrix |
| report_has_dataset_fingerprint_before | **PASS** | Required field dataset_fingerprint_before |
| report_has_dataset_fingerprint_after | **PASS** | Required field dataset_fingerprint_after |
| checkpoint_hash_matches_report_before | **PASS** | expected=8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74 actual=8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74 |
| checkpoint_hash_matches_report_after | **PASS** | expected=8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74 actual=8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74 |
| checkpoint_is_object | **PASS** | Loaded checkpoint is a dictionary |
| checkpoint_config_exists | **PASS** | Embedded config dictionary |
| checkpoint_model_state_exists | **PASS** | Embedded model state dictionary |
| checkpoint_is_stage_c | **PASS** | stage='C' |
| checkpoint_matrix_seed_exists | **PASS** | matrix_seed present |
| report_matrix_is_object | **PASS** | projection_matrix object |
| matrix_seed_matches_report | **PASS** | checkpoint=71017; report=71017 |
| report_matrix_shape | **PASS** | shape=[64, 64] |
| report_matrix_dtype | **PASS** | dtype='torch.int64' |
| report_modulus | **PASS** | q=17 |
| checkpoint_matrix_exists | **PASS** | model['operator.A'] is a tensor |
| checkpoint_matrix_dtype | **PASS** | dtype=torch.int64 |
| checkpoint_matrix_shape | **PASS** | shape=[64, 64] |
| matrix_elementwise_matches_seed | **PASS** | Checkpoint operator.A equals historical torch.randint(seed, q, (64,64), int64) matrix |
| matrix_hash_matches_report | **PASS** | expected='1da62cb95291f29bc10243788f8d744b23eea7b1bb81d538cc5369610e9d19c7'; actual=1da62cb95291f29bc10243788f8d744b23eea7b1bb81d538cc5369610e9d19c7 |
| cifar10_test_count | **PASS** | examples=10000 |
| report_dataset_fingerprints_are_objects | **PASS** | before/after fingerprints are objects |
| report_dataset_fingerprints_unchanged | **PASS** | Before and after dataset fingerprints are identical |
| dataset_count_matches | **PASS** | 10000 |
| dataset_image_shape | **PASS** | [10000, 32, 32, 3] |
| dataset_image_dtype | **PASS** | uint8 |
| dataset_raw_images_sha256_matches_report | **PASS** | expected='f9b1e2130bab680db56eb06d886f7f1ad0f1183907ceff4659d1735c890f5b04'; actual=f9b1e2130bab680db56eb06d886f7f1ad0f1183907ceff4659d1735c890f5b04 |
| dataset_labels_sha256_matches_report | **PASS** | expected='cbb7365de8ed11f05cc4c3a1e7f78144127c5e851efd83762fb18202461230bb'; actual=cbb7365de8ed11f05cc4c3a1e7f78144127c5e851efd83762fb18202461230bb |
| dataset_combined_sha256_matches_report | **PASS** | expected='e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304'; actual=e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304 |

## Interpretation and limitations

This audit checks artifact provenance only. A PASS does not establish production privacy, harden the Python session/key boundary, or prevent the direct V4 receiver-path bypass. The original receiver-equivalence JSON and checkpoint are opened read-only; this audit writes only its new output files.
