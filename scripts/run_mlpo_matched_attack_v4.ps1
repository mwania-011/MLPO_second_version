param(
 [string]$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',
 [int]$Epochs = 40,
 [int]$Steps = 300,
 [int]$MaxEval = 512
)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH="$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$source=Join-Path $Repo 'outputs\mlpo_v5_real_multirelease_20261028.pt'
$manifest=Join-Path $Repo 'outputs\mlpo_v5_class_aware_audit_20261028.json'
$sidecar=Join-Path $Repo 'outputs\mlpo_unprotected_aligned_v4.pt'
$stageA=Join-Path $Repo '..\MLPO-v4-GitHub\results\seed_20261017\stage_a\best.pt'
$stageC=Join-Path $Repo '..\MLPO-v4-GitHub\results_stage_c_adapter_tanh_T2_20261024\seed_20261017\stage_c\best.pt'
foreach($f in @($source,$manifest,$stageA,$stageC,'scripts\export_unprotected_sidecar_v4.py','scripts\mlpo_attack_resistance_matched_v2.py','scripts\mlpo_matched_attack_summary_v2.py')){if(-not(Test-Path $f)){throw "Required file missing: $f"}}
& python -c "import torch; assert torch.cuda.is_available(); print('GPU:',torch.cuda.get_device_name(0))"
if($LASTEXITCODE -ne 0){throw 'CUDA unavailable'}
if(-not(Test-Path $sidecar)){
 Write-Host 'Exporting real frozen 64D pre-quantization adapter features for exact observation IDs...'
 & python -u -m scripts.export_unprotected_sidecar_v4 --source $source --stage-a $stageA --stage-c $stageC --output $sidecar --device cuda
 if($LASTEXITCODE -ne 0){throw 'Unprotected sidecar export failed'}
}
$out=Join-Path $Repo ('results_mlpo_matched_attack_v4_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
@{source=$source;sidecar=$sidecar;manifest=$manifest;conditions=@('unprotected','v5_public','known_mask');epochs=$Epochs;steps=$Steps;max_eval=$MaxEval;official_test_accessed=$false;unprotected_observation_count=1;protected_release_count=10} | ConvertTo-Json | Set-Content (Join-Path $out 'campaign.json')
foreach($attack in @('gan','gradient')){
 foreach($condition in @('unprotected','v5_public','known_mask')){
  foreach($seed in @(20261018,20261019,20261020)){
   Write-Host "=== $attack $condition seed=$seed ===" -ForegroundColor Cyan
   & python -u -m scripts.mlpo_attack_resistance_matched_v2 --source $source --unprotected-sidecar $sidecar --manifest $manifest --output-dir $out --attack $attack --condition $condition --releases 10 --seed $seed --epochs $Epochs --steps $Steps --max-eval $MaxEval --batch-size 64 --device cuda
   if($LASTEXITCODE -ne 0){throw "Failed: $attack $condition seed=$seed. Partial results: $out"}
  }
 }
}
& python -u -m scripts.mlpo_matched_attack_summary_v2 --directory $out
if($LASTEXITCODE -ne 0){throw 'Summary failed'}
Write-Host "COMPLETED: $out" -ForegroundColor Green
