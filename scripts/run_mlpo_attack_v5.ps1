param([string]$Repo='C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',[switch]$Full,[int]$Epochs=40)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH="$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$source=Join-Path $Repo 'outputs\mlpo_v5_real_multirelease_balanced_20261028.pt'
$sidecar=Join-Path $Repo 'outputs\mlpo_unprotected_aligned_balanced_v5.pt'
foreach($p in @($source,'scripts\mlpo_attack_v5.py','scripts\export_unprotected_sidecar_v4.py')) {if(-not(Test-Path $p)){throw "Missing $p"}}
if(-not(Test-Path $sidecar)){
 $stageA=Join-Path $Repo '..\MLPO-v4-GitHub\results\seed_20261017\stage_a\best.pt'
 $stageC=Join-Path $Repo '..\MLPO-v4-GitHub\results_stage_c_adapter_tanh_T2_20261024\seed_20261017\stage_c\best.pt'
 & python -u -m scripts.export_unprotected_sidecar_v4 --source $source --stage-a $stageA --stage-c $stageC --output $sidecar --device cuda
 if($LASTEXITCODE -ne 0){throw 'Balanced sidecar export failed; no training started'}
}
# Preflight first: do not start GPU training if state-group splitting is inadequate.
& python -u -m scripts.mlpo_attack_v5 --source $source --sidecar $sidecar --output-dir 'unused' --condition unprotected --releases 10 --preflight --device cuda
if($LASTEXITCODE -ne 0){throw 'V5 preflight failed. No training started.'}
if(-not $Full){Write-Host 'PREFLIGHT PASSED. Run with -Full to begin the campaign.' -ForegroundColor Green;exit 0}
$out=Join-Path $Repo ('results_mlpo_attack_v5_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
foreach($agg in @('deepsets','attention')){
 foreach($condition in @('unprotected','v5_public','known_mask')){
  foreach($seed in @(20261018,20261019,20261020)){
   & python -u -m scripts.mlpo_attack_v5 --source $source --sidecar $sidecar --output-dir $out --condition $condition --aggregation $agg --releases 10 --seed $seed --epochs $Epochs --device cuda
   if($LASTEXITCODE -ne 0){throw "Stopped at $agg $condition seed=$seed. Existing results preserved: $out"}
  }
 }
}
Write-Host "Finished: $out" -ForegroundColor Green
