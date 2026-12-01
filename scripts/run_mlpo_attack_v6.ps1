param([string]$Repo='C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',[switch]$Full,[switch]$Stress,[int]$Epochs=40,[int]$TrainLimit=0)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH="$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$source=Join-Path $Repo 'outputs\mlpo_v5_real_multirelease_balanced_20261028.pt'
$sidecar=Join-Path $Repo 'outputs\mlpo_unprotected_aligned_balanced_v5.pt'
foreach($p in @($source,$sidecar,'scripts\mlpo_attack_v6.py','scripts\mlpo_attack_v6_summary.py')){if(-not(Test-Path $p)){throw "Missing: $p"}}
$protocol=if($Stress){'state_stress'}else{'matched'}
foreach($condition in @('unprotected','v5_public','known_mask')){
 & python -u -m scripts.mlpo_attack_v6 --source $source --sidecar $sidecar --output-dir unused --condition $condition --aggregation deepsets --releases 10 --protocol $protocol --preflight --device cuda
 if($LASTEXITCODE -ne 0){throw "Preflight failed: $condition"}
}
if(-not $Full){Write-Host "PREFLIGHT PASSED ($protocol). Add -Full to train." -ForegroundColor Green;exit 0}
$out=Join-Path $Repo ('results_mlpo_attack_v6_'+$protocol+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
foreach($agg in @('deepsets','attention')){
 foreach($condition in @('unprotected','v5_public','known_mask')){
  foreach($seed in @(20261018,20261019,20261020)){
   & python -u -m scripts.mlpo_attack_v6 --source $source --sidecar $sidecar --output-dir $out --condition $condition --aggregation $agg --releases 10 --protocol $protocol --seed $seed --epochs $Epochs --train-limit $TrainLimit --device cuda
   if($LASTEXITCODE -ne 0){throw "Stopped at $agg $condition $seed; preserved $out"}
  }
 }
}
& python -u -m scripts.mlpo_attack_v6_summary $out
if($LASTEXITCODE -ne 0){throw "Summary failed; results preserved in $out"}
Write-Host "COMPLETE: $out" -ForegroundColor Green
