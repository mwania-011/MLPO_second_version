param(
  [ValidateSet('Full','Smoke','Audit')][string]$Mode = 'Full',
  [string]$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',
  [string]$Checkpoint = 'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\results_stage_c_adapter_tanh_T2_20261024\seed_20261017\stage_c\best.pt',
  [string]$DataRoot = 'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data'
)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH = "$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$Expected = '8231701c053ee093d36ab5f3a8b2817af347e1a4d4ed0fd06b39c7915eedef74'
if ((Get-FileHash $Checkpoint -Algorithm SHA256).Hash.ToLower() -ne $Expected) { throw 'Frozen checkpoint hash mismatch' }
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Root = Join-Path $Repo "results_stable_privacy_v2\campaign_$Stamp"
$Utility = Join-Path $Root 'utility'
$Script = Join-Path $Repo 'scripts\run_stable_optimization.py'
$PrivacyScript = Join-Path $Repo 'scripts\run_strong_privacy.py'
if (!(Test-Path $Script) -or !(Test-Path $PrivacyScript)) { throw 'Extract both Python scripts into repo\scripts first.' }
$OptArgs = @('--checkpoint',$Checkpoint,'--data-root',$DataRoot,'--output',$Utility,'--device','cuda', '--split-seed','20261017')
if ($Mode -eq 'Smoke') { $OptArgs += '--smoke' }
if ($Mode -eq 'Audit') { $OptArgs += '--audit-only' }
python -u $Script @OptArgs
if ($LASTEXITCODE -ne 0) { throw 'Optimization or audit failed; previous results untouched' }
if ($Mode -eq 'Audit') { Write-Host "Audit complete: $Utility"; exit 0 }
$Summary = Import-Csv (Join-Path $Utility 'summary.csv')
foreach ($Row in $Summary) {
  $PrivacyOut = Join-Path $Root "privacy_seed_$($Row.seed)"
  $PArgs = @('--checkpoint',$Row.selected_checkpoint,'--source-checkpoint',$Checkpoint,
    '--data-root',$DataRoot,'--output',$PrivacyOut,'--device','cuda','--split-seed','20261017')
  if ($Mode -eq 'Smoke') { $PArgs += '--smoke' }
  python -u $PrivacyScript @PArgs
  if ($LASTEXITCODE -ne 0) { throw "Privacy evaluation failed for seed $($Row.seed)" }
}
if ((Get-FileHash $Checkpoint -Algorithm SHA256).Hash.ToLower() -ne $Expected) { throw 'Frozen checkpoint hash changed' }
Write-Host "COMPLETE. Results: $Root"
$Summary | Format-Table -AutoSize
