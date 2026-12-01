$ErrorActionPreference = 'Stop'
$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub'
Set-Location $Repo
$Script = Join-Path $Repo 'scripts\finalize_attack_resistance.py'
$Celeba = Join-Path $Repo 'results_attack_resistance_celeba_20261115_203418'
$Gradient = Join-Path $Repo 'results_celeba_gradient_validation_20261115_210511'
$Cifar = Join-Path $Repo 'results_mlpo_attack_v7\r2_attack_20261115_140520'
$Out = Join-Path $Repo ('results_attack_resistance_finalization_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
python $Script --celeba $Celeba --gradient $Gradient --cifar $Cifar --output $Out
if ($LASTEXITCODE -ne 0) { throw 'Evidence consolidation failed; do not report completion' }
Write-Host "Evidence assessment written to: $Out" -ForegroundColor Green
