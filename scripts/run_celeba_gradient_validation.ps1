$ErrorActionPreference = 'Stop'
$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub'
$V4 = 'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub'
$Baseline = Join-Path $Repo 'results_attack_resistance_celeba_20261115_203418'
$Checkpoint = Join-Path $V4 'results_privacy\celeba_mlpo_training_20261029\best.pt'
$Data = Join-Path $V4 'data\celeba'
$Script = Join-Path $Repo 'scripts\validate_celeba_gradient_only.py'
$Legacy = Join-Path $Repo 'scripts\run_celeba_attack_resistance.py'
$Output = Join-Path $Repo ('results_celeba_gradient_validation_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
foreach ($File in @($Script, $Legacy, $Checkpoint, (Join-Path $Baseline 'gradient_inversion.json'), (Join-Path $Baseline 'celeba_protected.npz'), (Join-Path $Baseline 'celeba_unprotected.npz'))) {
    if (-not (Test-Path -LiteralPath $File -PathType Leaf)) { throw "Missing required file: $File" }
}
if (Test-Path -LiteralPath $Output) { throw "Refusing to overwrite: $Output" }
Set-Location $Repo
python -m py_compile $Script
if ($LASTEXITCODE -ne 0) { throw 'Python compilation failed' }
python $Script --self-test
if ($LASTEXITCODE -ne 0) { throw 'Selection self-test failed' }
Write-Host "Gradient-only validation output: $Output" -ForegroundColor Cyan
python $Script `
    --v4-root $V4 `
    --data-root $Data `
    --checkpoint $Checkpoint `
    --legacy-script $Legacy `
    --baseline-dir $Baseline `
    --output $Output `
    --device cuda `
    --steps 200 `
    --restarts 2 `
    --batch-size 4 `
    --original-export-batch-size 128 `
    --log-every 10
if ($LASTEXITCODE -ne 0) { throw 'Gradient-only validation failed; do not report partial outputs as completed evidence' }
Write-Host 'PASS: gradient-only validation complete. Original campaign preserved.' -ForegroundColor Green
