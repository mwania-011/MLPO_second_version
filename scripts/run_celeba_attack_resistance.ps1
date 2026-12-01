$ErrorActionPreference = "Stop"

$Repo = "C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub"
$V4Root = "C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub"
$DataRoot = Join-Path $V4Root "data\celeba"
$Script = Join-Path $Repo "scripts\run_celeba_attack_resistance.py"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Output = Join-Path $Repo "results_attack_resistance_celeba_$Stamp"

Set-Location $Repo
$env:PYTHONPATH = "$Repo;$V4Root;$V4Root\mlpo_v5;$V4Root\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"

foreach ($Path in @($V4Root, $DataRoot, $Script)) {
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Required path is missing: $Path"
    }
}

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found on PATH."
}

Write-Host "`n=== MLPO CELEBA ATTACK RESISTANCE ===" -ForegroundColor Cyan
Write-Host "V5 repo: $Repo"
Write-Host "V4 source: $V4Root"
Write-Host "CelebA data: $DataRoot"
Write-Host "Output: $Output"
Write-Host "Checkpoint: auto-discovered by audited metadata"

python $Script `
    --v4-root $V4Root `
    --data-root $DataRoot `
    --output $Output `
    --device cuda `
    --train-samples 20000 `
    --val-samples 5000 `
    --test-samples 5000 `
    --batch-size 128 `
    --attacker-epochs 20 `
    --attacker-seeds 20261018 20261019 20261020 `
    --gradient-limit 32 `
    --gradient-steps 200 `
    --gradient-restarts 2 `
    --gradient-batch-size 4

if ($LASTEXITCODE -ne 0) {
    throw "CelebA Attack Resistance campaign failed. Inspect the traceback; do not report results."
}

Write-Host "`n=== CAMPAIGN OUTPUTS ===" -ForegroundColor Green
Get-ChildItem -LiteralPath $Output -File |
    Select-Object Name, Length |
    Format-Table -AutoSize

Write-Host "`nPASS: Campaign completed. Review JSON reports before manuscript use." -ForegroundColor Green
