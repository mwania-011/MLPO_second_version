$ErrorActionPreference = "Stop"
Set-Location "C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub"

$env:PYTHONPATH = "$PWD;$PWD\mlpo_v5;$PWD\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"

$PythonScript = "scripts\evaluate_dp_sgd_reconstruction_v1.py"
if (-not (Test-Path $PythonScript)) {
    throw "Missing evaluator: $PythonScript"
}
if (Test-Path "results_dp_sgd_reconstruction_v1") {
    throw "Output already exists. Archive it or choose a new output root; refusing overwrite."
}

python $PythonScript `
  --data-root "C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data" `
  --checkpoint-root "results_dp_sgd_integrated_v1" `
  --output-root "results_dp_sgd_reconstruction_v1" `
  --epochs 40 `
  --batch-size 128 `
  --lr 0.001 `
  --device cuda:0 `
  --deterministic

if ($LASTEXITCODE -ne 0) {
    throw "DP-SGD reconstruction campaign failed. Inspect the first Python exception; do not report results."
}
Write-Host "DP-SGD reconstruction campaign completed." -ForegroundColor Green
