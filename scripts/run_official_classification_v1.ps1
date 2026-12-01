$ErrorActionPreference = 'Stop'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONPATH = "$PWD;$PWD\mlpo_v5;$PWD\security_evaluation"
$DataRoot = 'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data'
python -m pytest -q .\tests\test_evaluate_frozen_classification_v1.py
if ($LASTEXITCODE -ne 0) { throw 'Preflight tests failed' }
foreach ($Dataset in @('cifar10', 'svhn')) {
    if ($Dataset -eq 'cifar10') {
        $ClassificationRoot = 'results_baseline_50epoch_v1'
        $OutputRoot = 'results_official_classification_cifar10_v1'
    } else {
        $ClassificationRoot = 'results_baseline_svhn_50epoch_v1'
        $OutputRoot = 'results_official_classification_svhn_v1'
    }
    foreach ($Method in @('splitnn64', 'nopeek_style', 'pan_style')) {
        python -u -m scripts.evaluate_frozen_classification_v1 `
            --dataset $Dataset --method $Method --seed 20261017 `
            --data-root $DataRoot --classification-root $ClassificationRoot `
            --output-root $OutputRoot --batch-size 128 --device cuda:0 --deterministic
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $Dataset $Method" }
    }
}
