param(
  [string]$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',
  [int]$Epochs = 40,
  [int]$Releases = 10,
  [switch]$PreflightOnly
)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH="$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
if (-not (Test-Path 'scripts\mlpo_v5_release_aware_attack.py')) {throw 'Missing verified release-aware attack implementation'}
if (-not (Test-Path 'scripts\mlpo_v5_balanced_repartition.py')) {throw 'Missing frozen-source provenance module'}
$found = @(Get-ChildItem -Path . -Recurse -File -Filter '*.pt' | Where-Object {$_.Length -gt 1000000 -and $_.FullName -match 'multirelease|real_release|observation'} | Sort-Object Length -Descending)
$manifests = @(Get-ChildItem -Path . -Recurse -File -Filter '*.json' | Where-Object {$_.FullName -notmatch '\\.git\\|site-packages|node_modules'})
Write-Host '=== SOURCE BUNDLE CANDIDATES ===' -ForegroundColor Cyan
$found | Select-Object -First 12 FullName,Length | Format-Table -AutoSize
Write-Host '=== PARTITION MANIFEST CANDIDATES ===' -ForegroundColor Cyan
$manifests | Select-Object -First 12 FullName | Format-Table -AutoSize
if ($PreflightOnly) {Write-Host 'Preflight only; no GPU work executed';return}
# Never select an arbitrary .pt file: verify schema and SHA in the existing audited Python runner.
$valid=@()
foreach ($p in $found) {
  $env:MLPO_CANDIDATE=$p.FullName
  $probe = @'
import os,torch
p=os.environ['MLPO_CANDIDATE']
try:
 d=torch.load(p,map_location='cpu',weights_only=False)
 if isinstance(d,dict) and d.get('schema')=='mlpo-v5-real-multirelease-v1' and d.get('official_test_accessed') is False:print('VALID')
except Exception: pass
'@
  $ok = $probe | python - 2>$null
  if ($ok -match 'VALID') {$valid+= $p}
}
if ($valid.Count -ne 1) {throw "Expected exactly one frozen train-only real multirelease source, found $($valid.Count). Provide the exact source path rather than guessing."}
$source=$valid[0].FullName
$sourceHash=(Get-FileHash $source -Algorithm SHA256).Hash.ToLowerInvariant()
$matching=@()
foreach($p in $manifests){
 try {$j=Get-Content $p.FullName -Raw | ConvertFrom-Json; if ($j.source_sha256 -eq $sourceHash -and $null -ne $j.indices.historical_train -and $null -ne $j.indices.historical_validation) {$matching+= $p}}catch{}
}
if ($matching.Count -ne 1) {throw "Expected exactly one matching frozen partition manifest; found $($matching.Count)."}
$manifest=$matching[0].FullName
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {throw 'Python not on PATH'}
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('CUDA:',torch.cuda.get_device_name(0))"
$out=Join-Path $Repo ('results_mlpo_advanced_attack_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory $out -ErrorAction Stop | Out-Null
@{source=$source;sha256=$sourceHash;manifest=$manifest;epochs=$Epochs;releases=$Releases;seeds=@(20261018,20261019,20261020);conditions=@('v5_public','known_mask');official_test_accessed=$false} | ConvertTo-Json | Set-Content (Join-Path $out 'campaign_manifest.json') -Encoding UTF8
foreach($condition in @('v5_public','known_mask')){
 foreach($seed in @(20261018,20261019,20261020)){
  Write-Host "=== $condition / attacker seed $seed ===" -ForegroundColor Cyan
  python -u -m scripts.mlpo_v5_release_aware_attack --source $source --manifest $manifest --output-dir $out --condition $condition --releases $Releases --seed $seed --epochs $Epochs --batch-size 64 --device cuda --expected-sha $sourceHash
  if ($LASTEXITCODE -ne 0){throw "Attack failed for $condition seed=$seed; see partial results in $out"}
 }
}
Write-Host "=== COMPLETED: $out ===" -ForegroundColor Green
Write-Host 'These are validation-only adaptive reconstruction experiments; NOT GAN, gradient-based, attribute-inference, or official-test results.'

