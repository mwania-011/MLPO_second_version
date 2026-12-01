param(
 [string]$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',
 [int]$Epochs = 40,
 [int]$Steps = 300,
 [int]$MaxEval = 512,
 [switch]$AllowWithoutUnprotected
)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH="$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$source=Join-Path $Repo 'outputs\mlpo_v5_real_multirelease_20261028.pt'
$manifest=Join-Path $Repo 'outputs\mlpo_v5_class_aware_audit_20261028.json'
$script=Join-Path $Repo 'scripts\mlpo_attack_resistance_matched_v2.py'
foreach($f in @($source,$manifest,$script)) {if(-not(Test-Path $f)){throw "Required file missing: $f"}}
python -c "import torch; assert torch.cuda.is_available(); print('GPU:',torch.cuda.get_device_name(0))"
if($LASTEXITCODE -ne 0){throw 'CUDA unavailable'}
# Inspect channel names only; never load or transform secret keys.
$env:MLPO_SOURCE=$source
$channels = & python -c "import os,torch,json; b=torch.load(os.environ['MLPO_SOURCE'],map_location='cpu',weights_only=False); print(json.dumps(sorted(set(b['channels']['train']).intersection(b['channels']['val']))))"
if($LASTEXITCODE -ne 0){throw 'Cannot inspect frozen observation channels'}
$available=@($channels | ConvertFrom-Json)
Write-Host "Available channels: $($available -join ', ')"
$conditions=@('unprotected','v5_public','known_mask')
if('unprotected' -notin $available){
 if(-not $AllowWithoutUnprotected){throw 'STOP: the frozen observation bundle has no unprotected channel. Matched control cannot be inferred or fabricated. Export unprotected features for identical sample IDs from the frozen encoder, then rerun. Use -AllowWithoutUnprotected for a clearly labeled two-condition pilot only.'}
 Write-Warning 'UNMATCHED PILOT ONLY: unprotected control missing; no claim of matched attack resistance permitted.'
 $conditions=@('v5_public','known_mask')
}
foreach($c in $conditions){if($c -notin $available){throw "Missing channel $c"}}
$out=Join-Path $Repo ('results_mlpo_matched_attack_v2_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
@{conditions=$conditions;epochs=$Epochs;steps=$Steps;max_eval=$MaxEval;matched_control=('unprotected' -in $conditions);source=$source;manifest=$manifest;official_test_accessed=$false} | ConvertTo-Json | Set-Content (Join-Path $out 'campaign.json')
foreach($attack in @('gan','gradient')){
 foreach($condition in $conditions){
  foreach($seed in @(20261018,20261019,20261020)){
   Write-Host "=== $attack $condition seed=$seed ===" -ForegroundColor Cyan
   & python -u -m scripts.mlpo_attack_resistance_matched_v2 --source $source --manifest $manifest --output-dir $out --attack $attack --condition $condition --releases 10 --seed $seed --epochs $Epochs --steps $Steps --max-eval $MaxEval --batch-size 64 --device cuda
   if($LASTEXITCODE -ne 0){throw "Failed: $attack $condition seed=$seed. Partial results: $out"}
  }
 }
}
& python -u -m scripts.mlpo_matched_attack_summary_v2 --directory $out
if($LASTEXITCODE -ne 0){throw 'Summary failed'}
Write-Host "COMPLETED: $out" -ForegroundColor Green
