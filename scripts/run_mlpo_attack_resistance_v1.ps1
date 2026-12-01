param(
 [string]$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub',
 [int]$Epochs = 20,
 [int]$Steps = 150,
 [int]$MaxEval = 512,
 [string]$AttributesCsv = ''
)
$ErrorActionPreference='Stop'
Set-Location $Repo
$env:PYTHONPATH="$Repo;$Repo\mlpo_v5;$Repo\security_evaluation"
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$source=Join-Path $Repo 'outputs\mlpo_v5_real_multirelease_20261028.pt'
$manifest=Join-Path $Repo 'outputs\mlpo_v5_class_aware_audit_20261028.json'
$script=Join-Path $Repo 'scripts\mlpo_attack_resistance_v1.py'
foreach($f in @($source,$manifest,$script)) {if(-not (Test-Path $f)){throw "Required file missing: $f"}}
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print('GPU:',torch.cuda.get_device_name(0))"
if($LASTEXITCODE -ne 0){throw 'CUDA preflight failed'}
$out=Join-Path $Repo ('results_mlpo_attack_resistance_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$attacks=@('gan','gradient')
if($AttributesCsv){if(-not(Test-Path $AttributesCsv)){throw "Attributes CSV missing: $AttributesCsv"};$attacks+= 'attribute'}
foreach($attack in $attacks){
 foreach($condition in @('v5_public','known_mask')){
  foreach($seed in @(20261018,20261019,20261020)){
   Write-Host "=== $attack $condition seed=$seed ===" -ForegroundColor Cyan
   $args=@('-u','-m','scripts.mlpo_attack_resistance_v1','--source',$source,'--manifest',$manifest,'--output-dir',$out,'--attack',$attack,'--condition',$condition,'--releases','10','--seed',"$seed",'--epochs',"$Epochs",'--steps',"$Steps",'--max-eval',"$MaxEval",'--batch-size','64','--device','cuda')
   if($attack -eq 'attribute'){$args+=@('--attributes-csv',$AttributesCsv)}
   & python @args
   if($LASTEXITCODE -ne 0){throw "Attack failed: $attack $condition $seed. Partial results: $out"}
  }
 }
}
Write-Host "COMPLETED: $out" -ForegroundColor Green
Write-Host 'GAN is a conditional adversarial reconstruction baseline; gradient attack uses a learned surrogate; neither is a reproduced named SOTA method. Historical validation only.'
