# Fail-closed, read-only preflight and conditional launcher for matched DP-SGD reconstruction.
# No existing checkpoints or research artifacts are modified.
param([string]$Repo='C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub', [string]$Runner='')
$ErrorActionPreference='Stop'
Set-Location $Repo
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$out=Join-Path $Repo "results_dp_reconstruction_preflight_$stamp"
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
Start-Transcript -Path (Join-Path $out 'terminal.log') | Out-Null
try {
  $root=Join-Path $Repo 'results_dp_sgd_integrated_v1'
  $datasets=@('cifar10','svhn'); $epsilons=@(2,4,8)
  $rows=@()
  foreach($ds in $datasets){foreach($eps in $epsilons){
    $run=Join-Path $root "$ds\eps_$eps\seed_20261017"
    $required=@('final.pt','frozen_protocol.json','training_complete.json','official_test_classification.json')
    foreach($f in $required){if(-not (Test-Path (Join-Path $run $f))){throw "Missing required artifact: $run\$f"}}
    $ck=Join-Path $run 'final.pt'
    $records=@(Get-ChildItem $run -Filter 'epoch_*_privacy.json' -File)
    if($records.Count -ne 50){throw "Expected 50 epoch privacy records in $run; found $($records.Count)"}
    $hash=(Get-FileHash $ck -Algorithm SHA256).Hash.ToLowerInvariant()
    $completion=Get-Content (Join-Path $run 'training_complete.json') -Raw | ConvertFrom-Json
    $eval=Get-Content (Join-Path $run 'official_test_classification.json') -Raw | ConvertFrom-Json
    $rows += [pscustomobject]@{dataset=$ds;epsilon_target=$eps;checkpoint=$ck;checkpoint_sha256=$hash;run_dir=$run;privacy_records=$records.Count;completion=$completion;official_test=$eval}
  }}
  $rows | ConvertTo-Json -Depth 40 | Set-Content (Join-Path $out 'checkpoint_manifest.json') -Encoding UTF8
  $terms='SplitNN|NoPeek|PAN.style|windowed.ssim|ssim_per_image|reconstruction|attacker|feature.inversion'
  $files=@(Get-ChildItem (Join-Path $Repo 'scripts') -Recurse -File -Include *.py,*.json,*.ps1 -ErrorAction Stop)
  $hits=@($files | Select-String -Pattern $terms -ErrorAction SilentlyContinue | Select-Object Path,LineNumber,Line)
  $hits | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $out 'protocol_search_hits.json') -Encoding UTF8
  $candidates=@($files | Where-Object {$_.Name -match 'reconstruct|attack|splitnn|nopeek|pan|baseline|export'})
  $candidates | Select-Object FullName,Length | Export-Csv (Join-Path $out 'candidate_scripts.csv') -NoTypeInformation -Encoding UTF8
  $train=Join-Path $Repo 'scripts\dp_sgd_integrated_v1.py'
  if(-not (Test-Path $train)){throw "Missing DP trainer: $train"}
  (Get-FileHash $train -Algorithm SHA256) | Format-List | Out-String | Set-Content (Join-Path $out 'trainer_sha256.txt')
  Write-Host "PASS: Six immutable checkpoints inventoried and protocol discovery saved in $out" -ForegroundColor Green
  if(-not $Runner){
    Write-Warning 'STOP: A verified matched reconstruction runner was not supplied. No metrics were fabricated, and no attack was launched.'
    Write-Host 'Provide the preflight directory and the original SplitNN/NoPeek/PAN attacker script for protocol matching.'
    return
  }
  $runnerPath=(Resolve-Path $Runner).Path
  if(-not ($runnerPath.StartsWith((Resolve-Path $Repo).Path + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase))){throw 'Runner must be a file inside this repository'}
  if(-not ($runnerPath -match '\.ps1$')){throw 'Only explicitly selected PowerShell runners are accepted'}
  Write-Warning 'Runner supplied: ensure it implements a verified matched five-method protocol and writes to a fresh output directory.'
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $runnerPath
  if($LASTEXITCODE -ne 0){throw "Reconstruction runner failed with exit code $LASTEXITCODE"}
} finally {Stop-Transcript | Out-Null}
