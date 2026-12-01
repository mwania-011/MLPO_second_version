<#
.SYNOPSIS
  Safe MLPO validation entry point. Official test and unapproved run-all are blocked.
.EXAMPLE
  .\scripts\windows\run_experiments.ps1 -Experiment Preflight
.EXAMPLE
  .\scripts\windows\run_experiments.ps1 -Experiment ResidualValidation -BundlePath results_r2_observations\observations_20261026_203551.pt
#>
[CmdletBinding()]
param(
  [ValidateSet('Preflight','ResidualStatus','ResidualValidation','AllFeasible')]
  [string]$Experiment='Preflight',
  [string]$Python='python',
  [string]$Config='configs/mlpo_final_evaluation.json',
  [string]$BundlePath='results_r2_observations/observations_20261026_203551.pt',
  [string]$FilmDir='results_phase2b_confirmatory_full',
  [string]$OutputDir='outputs/mlpo_final',
  [int]$Seed=0,
  [switch]$Resume
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Push-Location $repo
try {
  if ($Seed -ne 0) { throw 'Seed overrides are forbidden for the frozen 20261017-20261019 protocol.' }
  if ($Experiment -eq 'AllFeasible') { throw 'AllFeasible is blocked: independent Gaussian and final selection gates are not satisfied. Use ResidualValidation explicitly.' }
  $out=[System.IO.Path]::GetFullPath((Join-Path $repo $OutputDir))
  New-Item -ItemType Directory -Force -Path $out | Out-Null
  $log=Join-Path $out ('run_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'_'+$PID+'.log')
  $argsPre=@('-m','scripts.windows.mlpo_preflight','--config',$Config,'--bundle',$BundlePath,'--film-dir',$FilmDir,'--output-dir',$OutputDir)
  if ($Experiment -eq 'ResidualValidation') { $argsPre+=@('--require-cuda') }
  & $Python @argsPre 2>&1 | Tee-Object -FilePath $log
  if ($LASTEXITCODE -ne 0) { throw "Preflight blocked; see $log" }
  if ($Experiment -eq 'Preflight') { Write-Host 'Preflight PASS; no experiment executed.'; exit 0 }
  if ($Experiment -eq 'ResidualStatus') {
    $argsStatus=@('-m','security_evaluation.mlpo_final_evaluation','--status-only','--config',$Config,'--bundle',$BundlePath,'--existing-film-dir',$FilmDir,'--output-dir',$OutputDir)
    & $Python @argsStatus 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "Residual status audit failed; see $log" }
    Write-Host "Status inventory complete; no training executed. Log: $log"
    exit 0
  }
  if (-not $Resume -and (Test-Path (Join-Path $out 'residual_mlp_v4_public_paired_20261017.json'))) {
    throw 'Existing run detected. Use -Resume only after verifying existing artifacts.'
  }
  $argsRun=@('-m','security_evaluation.mlpo_final_evaluation','--run-validation','--config',$Config,'--bundle',$BundlePath,'--existing-film-dir',$FilmDir,'--output-dir',$OutputDir,'--device','cuda')
  & $Python @argsRun 2>&1 | Tee-Object -FilePath $log -Append
  if ($LASTEXITCODE -ne 0) { throw "Validation failed; see $log" }
  Write-Host "Validation command completed. Check [SUMMARY] trained/reused counts and run_manifest in log: $log"
} finally { Pop-Location }
