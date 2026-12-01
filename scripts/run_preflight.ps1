$ErrorActionPreference = 'Stop'
$Repo = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub'
$CelebA = 'C:\Users\chosun\Desktop\MLPO\MLPO-v4-GitHub\data\celeba'
$Script = Join-Path $PSScriptRoot 'preflight.py'
python $Script --repo $Repo --celeba $CelebA
if ($LASTEXITCODE -ne 0) { throw 'Preflight identified unresolved prerequisites; inspect attack_resistance_preflight\preflight_report.json. No experiments were executed.' }
