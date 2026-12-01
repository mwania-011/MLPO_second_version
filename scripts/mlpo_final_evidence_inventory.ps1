param([string]$Root = 'C:\Users\chosun\Desktop\MLPO\MLPO-v5-GitHub', [string]$Output = '')
$ErrorActionPreference='Stop'
if (-not (Test-Path -LiteralPath $Root)) { throw "Missing root: $Root" }
if (-not $Output) { $Output = Join-Path $Root ("final_evidence_audit_" + (Get-Date -Format 'yyyyMMdd_HHmmss')) }
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$patterns = @('results_matched_reconstruction_*','results_matched_120epoch_*','results_issue4_*','results_r3*','results_r2*','*svhn*','*keyed*','*repeated*','*linkab*','*attack*','*reconstruction*')
$dirs = Get-ChildItem -LiteralPath $Root -Directory | Where-Object { $n=$_.Name; @($patterns | Where-Object { $n -like $_ }).Count -gt 0 }
$rows = foreach ($d in $dirs) {
  $candidates = Get-ChildItem -LiteralPath $d.FullName -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in @('.json','.csv','.pt','.pth','.log','.txt') }
  $protocol = $candidates | Where-Object { $_.Name -eq 'protocol.json' } | Select-Object -First 1
  $result = $candidates | Where-Object { $_.Name -eq 'results.json' } | Select-Object -First 1
  $status = ''
  if ($result) { try { $j=Get-Content -LiteralPath $result.FullName -Raw | ConvertFrom-Json; if($j.status){$status=[string]$j.status} } catch {$status='UNREADABLE_RESULTS_JSON'} }
  [pscustomobject]@{Directory=$d.FullName; FileCount=@($candidates).Count; Protocol=if($protocol){$protocol.FullName}else{''}; Results=if($result){$result.FullName}else{''}; Status=$status; HasCheckpoints=(@($candidates | Where-Object { $_.Extension -in @('.pt','.pth') }).Count -gt 0); HasCSV=(@($candidates | Where-Object { $_.Extension -eq '.csv' }).Count -gt 0)}
}
$rows | Export-Csv (Join-Path $Output 'evidence_inventory.csv') -NoTypeInformation -Encoding UTF8
$priority = @('results_matched_reconstruction_20261118_102157','results_matched_reconstruction_test_20261118_115140')
$manifest = foreach($name in $priority){
 $d=Join-Path $Root $name
 if(Test-Path $d){Get-ChildItem -LiteralPath $d -File -Recurse | Where-Object {$_.Name -in @('protocol.json','results.json','summary.csv')} | ForEach-Object { [pscustomobject]@{Path=$_.FullName; SHA256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash; Bytes=$_.Length} }}
}
$manifest | Export-Csv (Join-Path $Output 'priority_hash_manifest.csv') -NoTypeInformation -Encoding UTF8
Write-Host "INVENTORY_COMPLETE: $Output"
Write-Host 'This inventories evidence; it does not verify experimental correctness or reproducibility.'
