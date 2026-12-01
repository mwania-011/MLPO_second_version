# MLPO V5 integration validation gate

This tool is committed on a dedicated GitHub branch, not merged into main or the local integration branch.

Fetch it without resetting or merging local research:

```powershell
git fetch origin
git restore --source=origin/issue4-integration-validation-gate -- tools/integration_validation_gate.py run_integration_validation.ps1 tools/INTEGRATION_VALIDATION_README.md
.\run_integration_validation.ps1
```

Default is **check only**. The report is a unique JSON file outside the repository in `Desktop\mlpo-integration-gate-reports`. Mandatory checks require PASS; FAIL and BLOCKED both deny commit/push. B22 methodology is deliberately BLOCKED until scientifically reviewed. Missing Stage C checkpoint is BLOCKED. The expected SHA-256 is pinned in the code. The checkpoint search may be expensive on large research directories.

The gate runs pytest with cache disabled, but arbitrary test code may still have side effects. Review tests before execution. It does not stage, stash, reset, delete, or force push. Optional `-Action commit -CommitMessage "message"` only commits already-staged files; `-Action push` only pushes the integration branch when the remote integration branch already exists, is an ancestor, and the tree is clean. **Neither action will be authorized while B22 remains BLOCKED.** No local tests or checkpoint validation were executed by the GitHub commit.

The tool currently requires the B22 CSV at the repository root. If your CSV is elsewhere, place or adjust the path after reviewing it; do not move or overwrite original research files just to satisfy a gate.
