# Daily resilient Aave v3 Core HyperSync sync runner.
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $RepoRoot

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
$UvExe = if ($UvCmd) { $UvCmd.Source } else { Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\Scripts\uv.exe" }
if (-not (Test-Path -LiteralPath $UvExe)) {
    throw "uv.exe not found: $UvExe"
}

& $UvExe run --locked python -m aave_sim.etl sync --log-file (Join-Path $RepoRoot "reports\logs\daily_sync.log")
exit $LASTEXITCODE
