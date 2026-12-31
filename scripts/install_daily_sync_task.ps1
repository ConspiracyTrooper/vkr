# Install Windows Task Scheduler job "AaveDailySync".
# Resilience: StartWhenAvailable (catch-up after missed runs), AtStartup/AtLogOn,
# RunOnlyIfNetworkAvailable, RestartOnFailure, hidden S4U background execution,
# plus OS file lock and orphan .fetch-* cleanup inside aave_sim.etl sync.
param(
    [string]$TaskName = "AaveDailySync",
    [string]$DailyTime = "12:00"
)

$ErrorActionPreference = "Stop"

$RepoRoot    = Split-Path -Parent $PSScriptRoot
$RunnerPath  = Join-Path $PSScriptRoot "daily_sync.ps1"
$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

if (-not (Test-Path -LiteralPath $RunnerPath)) {
    throw "Runner script not found: $RunnerPath"
}

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$RunnerPath`"" `
    -WorkingDirectory $RepoRoot

$TriggerDaily = New-ScheduledTaskTrigger -Daily -At $DailyTime
$TriggerBoot  = New-ScheduledTaskTrigger -AtStartup
$TriggerBoot.Delay = "PT2M"
$TriggerLogon = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser
$TriggerLogon.Delay = "PT1M"

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -RunOnlyIfNetworkAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 15) `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2)

$Principal = New-ScheduledTaskPrincipal `
    -UserId $CurrentUser `
    -LogonType S4U `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger @($TriggerDaily, $TriggerBoot, $TriggerLogon) `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Resilient daily Envio HyperSync sync for Aave v3 Core raw data" `
    -Force | Out-Null

Write-Host "Task '$TaskName' registered for $CurrentUser (daily at $DailyTime + startup/logon, StartWhenAvailable=True)."
Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State
