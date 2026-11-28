<#
.SYNOPSIS
  Install (or remove) the ISA job runner so it starts at every logon and runs hidden.

.DESCRIPTION
  Registers a per-user Scheduled Task "ISA Runner" (no admin rights, runs only while you are
  logged on, restarts if it crashes). If Windows refuses the task, it falls back to a shortcut in
  your Startup folder. Then it starts the runner immediately.
  The runner executes only allow-listed ISA commands queued in <AI4AI>\runner\queue
  (see isa-runner.ps1). Remove with -Uninstall.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\platforms\windows\install-runner.ps1
  powershell -ExecutionPolicy Bypass -File .\platforms\windows\install-runner.ps1 -Uninstall
#>
[CmdletBinding()]
param([switch]$Uninstall)

$ErrorActionPreference = "Continue"
$TaskName = "ISA Runner"
$scriptDir = $PSScriptRoot
if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition }
$Runner = (Resolve-Path -ErrorAction Stop (Join-Path $scriptDir "isa-runner.ps1")).Path
$RunnerDir = Join-Path (Resolve-Path (Join-Path $scriptDir "..\..\..")).Path "runner"
$Startup = [Environment]::GetFolderPath("Startup")
$Lnk = Join-Path $Startup "ISA Runner.lnk"
$PsExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$PsArgs = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Runner`""

function Stop-Runner {
    if (-not (Test-Path $RunnerDir)) { return }
    New-Item -ItemType File -Path (Join-Path $RunnerDir "STOP") -Force | Out-Null
    Write-Host "Asked the running runner to stop (it exits after its current job)."
}

if ($Uninstall) {
    Stop-Runner
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    if (Test-Path $Lnk) { Remove-Item $Lnk -Force }
    Write-Host "ISA runner removed (task and Startup shortcut)." -ForegroundColor Green
    exit 0
}

if (-not (Test-Path (Join-Path $env:USERPROFILE "ISA\isa.cmd"))) {
    Write-Host "Not found: %USERPROFILE%\ISA\isa.cmd. Run setup-testbed.ps1 first." -ForegroundColor Red
    exit 1
}

$installed = ""
try {
    $user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $action = New-ScheduledTaskAction -Execute $PsExe -Argument $PsArgs
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principal -Description "Runs queued, allow-listed ISA commands (AI4AI\runner)." `
        -Force -ErrorAction Stop | Out-Null
    $installed = "Scheduled Task '$TaskName' (at logon)"
    if (Test-Path $Lnk) { Remove-Item $Lnk -Force }
} catch {
    Write-Host "Scheduled Task not allowed here ($($_.Exception.Message)); using a Startup shortcut." -ForegroundColor Yellow
    $ws = New-Object -ComObject WScript.Shell
    $sc = $ws.CreateShortcut($Lnk)
    $sc.TargetPath = $PsExe
    $sc.Arguments = $PsArgs
    $sc.WindowStyle = 7
    $sc.Description = "ISA job runner"
    $sc.Save()
    $installed = "Startup shortcut ($Lnk)"
}

# Start it now (a second copy exits at once if one is already running).
$stop = Join-Path $RunnerDir "STOP"
if (Test-Path $stop) { Remove-Item $stop -Force }
if ($installed -like "Scheduled Task*") {
    Start-ScheduledTask -TaskName $TaskName
} else {
    Start-Process -FilePath $PsExe -ArgumentList $PsArgs -WindowStyle Hidden
}
Start-Sleep -Seconds 5
$hb = Join-Path $RunnerDir "heartbeat.json"
Write-Host "Installed: $installed" -ForegroundColor Green
if (Test-Path $hb) {
    Write-Host "Runner heartbeat: $((Get-Content $hb -Raw | ConvertFrom-Json).state) at $((Get-Content $hb -Raw | ConvertFrom-Json).at)"
} else {
    Write-Host "No heartbeat yet; check $RunnerDir\runner-errors.log in a minute." -ForegroundColor Yellow
}
Write-Host "Queue: $RunnerDir\queue   Results: $RunnerDir\done"
