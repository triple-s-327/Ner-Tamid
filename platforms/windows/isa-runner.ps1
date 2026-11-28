<#
.SYNOPSIS
  ISA job runner: runs queued, allow-listed ISA commands so development can continue unattended.

.DESCRIPTION
  Watches <AI4AI>\runner\queue for *.job files (JSON: {"id": "...", "cmd": "drill", "args": []}),
  runs them one at a time through %USERPROFILE%\ISA\isa.cmd, and writes the result to
  runner\done\<id>.json plus the console output to runner\done\<id>.log.

  1.9.3: eval --suite pilot (data\evals\pilot.yaml: candidate suite tasks on the active prompt; diagnostic, not recorded).
  1.9.2: seed-candidate --probe NAME (human seed; the next iterate gates it).
  1.9.1: eval also accepts --probe NAME (a hand-written prompt in <state>\probes, diagnostic, not recorded).
  1.9.0: iterate/drill/eval/bench/run wait for the inference server (heartbeat "waiting-backend") instead of
  running into a dead backend at logon.

  Only these commands are accepted (anything else is rejected, never run):
    health | status | logs | drill | export
    eval    [--suite train|holdout] [-n 1..10] [--probe NAME]   (1.8.0: -n = independent runs averaged; prints per-task pass counts;
                  1.9.1: --probe = <state>\probes\NAME.yaml instead of the active prompt, not recorded)
    iterate -n 1..30
    bench   -n 1..10
    history [--kind task|meta]
    run "TASK" [-v]   (1.6.0: one task string, 1..300 chars from letters, digits, space and , . ' : ; ? = ( ) _ + * / -
                  - no quotes, %, !, ^, &, |, <, >, \, $ or backticks, so the text is passed to isa.cmd as one
                  quoted argument; uses the active prompt, writes a session log, never touches prompt history;
                  exit 1 = the agent did not succeed: recorded in digest.json, does NOT pause autopilot)
    adopt-clean   (only removes lines that fail prompt hygiene; queued by Claude only with the owner's approval)
    rollback-to N (task prompt only; queued by Claude only with the owner's approval)
    seed-candidate --probe NAME (1.9.2: probe saved as a candidate; the next iterate gates it; the owner's approval)
    reset-status [--reason WORD] (restart the #6 count, old status archived; queued by Claude only with
                  the owner's approval; WORD = letters, digits, . _ - only, no spaces)
  Not accepted: manifest, adopt-seed, --config, --state.
  Those stay human-only.

  Control files in <AI4AI>\runner (create them by hand or from Claude):
    HOLD    finish the current job, then start nothing new until HOLD is deleted (used before deploys)
    CANCEL  stop the current job now (the file is removed after use)
    STOP    exit the runner after the current job (the file is removed after use)
    RESTART after the current job, start a fresh runner (picks up an updated isa-runner.ps1) and exit
  heartbeat.json is rewritten every 30 s (state, current job, time) so its health can be checked.

  Autopilot (1.5.0): while <AI4AI>\runner\AUTO exists and the queue is empty, the runner queues
  "iterate -n N" + "export" itself (AUTO is JSON {"n": 1..30, "max_runs": 1..100}; defaults 10 / 24;
  rewriting AUTO resets the run count). Any job with rc != 0 or a note (cancelled, killed) renames
  AUTO to AUTO.paused. After every job, digest.json gets a short summary: the job's [cycle]/[meta]/
  [loop]/[halt]/[drill] lines and an events list (promotions, meta rollbacks, halts, drill failures,
  job errors, autopilot pauses), so a check-in reads one small file instead of the logs.

  Android LAN link (1.7.0): when <AI4AI>\android\link.json exists, the runner keeps one background
  `python -m isa_core.link mirror --dir <AI4AI>\android --loop 300` alive (venv pythonw, hidden; at most one
  start per 10 min; the mirror itself is single-instance). It mirrors the phone's heartbeat/digest/done logs/
  newest export into <AI4AI>\android and posts android\outbox\*.job and control-*.json to the phone.
  No job logic changed.

  While a job runs, Windows is asked not to sleep (SetThreadExecutionState); no setting is changed.
  Compatible with Windows PowerShell 5.1 and PowerShell 7.
#>
[CmdletBinding()]
param(
    [string]$RunnerDir = "",
    [string]$IsaCmd = "",
    [int]$PollSeconds = 20,
    [int]$MaxJobHours = 12,
    [string]$MirrorPy = ""
)

$ErrorActionPreference = "Continue"
$RunnerVersion = "1.9.3"

if (-not $RunnerDir) {
    $scriptDir = $PSScriptRoot
    if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition }
    # <AI4AI>\isa\platforms\windows -> <AI4AI>\runner
    $RunnerDir = Join-Path (Resolve-Path -ErrorAction Stop (Join-Path $scriptDir "..\..\..")).Path "runner"
}
if (-not $IsaCmd) { $IsaCmd = Join-Path $env:USERPROFILE "ISA\isa.cmd" }

$Queue = Join-Path $RunnerDir "queue"
$Running = Join-Path $RunnerDir "running"
$Done = Join-Path $RunnerDir "done"
foreach ($d in @($RunnerDir, $Queue, $Running, $Done)) {
    if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

# Single instance per user session.
$created = $false
$mutex = New-Object System.Threading.Mutex($true, "ISA_Job_Runner", [ref]$created)
if (-not $created) { Write-Host "ISA runner is already running."; exit 0 }

$OnWindows = ($env:OS -eq "Windows_NT")   # the non-Windows path exists only for CI tests
# 1.9.0: a job that needs the model waits for the inference server instead of failing (the runner starts at
# logon before Ollama does; iterate 023 was lost on 2026-10-21). Probe URL: ISA_BACKEND_PROBE, else Ollama's
# version endpoint on Windows, else off (CI). While unreachable the job stays queued and the heartbeat says
# "waiting-backend"; AUTO is not consumed.
$BackendProbe = if ($env:ISA_BACKEND_PROBE) { $env:ISA_BACKEND_PROBE } elseif ($OnWindows) { "http://127.0.0.1:11434/api/version" } else { "" }
$BackendCmds = @("iterate", "drill", "eval", "bench", "run")
function Test-Backend {
    if (-not $BackendProbe) { return $true }
    try {
        $r = Invoke-WebRequest -Uri $BackendProbe -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
        return ($r.StatusCode -ge 200 -and $r.StatusCode -lt 300)
    } catch { return $false }
}
if ($OnWindows) {
    Add-Type -Namespace ISA -Name Power -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
"@
}
function Set-KeepAwake([bool]$On) {
    if (-not $OnWindows) { return }
    $flags = [uint32]2147483648                  # ES_CONTINUOUS
    if ($On) { $flags = $flags -bor [uint32]1 }  # ES_SYSTEM_REQUIRED
    [void][ISA.Power]::SetThreadExecutionState($flags)
}

$AndroidDir = Join-Path (Split-Path -Parent $RunnerDir) "android"
if (-not $MirrorPy -and $OnWindows) { $MirrorPy = Join-Path $env:USERPROFILE "ISA\venv\Scripts\pythonw.exe" }
$script:MirrorProc = $null
$script:MirrorNext = [DateTime]::MinValue
function Confirm-Mirror {
    <# 1.7.0: keep the Android LAN mirror running while android\link.json exists. Never throws. #>
    try {
        if (-not $MirrorPy -or -not (Test-Path $MirrorPy)) { return }
        if (-not (Test-Path (Join-Path $AndroidDir "link.json"))) { return }
        if ($script:MirrorProc -and -not $script:MirrorProc.HasExited) { return }
        if ((Get-Date) -lt $script:MirrorNext) { return }
        $script:MirrorNext = (Get-Date).AddMinutes(10)
        $a = @("-m", "isa_core.link", "mirror", "--dir", "`"$AndroidDir`"", "--loop", "300")
        if ($OnWindows) {
            $script:MirrorProc = Start-Process -FilePath $MirrorPy -ArgumentList $a -WindowStyle Hidden -PassThru
        } else {
            $script:MirrorProc = Start-Process -FilePath $MirrorPy -ArgumentList $a -PassThru `
                -RedirectStandardOutput (Join-Path $AndroidDir "mirror.out") -RedirectStandardError (Join-Path $AndroidDir "mirror.err")
        }
    } catch {
        try { Add-Content -Path (Join-Path $RunnerDir "runner-errors.log") -Value "$(Now-Utc) mirror: $($_.Exception.Message)" } catch { }
    }
}

$env:PYTHONUTF8 = "1"          # UTF-8 output when redirected to a log file
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"    # live progress in the job log

function Now-Utc { return (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ") }

function Write-JsonFile([string]$Path, $Object) {
    $tmp = "$Path.tmp"
    ($Object | ConvertTo-Json -Depth 6) | Set-Content -Path $tmp -Encoding UTF8
    Move-Item -Path $tmp -Destination $Path -Force
}

function Write-Heartbeat([string]$State, [string]$JobId = "") {
    try {
        Write-JsonFile (Join-Path $RunnerDir "heartbeat.json") @{
            runner_version = $RunnerVersion; pid = $PID; state = $State; job = $JobId; at = (Now-Utc)
            host = $env:COMPUTERNAME
        }
    } catch { }
}

function Get-JobArgs($job) {
    if ($null -eq $job.args) { return ,@() }
    return ,@($job.args | Where-Object { $null -ne $_ } | ForEach-Object { "$_" })
}

function Test-Job($job) {
    <# Returns "" if the job is allowed, else the reason it is rejected. #>
    if (-not $job.id -or "$($job.id)" -notmatch '^[A-Za-z0-9_.-]{1,80}$') { return "bad id" }
    $cmd = "$($job.cmd)"
    $a = Get-JobArgs $job
    if ($cmd -in @("health", "status", "logs", "drill", "export", "adopt-clean")) {
        if ($a.Count -eq 0) { return "" }
        return "$cmd takes no arguments"
    }
    if ($cmd -eq "eval") {
        # 1.8.0: [--suite train|holdout] [-n 1..10], either order, each at most once; 1.9.1: [--probe NAME]
        $rest = @($a); $suite = $null; $n = $null; $probe = $null; $ok = $true
        while ($rest.Count -gt 0 -and $ok) {
            if ($rest.Count -ge 2 -and $rest[0] -eq "--suite" -and $rest[1] -in @("train", "holdout", "pilot") -and $null -eq $suite) {
                $suite = $rest[1]; $rest = @($rest | Select-Object -Skip 2)
            } elseif ($rest.Count -ge 2 -and $rest[0] -eq "--probe" -and $rest[1] -cmatch '^[A-Za-z0-9_-]{1,40}$' -and $null -eq $probe) {
                $probe = $rest[1]; $rest = @($rest | Select-Object -Skip 2)
            } elseif ($rest.Count -ge 2 -and $rest[0] -eq "-n" -and $rest[1] -match '^\d{1,2}$' -and
                      [int]$rest[1] -ge 1 -and [int]$rest[1] -le 10 -and $null -eq $n) {
                $n = $rest[1]; $rest = @($rest | Select-Object -Skip 2)
            } else { $ok = $false }
        }
        if ($ok) { return "" }
        return "eval accepts only --suite train|holdout|pilot, -n 1..10 and --probe NAME"
    }
    if ($cmd -eq "history") {
        if ($a.Count -eq 0) { return "" }
        if ($a.Count -eq 2 -and $a[0] -eq "--kind" -and $a[1] -in @("task", "meta")) { return "" }
        return "history accepts only --kind task|meta"
    }
    if ($cmd -eq "reset-status") {
        if ($a.Count -eq 0) { return "" }
        if ($a.Count -eq 2 -and $a[0] -eq "--reason" -and $a[1] -match '^[A-Za-z0-9._-]{1,60}$') { return "" }
        return "reset-status accepts only --reason WORD (letters, digits, . _ -)"
    }
    if ($cmd -eq "run") {
        # 1.6.0: one task string, optionally followed by -v. The character class keeps every cmd.exe / sh
        # metacharacter out of the text so it can only ever be one quoted argument to isa.cmd.
        if (($a.Count -eq 1 -or ($a.Count -eq 2 -and $a[1] -eq "-v")) -and
            $a[0] -match "^[A-Za-z0-9][A-Za-z0-9 ,.':;?=()_+*/-]{0,299}$") { return "" }
        return "run accepts one task string (1..300 chars: letters, digits, space , . ' : ; ? = ( ) _ + * / -) and optional -v"
    }
    if ($cmd -eq "seed-candidate") {
        # 1.9.2: --probe NAME (human seed: saved as a candidate, gated by the next iterate)
        if ($a.Count -eq 2 -and $a[0] -eq "--probe" -and $a[1] -cmatch '^[A-Za-z0-9_-]{1,40}$') { return "" }
        return "seed-candidate requires --probe NAME"
    }
    if ($cmd -eq "rollback-to") {
        if ($a.Count -eq 1 -and $a[0] -match '^\d{1,5}$') { return "" }
        return "rollback-to requires one version number"
    }
    if ($cmd -in @("iterate", "bench")) {
        $max = if ($cmd -eq "iterate") { 30 } else { 10 }
        if ($a.Count -eq 2 -and $a[0] -eq "-n" -and $a[1] -match '^\d{1,2}$' -and
            [int]$a[1] -ge 1 -and [int]$a[1] -le $max) { return "" }
        return "$cmd requires -n 1..$max"
    }
    return "command '$cmd' is not allowed for the runner"
}

function Complete-Job([string]$Id, $Job, [int]$Rc, [string]$Started, [string]$Note) {
    Write-JsonFile (Join-Path $Done "$Id.json") @{
        id = $Id; cmd = "$($Job.cmd)"; args = (Get-JobArgs $Job); rc = $Rc; started = $Started; ended = (Now-Utc)
        note = $Note; log = "$Id.log"; runner_version = $RunnerVersion
    }
}

$AutoFile = Join-Path $RunnerDir "AUTO"
$AutoState = Join-Path $RunnerDir "auto-state.json"
$DigestFile = Join-Path $RunnerDir "digest.json"
$SummaryPattern = '^\[(cycle \d+|meta|loop|halt|drill)\]|^clean cycles:|^Answer: |^steps='
$EventPattern = '^\[cycle \d+\] promoted:|^\[meta\] PROMOTED|rolled back|^\[halt\]|^\[drill\] result: FAIL'

function Get-Auto {
    <# AUTO settings + run count, or $null when autopilot is off. #>
    if (-not (Test-Path $AutoFile)) { return $null }
    $n = 10; $max = 24
    try {
        $j = Get-Content $AutoFile -Raw -ErrorAction Stop | ConvertFrom-Json
        if ($j.n -and "$($j.n)" -match '^\d{1,2}$' -and [int]$j.n -ge 1 -and [int]$j.n -le 30) { $n = [int]$j.n }
        if ($j.max_runs -and "$($j.max_runs)" -match '^\d{1,3}$' -and [int]$j.max_runs -ge 1 -and [int]$j.max_runs -le 100) { $max = [int]$j.max_runs }
    } catch { }
    $stamp = "t$((Get-Item $AutoFile).LastWriteTimeUtc.Ticks)"   # not ISO text: ConvertFrom-Json would turn it into a DateTime
    $runs = 0
    try {
        $st = Get-Content $AutoState -Raw -ErrorAction Stop | ConvertFrom-Json
        if ("$($st.auto_stamp)" -eq $stamp) { $runs = [int]$st.runs }
    } catch { }
    return @{ n = $n; max = $max; runs = $runs; stamp = $stamp }
}

function Add-AutoJobs($auto) {
    $t = "{0}-{1:d3}" -f (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss"), ($auto.runs + 1)   # unique even within one second
    foreach ($pair in @(@("$t-a-iterate", "iterate", @("-n", "$($auto.n)")), @("$t-b-export", "export", @()))) {
        Write-JsonFile (Join-Path $Queue "$($pair[0]).job") @{ id = $pair[0]; cmd = $pair[1]; args = $pair[2]; auto = $true }
    }
    Write-JsonFile $AutoState @{ auto_stamp = $auto.stamp; runs = ($auto.runs + 1); max_runs = $auto.max; updated = (Now-Utc) }
}

function Update-Digest([string]$Id, $Job, [int]$Rc, [string]$Note, [string]$Log) {
    try {
        $d = $null
        if (Test-Path $DigestFile) { try { $d = Get-Content $DigestFile -Raw | ConvertFrom-Json } catch { $d = $null } }
        $jobs = @(); $events = @()
        if ($d) { $jobs = @($d.jobs | Where-Object { $_ }); $events = @($d.events | Where-Object { $_ }) }
        $lines = @()
        if ($Log -and (Test-Path $Log)) { $lines = @(Get-Content $Log -Encoding UTF8 | Where-Object { $_ -match $SummaryPattern }) }
        foreach ($l in $lines) { if ($l -match $EventPattern) { $events += @{ at = (Now-Utc); job = $Id; text = "$l".Substring(0, [Math]::Min(300, "$l".Length)) } } }
        # 1.6.1: a `run` probe whose agent did not succeed exits 1; that is a result, not a job error.
        $failed = ($Rc -ne 0 -or $Note) -and -not ("$($Job.cmd)" -eq "run" -and $Rc -eq 1 -and -not $Note)
        if ($failed) { $events += @{ at = (Now-Utc); job = $Id; text = "job error: rc=$Rc $Note".Trim() } }
        $paused = $false
        if ($failed -and (Test-Path $AutoFile)) {
            Move-Item -Path $AutoFile -Destination (Join-Path $RunnerDir "AUTO.paused") -Force
            $events += @{ at = (Now-Utc); job = $Id; text = "autopilot paused (AUTO -> AUTO.paused)" }
            $paused = $true
        }
        $short = @($lines | Select-Object -Last 14 | ForEach-Object { "$_".Substring(0, [Math]::Min(240, "$_".Length)) })
        $jobs += @{ id = $Id; cmd = "$($Job.cmd)"; args = ((Get-JobArgs $Job) -join " "); rc = $Rc; note = $Note; ended = (Now-Utc); lines = $short }
        $jobs = @($jobs | Select-Object -Last 10)
        $events = @($events | Select-Object -Last 30)
        $a = Get-Auto
        $autoTxt = if ($a) { "on ($($a.runs)/$($a.max) runs, n=$($a.n))" } elseif (Test-Path (Join-Path $RunnerDir "AUTO.paused")) { "paused" } else { "off" }
        Write-JsonFile $DigestFile @{ updated = (Now-Utc); runner_version = $RunnerVersion; autopilot = $autoTxt; jobs = $jobs; events = $events }
    } catch {
        try { Add-Content -Path (Join-Path $RunnerDir "runner-errors.log") -Value "$(Now-Utc) digest: $($_.Exception.Message)" } catch { }
    }
}

# A job left in running\ means the runner or PC stopped mid-job.
Get-ChildItem -Path $Running -Filter *.job -ErrorAction SilentlyContinue | ForEach-Object {
    $id = $_.BaseName
    try { $j = Get-Content $_.FullName -Raw | ConvertFrom-Json } catch { $j = @{ cmd = "?"; args = @() } }
    Complete-Job $id $j -1 "" "interrupted (runner restarted)"
    Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue
}

Write-Host "ISA runner $RunnerVersion watching $Queue (isa: $IsaCmd)"
while ($true) {
    try {
        Confirm-Mirror
        $stopFile = Join-Path $RunnerDir "STOP"
        if (Test-Path $stopFile) { Remove-Item $stopFile -Force; Write-Heartbeat "stopped"; break }
        $restartFile = Join-Path $RunnerDir "RESTART"
        if (Test-Path $restartFile) {
            Remove-Item $restartFile -Force
            Write-Heartbeat "restarting"
            $mutex.ReleaseMutex(); $mutex.Dispose(); $mutex = $null
            if ($OnWindows) {
                $ps = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
                Start-Process -FilePath $ps -WindowStyle Hidden -ArgumentList @("-NoProfile", "-WindowStyle", "Hidden",
                    "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"")
            } else {
                Start-Process -FilePath (Get-Process -Id $PID).Path -ArgumentList @("-NoProfile", "-File", $PSCommandPath,
                    "-RunnerDir", $RunnerDir, "-IsaCmd", $IsaCmd, "-PollSeconds", "$PollSeconds")
            }
            break
        }
        if (Test-Path (Join-Path $RunnerDir "HOLD")) { Write-Heartbeat "hold"; Start-Sleep -Seconds $PollSeconds; continue }

        $next = Get-ChildItem -Path $Queue -Filter *.job -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
        if (-not $next) {
            $auto = Get-Auto
            if ($auto -and $auto.runs -lt $auto.max) { Add-AutoJobs $auto; continue }
            Write-Heartbeat "idle"; Start-Sleep -Seconds $PollSeconds; continue
        }

        $id = $next.BaseName
        $started = Now-Utc
        try {
            $job = Get-Content $next.FullName -Raw -ErrorAction Stop | ConvertFrom-Json
        } catch {
            Complete-Job $id @{ cmd = "?"; args = @() } -2 $started "unreadable job file: $($_.Exception.Message)"
            Remove-Item $next.FullName -Force -ErrorAction SilentlyContinue
            continue
        }
        if ("$($job.id)" -ne $id) { $job | Add-Member -NotePropertyName id -NotePropertyValue $id -Force }
        $why = Test-Job $job
        if ($why) {
            Complete-Job $id $job -2 $started "rejected: $why"
            Update-Digest $id $job -2 "rejected: $why" ""
            Remove-Item $next.FullName -Force -ErrorAction SilentlyContinue
            continue
        }

        if (($BackendCmds -contains "$($job.cmd)") -and -not (Test-Backend)) {
            Write-Heartbeat "waiting-backend" $id; Start-Sleep -Seconds $PollSeconds; continue
        }
        $runFile = Join-Path $Running $next.Name
        Move-Item -Path $next.FullName -Destination $runFile -Force -ErrorAction Stop
        $jobArgs = Get-JobArgs $job
        if ("$($job.cmd)" -eq "run") {   # the task text (validated above: no quote or shell metacharacter) as ONE argument
            $jobArgs[0] = if ($OnWindows) { '"' + $jobArgs[0] + '"' } else { '\"' + $jobArgs[0] + '\"' }
        }
        $argText = (@("$($job.cmd)") + $jobArgs) -join " "   # validated tokens only
        $log = Join-Path $Done "$id.log"
        $err = Join-Path $Done "$id.err.log"
        Write-Heartbeat "running" $id
        Set-KeepAwake $true
        $note = ""
        try {
            # cmd.exe does the redirection: no console window, no pipe buffers to drain.
            $psi = New-Object System.Diagnostics.ProcessStartInfo
            if ($OnWindows) {
                $psi.FileName = Join-Path $env:SystemRoot "System32\cmd.exe"
                $psi.Arguments = '/d /c ""' + $IsaCmd + '" ' + $argText + ' > "' + $log + '" 2> "' + $err + '""'
            } else {
                $psi.FileName = "/bin/sh"
                $psi.Arguments = "-c `"'$IsaCmd' $argText > '$log' 2> '$err'`""
            }
            $psi.UseShellExecute = $false
            $psi.CreateNoWindow = $true
            $p = [System.Diagnostics.Process]::Start($psi)
            $deadline = (Get-Date).AddHours($MaxJobHours)
            while (-not $p.WaitForExit(30000)) {
                Write-Heartbeat "running" $id
                Confirm-Mirror
                $cancel = Join-Path $RunnerDir "CANCEL"
                if ((Test-Path $cancel) -or ((Get-Date) -gt $deadline)) {
                    $note = if (Test-Path $cancel) { "cancelled" } else { "killed after $MaxJobHours h" }
                    Remove-Item $cancel -Force -ErrorAction SilentlyContinue
                    if ($OnWindows) { & taskkill.exe /PID $p.Id /T /F | Out-Null } else { $p.Kill() }
                    $p.WaitForExit(10000) | Out-Null
                    break
                }
            }
            $rc = if ($null -ne $p.ExitCode) { [int]$p.ExitCode } else { -3 }
        } catch {
            $rc = -3
            $note = "failed to start: $($_.Exception.Message)"
        } finally {
            Set-KeepAwake $false
        }
        # Merge stderr into the main log so one file tells the whole story.
        if ((Test-Path $err) -and (Get-Item $err).Length -gt 0) {
            Add-Content -Path $log -Value "`n--- stderr ---" -Encoding UTF8
            Get-Content $err | Add-Content -Path $log -Encoding UTF8
        }
        Remove-Item $err -Force -ErrorAction SilentlyContinue
        Complete-Job $id $job $rc $started $note
        Update-Digest $id $job $rc $note $log
        Remove-Item $runFile -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Heartbeat "error" ""
        try { Add-Content -Path (Join-Path $RunnerDir "runner-errors.log") -Value "$(Now-Utc) $($_.Exception.Message)" } catch { }
        Start-Sleep -Seconds $PollSeconds
    }
}
if ($mutex) { $mutex.ReleaseMutex() }
