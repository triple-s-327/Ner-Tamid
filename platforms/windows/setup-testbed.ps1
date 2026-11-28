<#
.SYNOPSIS
  One-time setup of ISA on the primary testbed (Ryzen 3 PRO 4350GE, 16 GB, Windows 11).

.DESCRIPTION
  1. Checks Python >= 3.10 (offers winget install of Python 3.13 if missing)
  2. Creates a virtual environment in %USERPROFILE%\ISA\venv and installs isa_core (editable)
  3. Checks Ollama (offers winget install if missing)
  4. Sets OLLAMA_CONTEXT_LENGTH=8192 for your user (Ollama must be restarted to pick it up)
  5. Pulls the model and writes %USERPROFILE%\ISA\isa.cmd
  6. Runs `isa health`
  Every install or persistent change asks first. Compatible with Windows PowerShell 5.1 and PowerShell 7.

  Run it ON ITS OWN (it asks y/N questions); run other commands only after it finishes.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\platforms\windows\setup-testbed.ps1
  powershell -ExecutionPolicy Bypass -File .\platforms\windows\setup-testbed.ps1 -Also7B
#>
[CmdletBinding()]
param(
    [string]$RepoDir = "",
    [string]$Model = "qwen2.5-coder:3b-instruct-q4_K_M",
    [switch]$Also7B,
    [switch]$Yes
)

# "Continue", not "Stop": Windows PowerShell 5.1 turns ANY stderr text from a native program
# (python, pip, ollama, winget) into a terminating error under "Stop". Native failures are
# detected via $LASTEXITCODE below; cmdlets that must not fail use -ErrorAction Stop.
$ErrorActionPreference = "Continue"

# Windows PowerShell 5.1 leaves $PSScriptRoot empty in param() defaults, so resolve here.
if (-not $RepoDir) {
    $scriptDir = $PSScriptRoot
    if (-not $scriptDir) { $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition }
    $RepoDir = (Resolve-Path -ErrorAction Stop (Join-Path $scriptDir "..\..")).Path
}
$IsaHome = Join-Path $env:USERPROFILE "ISA"
$Venv = Join-Path $IsaHome "venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"

function Confirm-Step([string]$Question) {
    if ($Yes) { return $true }
    $a = Read-Host "$Question [y/N]"
    return ($a -match '^(y|yes)$')
}

function Get-PythonCommand {
    foreach ($cand in @(@("py", "-3"), @("python"))) {
        $exe = $cand[0]
        $cmd = Get-Command $exe -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        # Skip the Microsoft Store placeholder (WindowsApps\python.exe), which is not a real Python.
        if ($cmd.Source -like "*\WindowsApps\*") { continue }
        $cmdArgs = @()
        if ($cand.Count -gt 1) { $cmdArgs = $cand[1..($cand.Count - 1)] }
        try {
            $ver = & $exe @cmdArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        } catch {
            continue
        }
        if ($LASTEXITCODE -eq 0 -and $ver) {
            $parts = "$ver".Trim().Split(".")
            if ($parts.Count -ge 2 -and [int]$parts[0] -eq 3 -and [int]$parts[1] -ge 10) {
                $list = @($exe) + $cmdArgs
                return ,$list
            }
        }
    }
    return $null
}

Write-Host "== ISA testbed setup ==" -ForegroundColor Cyan
Write-Host "Repo:  $RepoDir"
Write-Host "State: $IsaHome\state"

if (-not (Test-Path (Join-Path $RepoDir "pyproject.toml"))) {
    throw "pyproject.toml not found in $RepoDir. Run this script from inside the extracted isa folder."
}
New-Item -ItemType Directory -Force -Path $IsaHome -ErrorAction Stop | Out-Null

# 1. Python
$py = Get-PythonCommand
if (-not $py) {
    Write-Host "Python 3.10+ not found." -ForegroundColor Yellow
    if (Confirm-Step "Install Python 3.13 with winget?") {
        winget install -e --id Python.Python.3.13 --scope user --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) { throw "winget could not install Python (exit $LASTEXITCODE). If it reported Python as already installed, open a NEW PowerShell window and re-run this script." }
        Write-Host "Python installed. Open a NEW PowerShell window and re-run this script." -ForegroundColor Yellow
        exit 0
    }
    throw "Python 3.10+ is required."
}
$pyExe = $py[0]
$pyArgs = @()
if ($py.Count -gt 1) { $pyArgs = $py[1..($py.Count - 1)] }
Write-Host "Python: $(& $pyExe @pyArgs --version)"

# 2. venv + install
if (-not (Test-Path $VenvPy)) {
    & $pyExe @pyArgs -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
}
& $VenvPy -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed (exit $LASTEXITCODE)" }
$editable = ('{0}[web,dev]' -f $RepoDir)
& $VenvPy -m pip install -e $editable --quiet
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
Write-Host "isa_core installed into $Venv" -ForegroundColor Green

# 3. Ollama
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama not found." -ForegroundColor Yellow
    if (Confirm-Step "Install Ollama with winget?") {
        winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
        if ($LASTEXITCODE -ne 0) { throw "winget could not install Ollama (exit $LASTEXITCODE)" }
        Write-Host "Ollama installed. Open a NEW PowerShell window and re-run this script." -ForegroundColor Yellow
        exit 0
    }
    throw "Ollama is required for the windows-testbed profile."
}
Write-Host "Ollama: $(ollama --version)"

# 4. Context length (ISA prompts + history need more than a 2-4k window)
$ctx = [Environment]::GetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "User")
if ($ctx -ne "8192") {
    if (Confirm-Step "Set user environment variable OLLAMA_CONTEXT_LENGTH=8192?") {
        [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")
        Write-Host "Set. Quit Ollama from the system tray and start it again before running ISA." -ForegroundColor Yellow
    }
}

# 5. Models + launcher
ollama pull $Model
if ($LASTEXITCODE -ne 0) { throw "ollama pull $Model failed (is the Ollama app running?)" }
if ($Also7B) {
    ollama pull "qwen2.5-coder:7b-instruct-q4_K_M"
    if ($LASTEXITCODE -ne 0) { throw "ollama pull 7B failed" }
}

$shim = Join-Path $IsaHome "isa.cmd"
$shimText = "@echo off`r`n`"$VenvPy`" -m isa_core --platform windows-testbed %*`r`n"
[IO.File]::WriteAllText($shim, $shimText, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Launcher: $shim  (add $IsaHome to PATH, or call it by full path)" -ForegroundColor Green

# 6. Health
& $VenvPy -m isa_core --platform windows-testbed health
if ($LASTEXITCODE -ne 0) {
    Write-Host "Health check reported a problem (see above)." -ForegroundColor Yellow
    exit $LASTEXITCODE
}
Write-Host "`nNext:" -ForegroundColor Cyan
Write-Host "  $shim bench -n 3"
Write-Host "  $shim eval"
Write-Host "  $shim drill"
Write-Host "  $shim iterate -n 10"
