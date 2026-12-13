# ISA on Windows

Two profiles share the same code:

| Profile | Machine | Inference | Default model |
|---|---|---|---|
| `windows-testbed` (**primary**) | Ryzen 3 PRO 4350GE (4C/8T), Vega iGPU, 16 GB | Ollama, CPU (Vulkan optional) | `qwen2.5-coder:14b-instruct-q4_K_M` |
| `windows-p4200` | Xeon + Quadro P4200 8 GB | Ollama, CUDA | `qwen2.5-coder:7b-instruct-q4_K_M` |

The testbed profile (`isa_core/data/config/windows-testbed.yaml`) uses the 14B tag for both the task model and the refiner. The Android profile stays on the 3B. `setup-testbed.ps1` still defaults `-Model` to the 3B tag, so pass the 14B tag below or `health` will report that the configured model is not listed.

## Setup (testbed)

1. Clone this repository (Python 3.10 or newer). The setup script finds the repo from its own path (`platforms\windows` → repository root).
2. In PowerShell, run the setup script **on its own** (it asks y/N questions, so don't paste other commands with it):
   ```powershell
   cd <path-to-clone>\Ner-Tamid
   powershell -ExecutionPolicy Bypass -File .\platforms\windows\setup-testbed.ps1 -Model "qwen2.5-coder:14b-instruct-q4_K_M"
   ```
   It checks or installs Python and Ollama (asking first), creates `%USERPROFILE%\ISA\venv`,
   pulls the `-Model` tag, writes the launcher `%USERPROFILE%\ISA\isa.cmd` (`python -m isa_core --platform windows-testbed`), and runs a health check.
3. If it set `OLLAMA_CONTEXT_LENGTH`, quit Ollama from the system tray, start it again, then re-run `%USERPROFILE%\ISA\isa.cmd health`.

Runtime state (prompts, logs, workspace) lives in `%USERPROFILE%\ISA\state`.
`isa export` writes ZIPs to `%USERPROFILE%\ISA\exports` (`paths.exports_dir` in the testbed profile).

## First session

```bat
%USERPROFILE%\ISA\isa.cmd bench -n 3      :: tokens/sec (first run includes model load)
%USERPROFILE%\ISA\isa.cmd eval            :: baseline score on the train suite
%USERPROFILE%\ISA\isa.cmd drill           :: rollback test: a sabotaged prompt must be rejected
%USERPROFILE%\ISA\isa.cmd iterate -n 10   :: self-improvement cycles
%USERPROFILE%\ISA\isa.cmd status          :: clean cycles / drill / Phase 2 unlock
%USERPROFILE%\ISA\isa.cmd export          :: ZIP of logs + prompt history to %USERPROFILE%\ISA\exports
%USERPROFILE%\ISA\isa.cmd reset-status    :: human: restart clean-cycle/drill count (old status archived)
%USERPROFILE%\ISA\isa.cmd adopt-seed      :: human reset: make the packaged seed prompt active
```

## Unattended runs (job runner)

The runner executes allow-listed ISA commands from a queue so a session can continue while you are away. Install once, after setup has written `isa.cmd`:
```powershell
cd <path-to-clone>\Ner-Tamid
powershell -ExecutionPolicy Bypass -File .\platforms\windows\install-runner.ps1
```
It registers a per-user Scheduled Task (no admin; falls back to a Startup shortcut) that starts hidden at logon.
The queue lives in a `runner` directory beside the clone: `isa-runner.ps1` walks three levels up from `platforms\windows`, then into `runner`. A checkout at `C:\src\Ner-Tamid` uses `C:\src\runner`. It runs one job at a time and writes `runner\done\<id>.json` and `<id>.log`.
- **Allow-list:** `health`, `status`, `logs`, `drill`, `export`, `adopt-clean`; `eval [--suite train|holdout|pilot] [-n 1..10] [--probe NAME]`; `iterate -n 1..30`; `bench -n 1..10`; `history [--kind task|meta]`; `run "TASK" [-v]`; `rollback-to N` (task prompt, one version number); `seed-candidate --probe NAME`; `reset-status [--reason WORD]` where WORD is 1–60 characters from letters, digits, `.`, `_`, and `-`. Rejected: `manifest`, `adopt-seed`, `--config`, `--state`.
- **Control files** in that `runner` directory: `HOLD` (start nothing new), `CANCEL` (stop the current job), `STOP` (exit), `RESTART` (start a fresh runner, for example after an update).
- **Heartbeat:** `runner\heartbeat.json` is rewritten every 30 s.
- While a job runs, Windows is asked not to sleep; nothing in your power settings changes.
- Anyone who can write files into the `runner` directory can queue allow-listed commands.
- Remove: `install-runner.ps1 -Uninstall`.

## CPU vs iGPU (Vulkan)

On Windows, Ollama enables Vulkan by default. The Vega iGPU shares system RAM and has a
496 MB carve-out, so it may or may not beat the CPU. Measure both:

```powershell
# Vulkan (default): restart Ollama, then
& "$env:USERPROFILE\ISA\isa.cmd" bench -n 3
# CPU only: quit Ollama, then
$env:OLLAMA_VULKAN = "0"; ollama serve      # leave this window open
& "$env:USERPROFILE\ISA\isa.cmd" bench -n 3 # in a second window
```
Keep whichever is faster (to make CPU-only permanent, set `OLLAMA_VULKAN=0` as a user environment variable).

## Trying another model

The packaged testbed profile uses the 14B tag for evaluation and for the refiner. To point one run at a different tag, pull it and pass an overlay (this replaces `backend.model` only; set `refiner.backend.model` in the same file if the refiner should move too):

```bat
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
```
Then create `%USERPROFILE%\ISA\7b.yaml` containing:
```yaml
backend:
  model: qwen2.5-coder:7b-instruct-q4_K_M
```
and run `isa.cmd --config %USERPROFILE%\ISA\7b.yaml eval`.
`isa.cmd health` prints `refiner: ... -> reachable` when the refiner tag is pulled.

## P4200 workstation

This profile uses `qwen2.5-coder:7b-instruct-q4_K_M` (`isa_core/data/config/windows-p4200.yaml`). Pull that tag and run `python -m isa_core --platform windows-p4200 ...`. The `isa.cmd` launcher from testbed setup is pinned to `windows-testbed`. Pascal GPUs need NVIDIA driver 570 or newer.

## Notes
- `run_python` runs in a child process (`python -X utf8 -E -s`) with the workspace as working directory, a
  timeout, and a minimal environment. That is containment, not a hard sandbox: the child runs
  with your user rights. `run_shell` is off by default (`tools.shell: true` in a `--config` file enables it).
- The eval suites, scoring and gate code are hash-checked against `isa_core/data/integrity.json`
  before every run. If you edit them on purpose, run `isa.cmd manifest` to approve the change.
