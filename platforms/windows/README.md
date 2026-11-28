# ISA on Windows

Two profiles share the same code:

| Profile | Machine | Inference | Default model |
|---|---|---|---|
| `windows-testbed` (**primary**) | Ryzen 3 PRO 4350GE (4C/8T), Vega iGPU, 16 GB | Ollama, CPU (Vulkan optional) | `qwen2.5-coder:3b-instruct-q4_K_M` |
| `windows-p4200` | Xeon + Quadro P4200 8 GB | Ollama, CUDA | `qwen2.5-coder:7b-instruct-q4_K_M` |

The testbed uses the 3B model on purpose: it is the same model as the Android APK, so prompts
evolved here carry over to the phone, and cycles run roughly 2–3× faster than 7B on this CPU.

## Setup (testbed)

1. Extract `isa-v2.3.6.zip` (or use the already-extracted folder) into the AI4AI folder, giving `...\AI4AI\isa\`.
2. In PowerShell, run the setup script **on its own** (it asks y/N questions, so don't paste other commands with it):
   ```powershell
   cd "<path-to-your-clone>\ner-tamid"
   powershell -ExecutionPolicy Bypass -File .\platforms\windows\setup-testbed.ps1
   ```
   It checks or installs Python and Ollama (asking first), creates `%USERPROFILE%\ISA\venv`,
   pulls the model, writes the launcher `%USERPROFILE%\ISA\isa.cmd`, and runs a health check.
3. If it set `OLLAMA_CONTEXT_LENGTH`, quit Ollama from the system tray, start it again, then re-run `isa health`.

Runtime state (prompts, logs, workspace) lives in `%USERPROFILE%\ISA\state` on local disk.
`isa export` writes ZIPs to `AI4AI\exports` so a file-sync client can pick them up.

## First session

```bat
%USERPROFILE%\ISA\isa.cmd bench -n 3      :: tokens/sec (first run includes model load)
%USERPROFILE%\ISA\isa.cmd eval            :: baseline score on the train suite
%USERPROFILE%\ISA\isa.cmd drill           :: rollback test: a sabotaged prompt must be rejected
%USERPROFILE%\ISA\isa.cmd iterate -n 10   :: self-improvement cycles
%USERPROFILE%\ISA\isa.cmd status          :: clean cycles / drill / Phase 2 unlock
%USERPROFILE%\ISA\isa.cmd export          :: ZIP of logs + prompt history to AI4AI\exports
%USERPROFILE%\ISA\isa.cmd reset-status    :: human: restart clean-cycle/drill count (old status archived)
%USERPROFILE%\ISA\isa.cmd adopt-seed      :: human reset: make the packaged seed prompt active
```

## Unattended runs (job runner)

The runner lets Claude queue ISA commands while you are away. Install once:
```powershell
cd "<path-to-your-clone>\ner-tamid"
powershell -ExecutionPolicy Bypass -File .\platforms\windows\install-runner.ps1
```
It registers a per-user Scheduled Task (no admin; falls back to a Startup shortcut) that starts hidden at logon,
watches `AI4AI\runner\queue`, runs one job at a time, and writes `runner\done\<id>.json` + `<id>.log`.
- **Allow-list:** health, status, logs, drill, export, `eval [--suite]`, `iterate -n 1..30`, `bench -n 1..10`,
  `history [--kind]`. Everything else (`run`, `manifest`, `reset-status`, `adopt-seed`, `--config`) is rejected.
- **Control files** in `AI4AI\runner`: `HOLD` (start nothing new), `CANCEL` (stop the current job), `STOP` (exit),
  `RESTART` (start a fresh runner, e.g. after an update).
- **Heartbeat:** `runner\heartbeat.json` is rewritten every 30 s.
- While a job runs, Windows is asked not to sleep; nothing in your power settings changes. For long unattended
  sessions keep the PC on and the Claude desktop app open (that is how Claude reaches the folder).
- Anyone who can write to the AI4AI folder (including via file sync) can queue allow-listed commands.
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

## Using the 7B model on the testbed

```bat
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
```
Then create `%USERPROFILE%\ISA\7b.yaml` containing:
```yaml
backend:
  model: qwen2.5-coder:7b-instruct-q4_K_M
```
and run `isa.cmd --config %USERPROFILE%\ISA\7b.yaml eval`.

Since 2.6.0 the testbed config already uses the 7B as the **reflection model** (`refiner.backend.model`: prompt
proposals and meta steps only; the 3B still runs every evaluation, so the pooled history is unchanged). The tag
must be pulled as above; `isa.cmd health` prints `refiner: ... -> reachable` once it is. Ollama keeps both models
loaded (3B ~2.5 GB + 7B ~5.5 GB at context 8192; the 7B idles out after 5 min and reloads in seconds per cycle).

## P4200 workstation

Same steps, but run `python -m isa_core --platform windows-p4200 ...`. Pascal GPUs need NVIDIA driver 570 or newer.

## Notes
- `run_python` runs in a child process (`python -E -s`) with the workspace as working directory, a
  timeout, and a minimal environment. That is containment, not a hard sandbox: the child runs
  with your user rights. `run_shell` is off by default (`tools.shell: true` in a `--config` file enables it).
- The eval suites, scoring and gate code are hash-checked against `isa_core/data/integrity.json`
  before every run. If you edit them on purpose, run `isa.cmd manifest` to approve the change.
