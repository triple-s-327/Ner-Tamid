# Ner Tamid (נר תמיד)

**Ner Tamid** is a white-hat penetration tester that espouses the values of Torah and Talmud. It is being built to assess only
systems its owner controls or is authorized in writing to test, within a scope file enforced in its configuration, and
to refuse anything outside that scope (in development: the scope file and the security tasks do not exist yet). Its engine is **ISA (Iterative Self-improving Agent)**: a local LLM agent built on a ReAct loop that improves
its own prompts through automated, statistically gated evaluation and refinement.

Mission (the owner): in its most simple form, Ner Tamid is to be an AI with strong morals and values.

Ner Tamid is meant to run on any machine. It spreads **only** as voluntary, removable published repositories like this
one: nothing installs itself, and everything it sets up can be removed.

> **Status: research prototype.** ISA core **2.9.0** (eval suite v5: English reasoning tasks plus Hebrew and
> Hebrew/English tasks on Genesis 1–4). The self-improvement loop, gate, rollback drill and integrity checks run
> unattended on the Windows testbed. The Torah- and Talmud-study features themselves are TODO: today the suites use
> biblical text only as task data.

## How it works

```
                    ┌────────── train suite results ──────────┐
                    ▼                                          │
 meta-prompt (L1) ──► refiner proposes task prompt (L0) ──► evaluate (train) ──► GATE
        ▲                                                                       │
        │ Phase 2 only: meta-optimizer (L2, fixed) proposes a new L1;           ├─ promote: significant gain
        │ judged on the HOLDOUT suite, depth capped at 1                        │           AND nothing significantly worse
        └───────────────────────────────────────────────────────────────────── └─ reject: active prompt untouched (rollback)
```

- **One contract:** every backend implements `chat(messages, schema)`. Ollama, the llama.cpp server and the RKLLM
  shim are OpenAI-compatible HTTP; Android runs a bundled `llama-server` with the same contract.
- **Scoring:** deterministic checks (exact answers, file contents, tool use, step limits). An optional LLM judge
  (`evaluator.judge_weight`) can add up to that weight.
- **Gate:** every evaluation of the active prompt is pooled per task. A candidate becomes active only if a task group
  passes significantly more often (one-sided test), no group or task passes significantly less often, and the net pass
  rate rose. Otherwise the active pointer never moves, so rollback is automatic.
- **Fixed wire format:** the JSON protocol and tool list are appended by code; refinement can change strategy and
  wording but never the protocol.
- **Integrity:** eval suites, the meta-optimizer prompt and the scoring, gate and rollback code are SHA-256 checked
  against `isa_core/data/integrity.json` at start and before every cycle. A mismatch halts the loop. Approving a
  deliberate change is a human step: `python -m isa_core manifest`.
- **Phase 2** (meta-prompt optimisation) runs only when enabled, after at least 10 clean cycles and a passed rollback
  drill.

## Supported platforms

| Profile | Hardware | Inference | Status |
|---|---|---|---|
| `windows-testbed` | Windows 11, 4-core Ryzen, 16 GB, CPU only | Ollama (CPU; Vulkan optional) | primary testbed, running |
| `windows-p4200` | Windows, NVIDIA Quadro P4200 8 GB | Ollama (CUDA, driver ≥ 570) | profile ready, untested |
| `linux` | any Linux host | llama.cpp `llama-server` or Ollama | profile ready (TODO: confirm tested) |
| `android` | Pixel 9a, GrapheneOS | bundled llama.cpp `llama-server` (CPU / Vulkan) | APK built and run on device |
| `odroid-m1s` | RK3566, 8 GB, CPU only | llama.cpp `llama-server` | not started on hardware |
| `odroid-m2` | RK3588S2 NPU, 16 GB | Rockchip RKLLM via `platforms/odroid/rkllm_isa_server.py` | not started on hardware |

Models are **not** included. Download a Qwen2.5-Coder Instruct GGUF yourself. Packaged tags:
`windows-testbed` uses `qwen2.5-coder:14b-instruct-q4_K_M` for both the task model and the refiner,
`windows-p4200` uses `qwen2.5-coder:7b-instruct-q4_K_M`, and the Android and ODROID profiles are set up for the 3B.
The `linux` profile sets `model: local` and expects that name to match the server you started.

- The **7B and 14B** Instruct models are licensed under Apache-2.0.
- The **3B** Instruct model, including the GGUF the Android app downloads on first start, is licensed under the
  [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE), which does **not**
  permit commercial use. For commercial use, point your profile at a model whose license allows it (for example the 7B).

## Quick start (Linux or macOS, Python ≥ 3.10)

The shell steps below use a Unix virtualenv. On Windows, use `platforms/windows/README.md` instead.

1. Start llama.cpp on the port the `linux` profile already uses:
   ```bash
   llama-server -m <model.gguf> --port 8080 --alias local
   ```
   `isa_core/data/config/linux.yaml` sets `base_url: http://127.0.0.1:8080/v1` and `model: local`.
   If you started the server another way and `health` says that model is not listed, set `backend.model` to an id the server reports.
   For Ollama, pull a tag (for example `ollama pull qwen2.5-coder:7b-instruct-q4_K_M`) and set
   `backend.base_url: http://127.0.0.1:11434/v1` and `backend.model` to that tag.
   Edit `linux.yaml`, or pass another file with `--config`.
2. Install and test:
   ```bash
   git clone https://github.com/triple-s-327/Ner-Tamid.git
   cd Ner-Tamid
   python -m venv .venv && . .venv/bin/activate
   pip install -e ".[dev,web]"
   python -m pytest -q
   ```
3. Run the `linux` profile:
   ```bash
   python -m isa_core --platform linux health
   python -m isa_core --platform linux eval        # baseline on the train suite
   python -m isa_core --platform linux drill       # a sabotaged prompt must be rejected
   python -m isa_core --platform linux iterate -n 10
   python -m isa_core --platform linux status
   ```

Windows: see `platforms/windows/README.md` (`setup-testbed.ps1`, optional unattended job runner).
Android: see `platforms/android/README.md` (Kivy/Buildozer APK). ODROID: see `platforms/odroid/README.md`.
The Android guide still names the original machine's folders and an APK file that is not in this repository.
The ODROID guide still says every platform uses the 3B model; `windows-testbed` is the 14B tag and `windows-p4200` is the 7B.

## Commands

`<profile>` is one of `windows-testbed`, `windows-p4200`, `linux`, `android`, `odroid-m1s`, `odroid-m2`.
If you omit `--platform`, the default is `linux`, or `windows-testbed` when the host is Windows.

```
python -m isa_core --platform <profile> health
python -m isa_core --platform <profile> bench [-n N]
python -m isa_core --platform <profile> run "task" [-v]
python -m isa_core --platform <profile> eval [--suite train|holdout|pilot] [-n RUNS] [--probe NAME]
python -m isa_core --platform <profile> drill | iterate -n N | status | history [--kind task|meta] | logs | export
python -m isa_core --platform <profile> seed-candidate --probe NAME       # human: next iterate gates this probe
python -m isa_core --platform <profile> reset-status [--reason TEXT]      # human: restart the clean-cycle/drill count
python -m isa_core --platform <profile> adopt-seed [--kind task|meta]     # human: make the packaged seed active
python -m isa_core --platform <profile> adopt-clean                        # human: hygiene-clean the active task prompt
python -m isa_core --platform <profile> rollback-to N [--kind task|meta]  # human: make version N active again
python -m isa_core manifest                                               # human: approve changes to protected files
```

`eval --suite` defaults to `train`. `eval -n` is clamped to 1..10. `eval --probe NAME` reads
`<state>/probes/NAME.yaml` and does not replace the active prompt. `iterate -n` defaults to 10; `bench -n` defaults to 3.

## Repository layout

- `isa_core/` — shared package: config, backends, agent, tools, evaluator, loop, meta, integrity, logging, CLI
- `platforms/` — machine setup outside the shared package (`windows/`, `android/`, `odroid/`)
- `tests/` — pytest suite (simulated model, real tools, fake HTTP server)

`isa_core/data/` holds the per-platform configs, seed prompts, eval suites (`train`, `holdout`, `pilot`), and `integrity.json`.

## Safety

White-hat by design: inference runs locally; tools run in a per-task workspace with a minimal environment (tokens
and keys are dropped from child processes); the device link is defensive and meant only for the owner's own devices;
every self-change is eval-gated and reversible. The optional `web` tool fetches pages and DuckDuckGo results when a
profile enables it. TODO: a written threat model and a statement on network use.

To remove: delete the clone and its state folder (`state_dir` in your profile; on Windows `%USERPROFILE%\ISA`), and on
Windows run `platforms\windows\install-runner.ps1 -Uninstall` if you installed the runner.

## Texts

The Hebrew and English task data are Genesis 1–4 from *Tanach with Text Only* (tanach.us, Westminster Leningrad
Codex; public domain) and *The Holy Scriptures: A New Translation* (JPS 1917; public domain), both as published on
Sefaria.

## License

Copyright (C) 2026 triple-s-327. Licensed under the **GNU General Public License v3.0** (see `LICENSE`).

An additional permission under GPLv3 section 7 (see `LICENSE.ADDITIONAL`) lets this Program be combined with
proprietary vendor hardware runtime libraries and NPU or accelerator runtimes, such as Rockchip RKLLM
(`librkllmrt`), when those runtimes are obtained separately from the vendor. The exception does not cover any
other proprietary software.

## Credits

Created and maintained by [triple-s-327](https://github.com/triple-s-327).
