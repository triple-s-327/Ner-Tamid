# ISA on ODROID (Ubuntu) — M1S (CPU) and M2 (NPU)

Both boards run the same `isa_core` CLI and talk to a local OpenAI-compatible server.
**Status: not started on hardware** (same status as the top-level README). The M2 shim is written against rknn-llm 1.3.1.

| Board | SoC | Server | Profile | Default model |
|---|---|---|---|---|
| M1S, 8 GB | RK3566, 4× A55, no LLM NPU support | llama.cpp `llama-server` (CPU) | `odroid-m1s` | Qwen2.5-Coder-3B-Instruct Q4_K_M |
| M2, 16 GB | RK3588S2, 6 TOPS NPU | `rkllm_isa_server.py` (RKLLM, NPU) | `odroid-m2` | Qwen2.5-Coder-3B-Instruct, W8A8 `.rkllm` |

The Android and ODROID profiles are set up for the 3B. `windows-testbed` uses `qwen2.5-coder:14b-instruct-q4_K_M` and `windows-p4200` uses `qwen2.5-coder:7b-instruct-q4_K_M`, so a prompt copied from those Windows profiles is not automatically the same model. RKLLM 1.3.1 supports the RK3588/RK3576/RK3562 series only, so the M1S is CPU-only.

`odroid-m1s.yaml` sets `backend.base_url: http://127.0.0.1:8080/v1` and `backend.model: qwen2.5-coder-3b-instruct-q4_k_m`. The packaged service file starts `llama-server` with `--alias qwen2.5-coder-3b-instruct-q4_k_m` so `health` sees that id. State goes to `~/isa/state`.

**M1S speed:** 8 GB is plenty for 3B (about 2 GB); the A55 cores limit speed. If `bench` shows cycles are too slow, switch to 1.5B: download `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` from `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`, change `-m` and `--alias` in the service file, and run ISA with a `--config` file containing `backend: {model: qwen2.5-coder-1.5b-instruct-q4_k_m}`. The alias and `backend.model` must match, or `health` reports that the configured model is not listed.

**M2 sizing:** Rockchip's RK3588 benchmark lists Qwen2.5-1.5B W8A8 at about 16.7 tokens/s using 1.7 GB. 3B should use roughly 3.5 GB, well within 16 GB. A 7B model would also fit but runs several times slower, and it would break 3B parity with the phone.

The 3B Instruct model is licensed under the Qwen Research License, which does not permit commercial use. See the top-level README.

## M1S

Clone this repository, then from the repository root:

```bash
bash platforms/odroid/setup-m1s.sh "$PWD"    # builds llama-server, downloads model, installs isa_core
sudo cp platforms/odroid/isa-llama-server.service /etc/systemd/system/   # edit User= and paths first
sudo systemctl daemon-reload && sudo systemctl enable --now isa-llama-server
~/isa-venv/bin/python -m isa_core --platform odroid-m1s health
~/isa-venv/bin/python -m isa_core --platform odroid-m1s bench -n 2
```

`setup-m1s.sh` takes the repository path as its only argument (`usage: setup-m1s.sh /path/to/isa`). It installs OS packages, clones `https://github.com/ggml-org/llama.cpp` into `~/llama.cpp` when that directory is missing (default branch, `--depth 1`, not a pinned tag), builds `llama-server`, downloads `qwen2.5-coder-3b-instruct-q4_k_m.gguf` into `~/models`, creates `~/isa-venv`, and runs `pip install -e "$ISA_DIR[web]"`.

`isa-llama-server.service` defaults to `User=odroid`, `ExecStart=/home/odroid/llama.cpp/build/bin/llama-server`, model `/home/odroid/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf`, `--host 127.0.0.1 --port 8080 -c 8192 -t 4`. Edit those values to match the board before enabling the unit.

## M2 (NPU)

1. **Convert a model on an x86_64 Linux PC**:
   `pip install rknn-llm/rkllm-toolkit/packages/rkllm_toolkit-1.3.1-cp312-cp312-linux_x86_64.whl`,
   then edit `rknn-llm/examples/rkllm_api_demo/export/export_rkllm.py`:
   `modelpath` = a local download of `Qwen/Qwen2.5-Coder-3B-Instruct`, `device='cpu'`,
   `target_platform="RK3588"`, `quantized_dtype="W8A8"`, `num_npu_core=3`, and
   **`optimization_level=0`** (the script defaults to 1).
   Run it to get a `.rkllm` file.
   Float32 conversion of a 3B model needs about 12 GB RAM; close other apps or use `dtype="bfloat16"` if RAM is tight.
2. **Deploy the stock server files** with rknn-llm's
   `examples/rkllm_server_demo/build_rkllm_server_flask.sh` (copies `flask_server.py` and `lib/librkllmrt.so`).
3. **Run ISA's stateless shim instead of the stock server**:
   ```bash
   cd <dir-with-flask_server.py-and-lib>
   cp <path-to-clone>/platforms/odroid/rkllm_isa_server.py .
   python3 rkllm_isa_server.py --model /absolute/path/model.rkllm --port 8080
   ```
   The shim requires `--model` (absolute path to the `.rkllm` file). Defaults: `--host 127.0.0.1`, `--port 8080`, `--platform rk3588`. It reports the model id as the `.rkllm` filename without the extension (`rkllm_isa_server.py`). `odroid-m2.yaml` sets `backend.model: rkllm`, so either name the file `rkllm.rkllm` or pass `--config` with `backend.model` set to the id `/v1/models` returns. Otherwise `health` reports that `rkllm` is not listed.
   The stock server forwards only the newest user message and drops the system prompt, which breaks ISA's tool protocol. The shim sends the full conversation every time, with `keep_history = 0`.
4. From the repository root:
   ```bash
   python3 -m venv ~/isa-venv
   ~/isa-venv/bin/pip install -e ".[web]"
   ~/isa-venv/bin/python -m isa_core --platform odroid-m2 health
   ```

The M2 profile sets `structured: none` (RKLLM has no grammar-constrained decoding) and `evaluator.judge_weight: 0.2`, so replies are parsed leniently and invalid JSON costs a retry step. Expect a higher parse-failure rate than on llama.cpp. M1S keeps `judge_weight: 0.0`.

## Both boards
```bash
~/isa-venv/bin/python -m isa_core --platform <profile> eval
~/isa-venv/bin/python -m isa_core --platform <profile> drill
~/isa-venv/bin/python -m isa_core --platform <profile> iterate -n 10
~/isa-venv/bin/python -m isa_core --platform <profile> export
```

`<profile>` is `odroid-m1s` or `odroid-m2`. If you omit `--platform`, the default on Linux is `linux`, not an ODROID profile. Other commands are listed in the top-level README (`health`, `bench`, `run`, `status`, `history`, `logs`, and the human overrides).

## License note

`rkllm_isa_server.py` is part of this Program and is licensed under the GNU GPL v3. At runtime it loads the vendor's RKLLM library (`librkllmrt`), which is not redistributed here and remains under Rockchip's terms.
See `LICENSE.ADDITIONAL` for the additional permission that allows that combination.
