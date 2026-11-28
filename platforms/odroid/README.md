# ISA on ODROID (Ubuntu) — M1S (CPU) and M2 (NPU)

Both boards run the same `isa_core` CLI and talk to a local OpenAI-compatible server.
**Status: written against current upstream docs, not yet run on the boards.**

| Board | SoC | Server | Profile | Default model |
|---|---|---|---|---|
| M1S, 8 GB | RK3566, 4× A55, no LLM NPU support | llama.cpp `llama-server` (CPU) | `odroid-m1s` | Qwen2.5-Coder-3B-Instruct Q4_K_M |
| M2, 16 GB | RK3588S2, 6 TOPS NPU | `rkllm_isa_server.py` (RKLLM, NPU) | `odroid-m2` | Qwen2.5-Coder-3B-Instruct, W8A8 `.rkllm` |

All ISA platforms use the same 3B coder model, so prompts improved on one device carry over to the others.
RKLLM 1.3.1 supports the RK3588/RK3576/RK3562 series only, so the M1S is CPU-only.

**M1S speed:** 8 GB is plenty for 3B (about 2 GB); the A55 cores limit speed. If `bench` shows cycles are too slow,
switch to 1.5B: download `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` from `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF`,
change `-m`/`--alias` in the service file, and run ISA with a `--config` file containing
`backend: {model: qwen2.5-coder-1.5b-instruct-q4_k_m}`.

**M2 sizing:** Rockchip's RK3588 benchmark lists Qwen2.5-1.5B W8A8 at about 16.7 tokens/s using 1.7 GB.
3B should use roughly 3.5 GB, well within 16 GB. A 7B model would also fit but runs several times slower,
and it would break model parity with the other devices.

## M1S

```bash
bash platforms/odroid/setup-m1s.sh ~/isa       # builds llama-server, downloads model, installs isa_core
sudo cp platforms/odroid/isa-llama-server.service /etc/systemd/system/   # edit User=/paths first
sudo systemctl daemon-reload && sudo systemctl enable --now isa-llama-server
~/isa-venv/bin/python -m isa_core --platform odroid-m1s health
~/isa-venv/bin/python -m isa_core --platform odroid-m1s bench -n 2
```

## M2 (NPU)

1. **Convert a model on an x86_64 Linux PC** (WSL2 Ubuntu on the Windows testbed works):
   `pip install rknn-llm/rkllm-toolkit/packages/rkllm_toolkit-1.3.1-cp312-cp312-linux_x86_64.whl`,
   then edit `rknn-llm/examples/rkllm_api_demo/export/export_rkllm.py`:
   `modelpath` = a local download of `Qwen/Qwen2.5-Coder-3B-Instruct`, `device='cpu'`,
   `target_platform="RK3588"`, `quantized_dtype="W8A8"`, `num_npu_core=3`, and
   **`optimization_level=0`** (Rockchip's benchmark notes say level 0 gives the optimized runtime; the script defaults to 1).
   Run it to get a `.rkllm` file.
   Float32 conversion of a 3B model needs about 12 GB RAM, so on the 16 GB testbed close other apps or use `dtype="bfloat16"`.
2. **Deploy the stock server files** with rknn-llm's
   `examples/rkllm_server_demo/build_rkllm_server_flask.sh` (copies `flask_server.py` and `lib/librkllmrt.so`).
3. **Run ISA's stateless shim instead of the stock server**:
   ```bash
   cd <workshop>/rkllm_server
   cp ~/isa/platforms/odroid/rkllm_isa_server.py .
   python3 rkllm_isa_server.py --model /abs/path/model.rkllm --port 8080
   ```
   The stock server forwards only the newest user message and drops the system prompt, which
   breaks ISA's tool protocol. The shim sends the full conversation every time, with no carried-over history.
4. ```bash
   pip install -e ~/isa[web]
   python -m isa_core --platform odroid-m2 health
   ```

The M2 profile sets `structured: none` (RKLLM has no grammar-constrained decoding), so replies are parsed leniently
and invalid JSON costs a retry step. Expect a higher parse-failure rate than on llama.cpp.

## Both boards
```bash
python -m isa_core --platform <profile> eval
python -m isa_core --platform <profile> drill
python -m isa_core --platform <profile> iterate -n 10
python -m isa_core --platform <profile> export
```

## License note

`rkllm_isa_server.py` is part of this Program and is licensed under the GNU GPL v3. At runtime it loads the
vendor's RKLLM library (`librkllmrt`), which is not redistributed here and remains under Rockchip's terms.
See `LICENSE.ADDITIONAL` for the additional permission that allows that combination.
