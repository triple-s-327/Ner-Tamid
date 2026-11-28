# ISA on Android (Pixel 9a, GrapheneOS) — v2.4

Unattended APK: a foreground service runs ISA's iterate loop (same gate, prompts and runner contract as Windows),
gated by battery/charging/thermal, and reports over the home Wi-Fi to the Windows PC (AI4AI\android).

## What runs where
- **Inference**: llama.cpp `llama-server` b11723 (ggml-org/llama.cpp 31288c9) on 127.0.0.1:8080, two static
  NDK r28c builds shipped as native libs: `libllama_server_cpu.so` (arm64, dotprod/i8mm/fp16) and
  `libllama_server_vk.so` (+ Vulkan backend for the Mali-G715). ISA talks to it with the shared OpenAI-compatible
  backend (json_schema), exactly as on Windows (Ollama) and ODroid (llama-server).
- **Accelerators**: on the first charging run the service measures CPU vs Vulkan GPU with an agent-sized prompt and
  keeps the faster (`accel.json`). If the GPU profile fails later it falls back to CPU and says so.
  Not reachable from a third-party app on GrapheneOS: the Tensor TPU (only via AICore, a privileged Google app
  GrapheneOS does not grant; [GrapheneOS forum](https://discuss.grapheneos.org/d/41853-local-llms-on-the-pixel-10-pro-fold-are-cpu-only-anyone-gotten-the-tpu-working))
  and LiteRT-LM's NPU path (Google Tensor G5/G6 only as of 2026-10; [LiteRT-LM NPU](https://developers.google.cn/edge/litert/next/litert_lm_npu)).
- **Model**: Qwen2.5-Coder-3B-Instruct Q4_K_M (2.1 GB), downloaded once on first start from
  `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF@f74adce6`, SHA-256 `724fb256…30b7` verified.
- **Power policy** (`power:` in android.yaml): charging = full (4 threads, GPU if faster; pauses only at thermal
  CRITICAL). Battery: this phone runs only on the charger (`battery.allowed: false`, 2.5.3).
- **Charger state and holds (APK 2.7.2)**: read live (every heartbeat, also under HOLD and during a job). Unplugged
  for 45 s = hold: the running job waits at its next model request (llama-server stopped, wake lock released,
  runner row `held: on battery: runs only while charging`); back on the charger for 90 s = it continues where it
  stopped. The **HOLD** button now holds a running job the same way. No battery reading = treated as on battery.
  "On the charger" = plugged in, also when a charge limit has stopped the charging. What to expect after an
  unplug: within about 1-4 minutes (the model call in flight + 45 s) the power row reads `pause - on battery...`
  and the runner row `held: ...`; service-status.json `power_live.log` lists the transitions with times.
- **First start**: task prompt = Windows v113 (one-time transfer, recorded in `transfer-seed.json`).

## Install (once)
1. Copy `AI4AI\android\isa_agent-2.4.0-arm64-v8a-debug.apk` to the phone (a file-sync app or USB) and open it.
   Allow "Install unknown apps" for the app you opened it from.
2. Open **ISA** → **Start service** → allow notifications.
3. Tap **Battery: unrestricted** → Allow (otherwise Doze stalls runs on battery). On GrapheneOS also check
   Settings → Apps → ISA Agent → **Network** permission is on.
4. Keep the phone on home Wi-Fi and charging for the first ~30 min (2.1 GB download, then the CPU/GPU measurement).
5. Read the **pairing code** (XXXX-XXXX-XXXX) on the ISA screen and give it to Claude. Claude writes
   `AI4AI\android\link.json`; the Windows runner (1.7.0) then mirrors the phone every 5 minutes.
6. Claude turns on autopilot over the link (or tap **Autopilot**). The **Drill** must pass before #6 can count.

## Files on the phone (app-private)
`files/isa_state` (prompts, logs, exports) · `files/runner` (queue, done, digest.json, heartbeat.json, AUTO, HOLD)
· `files/models` · `service-status.json` · `llama-server.log` · `accel.json` · `link.json` (pairing code).

## Build (Linux x86_64)
```bash
# llama-server for Android (both variants), from llama.cpp b11723
cmake -S llama.cpp -B build-android-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16
#  ... same + -DGGML_VULKAN=ON (needs host glslc, vulkan.hpp matching the NDK's VK_HEADER_VERSION, SPIRV-Headers)
cmake --build build-android-cpu --target llama-server && llvm-strip -o libllama_server_cpu.so build-android-cpu/bin/llama-server
python platforms/android/stage.py OUT --bins DIR_WITH_BOTH_SO
cd OUT && buildozer android debug     # buildozer 1.6.0, p4a f644456, NDK 28c, API 35
```
Unit and live tests: `tests/test_android_droid.py` (set ISA_TEST_LLAMA_SERVER / ISA_TEST_GGUF to run the live ones
against a host build of the same tag), `tests/test_v24.py`.

## Known limits
- Exec of llama-server from the native-library dir is the standard Android pattern, but it has not run on a
  GrapheneOS device yet: the first `health` job is the test. If it fails, `service-status.json` shows the error.
- LAN link is plain HTTP with signed requests/responses: contents are readable on the Wi-Fi, never writable without
  the pairing code.

## Signing key (2.4.1+)
Debug key kept at `AI4AI\android\keys\isa-debug.keystore` (standard debug values: alias androiddebugkey,
store/key password android). Copy it to `~/.android/debug.keystore` before `buildozer android debug`, or sign with
`apksigner sign --ks isa-debug.keystore`, so new APKs install over the existing app instead of needing an uninstall.
A Python-only change can be shipped by patching assets/private.tar of the previous APK; then also set the
`private_version` string in resources.arsc to a new 40-hex value (p4a re-extracts the app only when it changes).
assets/private.tar is GZIP-compressed (p4a reads it via GZIPInputStream); write it back with gzip and check
`gzip -t` plus a `tar xzf` of the asset taken from the signed APK before shipping (2.4.1 shipped it uncompressed
and could not start). `platforms/android/patch_apk.py` (2.5.0) does all of this and the checks:

```
python platforms/android/patch_apk.py PREV.apk <repo root> OUT.apk --old-version 2.4.2 --new-version 2.5.0 \
  --old-code 102820402 --new-code 102820500 --keystore AI4AI/android/keys/isa-debug.keystore \
  --build-tools <build-tools 35 dir> [--extra droid.py main.py isa.kv service.py]
```
versionName must keep its length (in-place patch of the binary manifest); versionCode = 1028 + MMmmpp.
2.7.1: `--boot-receiver org.isa.isa_agent.BootReceiver --add-dex BootReceiver.dex` adds the boot start (manifest
via axml_patch.py, receiver source in java/; build the dex with `javac --release 8 -cp android.jar` against a stub
of ServiceIsaworker, then `d8 --min-api 28 --lib android.jar`). When the base APK is 2.7.1 or
later, omit both flags: it already has them (--boot-receiver is idempotent, --add-dex is not).
