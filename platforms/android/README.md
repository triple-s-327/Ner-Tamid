# ISA on Android (Pixel 9a, GrapheneOS)

Unattended APK: a foreground service runs ISA's iterate loop (same gate, prompts and in-process runner contract as the Windows job runner), gated by battery/charging/thermal, and reports over the LAN to a Windows PC.

This repository does not ship an APK, native `llama-server` libraries, or a signing key. Build those from the files in `platforms/android/`. Packaged `isa_core` in this tree is **2.9.0**. `buildozer.spec` still sets `version = 2.4.2`. `CHANGELOG.md` records APK **2.7.2** (live charger hold) with the APK's `isa_core` remaining 2.6.0. The Python adapter in this directory includes the 2.7.2 charger and HOLD behaviour.

## What runs where
- **Inference**: llama.cpp `llama-server` b11723 (ggml-org/llama.cpp 31288c9) on 127.0.0.1:8080, two static NDK r28c builds shipped as native libs: `libllama_server_cpu.so` (arm64, dotprod/i8mm/fp16) and `libllama_server_vk.so` (+ Vulkan backend for the Mali-G715). `platforms/android/droid.py` starts those names from the app native-library dir, with `--alias qwen2.5-coder-3b-instruct-q4_k_m` matching `isa_core/data/config/android.yaml`. ISA talks to the server with the shared OpenAI-compatible backend (`structured: json_schema`).
- **Accelerators**: on the first charging run the service measures CPU vs Vulkan GPU with an agent-sized prompt and keeps the faster (`accel.json`). If the GPU profile fails later it falls back to CPU and records `accel_fallback` in `service-status.json`.
  Not reachable from a third-party app on GrapheneOS: the Tensor TPU (only via AICore, a privileged Google app GrapheneOS does not grant) and LiteRT-LM's NPU path (Google Tensor G5/G6 only as of 2026-10). See the comments in `isa_core/data/config/android.yaml`.
- **Model**: Qwen2.5-Coder-3B-Instruct Q4_K_M (2.1 GB), downloaded once on first start from `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` at revision `f74adce6aa16316c625447af059dbebe4983757c`. `droid.py` checks size `2104932800` and SHA-256 `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`. The 3B Instruct weights are under the Qwen Research License (see the top-level README).
- **Power policy** (`power:` in `android.yaml`): charging = full (4 threads, GPU if faster; pauses only at thermal CRITICAL). Battery: this profile runs only on the charger (`battery.allowed: false`).
- **Charger state and holds (2.7.2 adapter)**: read live (every heartbeat, also under HOLD and during a job). Unplugged for 45 s = hold: the running job waits at its next model request (llama-server stopped, wake lock released). The status card power row reads `pause — on battery: runs only while charging` and the runner row reads `held: on battery: runs only while charging`. Back on the charger for 90 s = the job continues. The **HOLD** button holds a running job the same way (`held: HOLD`). No battery reading = treated as on battery (`no power data ...: treated as on battery`). "On the charger" means plugged in (`EXTRA_PLUGGED != 0`), including when a charge limit has stopped charging. `service-status.json` field `power_live.log` lists the transitions with times.
- **First start**: `service.py` adopts `platforms/android/seed_task.yaml` once on a fresh phone (Windows task prompt v113) and records the result in `isa_state/transfer-seed.json`.
- **Service start**: **Start service** starts the foreground service. Opening the app also starts the service when `runner/heartbeat.json` is stale (`main.py` `ensure_service`). After a reboot, `java/org/isa/isa_agent/BootReceiver.java` starts the service once the user has unlocked the device.

## Build (Linux x86_64)
Native libraries and the APK are not in this repository. From the repository root:

```bash
# llama-server for Android (both variants), from llama.cpp b11723
cmake -S llama.cpp -B build-android-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16
#  ... same + -DGGML_VULKAN=ON (needs host glslc, vulkan.hpp matching the NDK's VK_HEADER_VERSION, SPIRV-Headers)
cmake --build build-android-cpu --target llama-server && llvm-strip -o libllama_server_cpu.so build-android-cpu/bin/llama-server
# produce libllama_server_vk.so the same way from the Vulkan build
python platforms/android/stage.py --bins DIR_WITH_BOTH_SO
cd build/android && buildozer android debug
```

`stage.py` defaults `OUT` to `build/android`. `--bins` must contain `libllama_server_cpu.so` and `libllama_server_vk.so`. `stage.py` requires PyYAML 6.0.3 and copies `isa_core` plus the platform files listed in `stage.py`. `buildozer.spec` pins p4a commit `f644456401e90d2b9083481a6126e46b85c5ef36`, NDK 28c, API 35, min API 28. The debug APK is written under the staged project's `bin/` directory.

Offline unit tests (no device, no GGUF): `tests/test_android_droid.py`, `tests/test_v24.py`, `tests/test_v272.py`, and `tests/test_platforms.py` (`test_android_stage`). Live llama-server tests in `tests/test_android_droid.py` run only when `ISA_TEST_LLAMA_SERVER` and `ISA_TEST_GGUF` point at a host build of the same tag and a small GGUF.

## Install (once)
1. Build the debug APK as above. Copy that APK to the phone and open it. Allow "Install unknown apps" for the app you opened it from.
2. Open **ISA**. Allow notifications if asked. If the service is not running, tap **Start service**.
3. Tap **Battery: unrestricted** → Allow (otherwise Doze stalls unattended runs). On GrapheneOS also check Settings → Apps → ISA Agent → **Network** permission is on.
4. Keep the phone on Wi-Fi and charging for the first start (2.1 GB download, then the CPU/GPU measurement).
5. Read the **pairing code** (XXXX-XXXX-XXXX) on the ISA screen. On the Windows PC, write that code into `link.json` in the `android` directory that `platforms/windows/isa-runner.ps1` watches: the parent of the `runner` directory, then `android`. A checkout at `C:\src\Ner-Tamid` uses `C:\src\runner` and `C:\src\android\link.json`. Minimal file: `{"code": "XXXX-XXXX-XXXX"}`. Optional keys: `host`, `port` (default 8765), `subnet`. The Windows runner (1.9.3) starts `python -m isa_core.link mirror --dir <that android dir> --loop 300` while `link.json` exists, so the phone is mirrored every 5 minutes. See `platforms/windows/README.md` for installing the runner.
6. Turn on autopilot from the PC over the link, or tap **Autopilot** on the phone. Queue **Drill** (the rollback drill) from the phone or the runner. The drill must pass before Phase 2 can unlock (`phase2.enabled: true` in `android.yaml` still requires `status.phase2_unlocked`).

## Files on the phone (app-private)
`files/isa_state` (prompts, logs, exports, `transfer-seed.json`) · `files/runner` (queue, done, digest.json, heartbeat.json, AUTO, HOLD, CANCEL) · `files/models` · `isa-android.yaml` · `service-status.json` · `llama-server.log` · `accel.json` · `link.json` (pairing code).

## Known limits
- `llama-server` is executed from the app native-library dir (`droid.py`). If start fails, `service-status.json` shows the error.
- The LAN link is plain HTTP with signed requests and responses: contents are readable on that network, and writes still need the pairing code (`isa_core/link.py`).
- This repository does not contain a prebuilt APK. `buildozer.spec` `version = 2.4.2` is the version string Buildozer will stamp unless you change it. `versionName` patches must keep the same string length.

## Signing key
Keystores are gitignored (`*.keystore`, `*.jks`). Keep a debug keystore outside the repository (standard debug values: alias `androiddebugkey`, store/key password `android`). Copy it to `~/.android/debug.keystore` before `buildozer android debug`, or sign with `apksigner`, so new APKs install over the existing app.

A Python-only change can be shipped by patching `assets/private.tar` of a previous APK. `platforms/android/patch_apk.py` replaces matching members, rewrites the p4a `private_version` in `resources.arsc`, updates `versionName` / `versionCode`, gzip-compresses `private.tar`, zipaligns, signs, and checks the result:

```
python platforms/android/patch_apk.py PREV.apk . OUT.apk --old-version 2.4.2 --new-version 2.5.0 \
  --old-code 102820402 --new-code 102820500 --keystore <path-to-debug.keystore> \
  --build-tools <build-tools 35 dir> [--extra droid.py main.py isa.kv service.py]
```

The second argument is the repository root (`patch_apk.py` reads `isa_core/` and `platforms/android/` under it). `versionName` must keep its length (in-place patch of the binary manifest). `versionCode` = 1028 followed by `MMmmpp` (2.4.2 → `102820402`, 2.5.0 → `102820500`). `--extra` names files under `platforms/android/`.

2.7.1: `--boot-receiver org.isa.isa_agent.BootReceiver --add-dex BootReceiver.dex` adds the boot start (manifest via `axml_patch.py`, receiver source in `java/`; build the dex with `javac --release 8 -cp android.jar` against a stub of `ServiceIsaworker`, then `d8 --min-api 28 --lib android.jar`). When the base APK already has the receiver and dex, omit both flags: `--boot-receiver` is idempotent, `--add-dex` is not.
