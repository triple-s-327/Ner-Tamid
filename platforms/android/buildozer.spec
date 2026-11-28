[app]
title = ISA Agent
package.name = isa_agent
package.domain = org.isa
source.dir = .
source.include_exts = py,kv,yaml,json
source.exclude_dirs = bin,libs,.buildozer
version = 2.4.2
# PyYAML 6.0.3 is vendored as pure Python by stage.py (no Android wheel; p4a installs binary wheels only)
requirements = python3,kivy==2.3.1,pyjnius,certifi
# v2.4: unattended foreground service (own process). specialUse: long on-device compute has no other FGS type
# without the 6 h/day cap that Android 15 puts on dataSync.
services = Isaworker:service.py:foreground:sticky:foregroundServiceType=specialUse
android.permissions = INTERNET,WAKE_LOCK,FOREGROUND_SERVICE,FOREGROUND_SERVICE_SPECIAL_USE,POST_NOTIFICATIONS,REQUEST_IGNORE_BATTERY_OPTIMIZATIONS
# llama.cpp b11723 llama-server builds (CPU and CPU+Vulkan), exec'd from the native-library dir
android.add_libs_arm64_v8a = libs/arm64-v8a/*.so
android.api = 35
android.minapi = 28
android.ndk = 28c
android.ndk_api = 28
android.archs = arm64-v8a
android.allow_backup = False
android.accept_sdk_license = True
android.release_artifact = apk
# keep .py sources: protected files are SHA-256 verified every cycle (#9) and feed the history key
android.no-byte-compile-python = True
p4a.branch = develop
p4a.commit = f644456401e90d2b9083481a6126e46b85c5ef36
orientation = portrait
fullscreen = 0

[buildozer]
log_level = 2
warn_on_root = 0
