"""Android adapter helpers (v2.4): model download, llama-server supervisor, accelerator autotune, power probe.

Pure Python + stdlib, so everything except `android_power_probe` / `android_dirs` runs and is tested on Linux
against a host build of the same llama-server tag.

Binaries (bundled in the APK's native-library dir, the only place a third-party app may exec from):
  libllama_server_cpu.so   llama.cpp b11723, CPU only (armv8.2-a+dotprod+i8mm+fp16)
  libllama_server_vk.so    same tag + Vulkan backend (Mali-G715). Separate binary on purpose: a Vulkan
                           driver failure can never take down the CPU / battery profile.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from isa_core.tools.web import _ssl_context   # certifi-backed context (shared with the web tools)

LLAMA_TAG = "b11723"   # ggml-org/llama.cpp 31288c9c66e59377f7788d920678a565bb89dd37


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    size: int
    sha256: str
    alias: str


# Qwen/Qwen2.5-Coder-3B-Instruct-GGUF @ f74adce6aa16316c625447af059dbebe4983757c (HF LFS oid = SHA-256)
MODEL = ModelSpec(
    name="qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    url=("https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/"
         "f74adce6aa16316c625447af059dbebe4983757c/qwen2.5-coder-3b-instruct-q4_k_m.gguf"),
    size=2104932800,
    sha256="724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7",
    alias="qwen2.5-coder-3b-instruct-q4_k_m",
)


# -- model download ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ensure_model(models_dir: Path, spec: ModelSpec = MODEL,
                 progress: Optional[Callable[[str, int, int], None]] = None,
                 opener=None) -> Path:
    """Download (resumable) and verify the model. A verified file is marked with <name>.ok."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dest, part, ok = models_dir / spec.name, models_dir / (spec.name + ".part"), models_dir / (spec.name + ".ok")
    report = progress or (lambda *a: None)
    if dest.exists() and ok.exists() and ok.read_text().strip() == spec.sha256 and dest.stat().st_size == spec.size:
        return dest
    if dest.exists() and dest.stat().st_size == spec.size:       # e.g. copied in by hand: verify, don't refetch
        report("verifying", spec.size, spec.size)
        if sha256_file(dest) == spec.sha256:
            ok.write_text(spec.sha256)
            return dest
        dest.unlink()
    # v2.4.1: p4a's Python has no system CA store, so HTTPS needs the bundled certifi context
    # (2.4.0 used the default context -> CERTIFICATE_VERIFY_FAILED on every attempt).
    opener = opener or urllib.request.build_opener(urllib.request.HTTPSHandler(context=_ssl_context()))
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        if have > spec.size:
            part.unlink()
            have = 0
        if have < spec.size:
            req = urllib.request.Request(spec.url, headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with opener.open(req, timeout=60) as resp:
                    if have and getattr(resp, "status", 206) != 206:     # server ignored Range: start over
                        have = 0
                    with open(part, "ab" if have else "wb") as fh:
                        last = 0.0
                        while True:
                            b = resp.read(1 << 20)
                            if not b:
                                break
                            fh.write(b)
                            have += len(b)
                            if time.monotonic() - last > 2:
                                report("downloading", have, spec.size)
                                last = time.monotonic()
            except (urllib.error.URLError, OSError) as e:
                report(f"retry {attempt + 1}: {e}", have, spec.size)
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
        if part.exists() and part.stat().st_size == spec.size:
            report("verifying", spec.size, spec.size)
            if sha256_file(part) != spec.sha256:
                part.unlink()
                raise RuntimeError("model SHA-256 mismatch: download discarded")
            os.replace(part, dest)
            ok.write_text(spec.sha256)
            report("ready", spec.size, spec.size)
            return dest
    raise RuntimeError("model download failed after 6 attempts")


# -- llama-server supervisor ------------------------------------------------------------------------
class ServerError(RuntimeError):
    pass


def _get(url: str, timeout: float = 5.0) -> dict:
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, body: dict, timeout: float) -> dict:
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with op.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class LlamaServer:
    """Starts / restarts llama-server for a profile {"threads": int, "gpu_layers": int}."""

    def __init__(self, bin_dir: Path, model_path: Path, log_path: Path, *, alias: str = MODEL.alias,
                 port: int = 8080, ctx: int = 8192, cpu_bin: str = "libllama_server_cpu.so",
                 vk_bin: str = "libllama_server_vk.so"):
        self.bin_dir, self.model_path, self.log_path = Path(bin_dir), Path(model_path), Path(log_path)
        self.alias, self.port, self.ctx = alias, port, ctx
        self.cpu_bin, self.vk_bin = cpu_bin, vk_bin
        self.proc: Optional[subprocess.Popen] = None
        self.profile: Optional[dict] = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def argv(self, profile: dict) -> list:
        ngl = int(profile.get("gpu_layers") or 0)
        exe = self.bin_dir / (self.vk_bin if ngl > 0 else self.cpu_bin)
        return [str(exe), "-m", str(self.model_path), "--alias", self.alias, "--host", "127.0.0.1",
                "--port", str(self.port), "-c", str(self.ctx), "-np", "1",
                "-t", str(int(profile.get("threads") or 4)), "-ngl", str(ngl),
                # 2.5.7: no host-RAM prompt cache (llama.cpp default 8192 MiB, PR 16391). Each eval prompt's
                # KV state was kept in anonymous memory: +11 MB/min until the phone's low-memory killer fired.
                "--cache-ram", "0"]

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def health(self) -> bool:
        try:
            return _get(self.base + "/health", 3).get("status") == "ok"
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(15)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(10)
            self.proc = None
        self.profile = None

    def start(self, profile: dict, timeout: float = 300.0) -> None:
        self.stop()
        argv = self.argv(profile)
        if not Path(argv[0]).exists():
            raise ServerError(f"llama-server binary missing: {argv[0]}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv[1:])}\n".encode())
        log.flush()
        self.proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     close_fds=True)
        log.close()
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                self.proc = None
                raise ServerError(f"llama-server exited rc={rc} while loading (see {self.log_path.name})")
            if self.health():
                self.profile = dict(profile)
                return
            time.sleep(1.0)
        self.stop()
        raise ServerError(f"llama-server not healthy after {timeout:.0f}s")

    def ensure(self, profile: dict) -> None:
        if self.running() and self.profile == dict(profile) and self.health():
            return
        self.start(profile)

    def probe(self, max_tokens: int = 48) -> dict:
        """One timed completion with an agent-sized prompt. Returns llama-server timings + sanity."""
        sys_text = ("You are ISA, an agent that answers with one JSON object per step. "
                    "Tools: run_python(code), read_file(path), write_file(path, text). ") * 12
        body = {"model": self.alias, "max_tokens": max_tokens, "temperature": 0.0,
                "messages": [{"role": "system", "content": sys_text},
                             {"role": "user", "content": "Reply with JSON {\"answer\": <the sum of 2 and 3>}"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {
                    "type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}}}}
        out = _post(self.base + "/v1/chat/completions", body, timeout=900)
        t = out.get("timings") or {}
        content = out["choices"][0]["message"]["content"] or ""
        try:
            sane = json.loads(content).get("answer") == 5
        except (ValueError, AttributeError):
            sane = False
        return {"pp_tps": float(t.get("prompt_per_second") or 0), "tg_tps": float(t.get("predicted_per_second") or 0),
                "prompt_n": int(t.get("prompt_n") or 0), "sane": bool(sane), "content": content[:80]}


def agent_cost(pp_tps: float, tg_tps: float, prompt_tokens: int = 1500, gen_tokens: int = 150) -> float:
    """Seconds for one agent step: long prompt (cached partly in practice), short JSON reply."""
    if pp_tps <= 0 or tg_tps <= 0:
        return float("inf")
    return prompt_tokens / pp_tps + gen_tokens / tg_tps


def autotune(server: LlamaServer, threads: int, candidates=(0, 99), cache: Optional[Path] = None,
             log=print) -> int:
    """Pick gpu_layers for the charging profile by measured agent-step cost; result cached per binary+model."""
    key = None
    if cache is not None:
        stamp = []
        for n in (server.cpu_bin, server.vk_bin):
            p = server.bin_dir / n
            stamp.append(f"{n}:{p.stat().st_size if p.exists() else 0}")
        key = f"{LLAMA_TAG}|{'|'.join(stamp)}|{server.model_path.name}|t{threads}|{list(candidates)}"
        c = _read(cache)
        if c.get("key") == key and "gpu_layers" in c:
            return int(c["gpu_layers"])
    results = []
    for ngl in candidates:
        try:
            server.start({"threads": threads, "gpu_layers": ngl}, timeout=600)
            server.probe(8)                                   # warm-up (shader compile, page-in)
            r = server.probe()
            r["gpu_layers"] = ngl
            r["cost_s"] = agent_cost(r["pp_tps"], r["tg_tps"])
            if not r["sane"]:
                r["cost_s"] = float("inf")
        except Exception as e:                                # a failing backend is a result, not a crash
            r = {"gpu_layers": ngl, "error": f"{type(e).__name__}: {e}"[:200], "cost_s": float("inf")}
        log(f"[accel] gpu_layers={ngl}: " + json.dumps({k: v for k, v in r.items() if k != "content"}))
        results.append(r)
    server.stop()
    best = min(results, key=lambda r: r["cost_s"])
    choice = int(best["gpu_layers"]) if best["cost_s"] != float("inf") else 0
    if cache is not None:
        cache.write_text(json.dumps({"key": key, "gpu_layers": choice, "results": results,
                                     "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1, default=str))
    return choice


def _read(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


# -- Android-only: dirs and power ---------------------------------------------------------------------
def android_context():
    from jnius import autoclass  # type: ignore
    svc = autoclass("org.kivy.android.PythonService").mService
    if svc is not None:
        return svc
    return autoclass("org.kivy.android.PythonActivity").mActivity


def android_native_lib_dir() -> Path:
    return Path(android_context().getApplicationInfo().nativeLibraryDir)


def power_snapshot(plugged: int, level: int, scale: int, power_saver: bool, thermal: int, screen_on: bool,
                   status: int = 0):
    """v2.7.2: PowerSnapshot from the raw BatteryManager / PowerManager values (pure; tested off Android).

    `charging` means "on a charger" (EXTRA_PLUGGED != 0), not "the battery is taking charge": with a charge
    limit or a full battery EXTRA_STATUS reads NOT_CHARGING (4) or FULL (5) while the phone is still powered
    from the charger, and ISA may run. `plugged` and `status` ride along for the status files.
    """
    from isa_core.power import PowerSnapshot
    pct = int(round(100.0 * level / scale)) if level >= 0 and scale > 0 else 0
    snap = PowerSnapshot(charging=int(plugged) != 0, level=pct, power_saver=bool(power_saver),
                         thermal=int(thermal), screen_on=bool(screen_on))
    snap.plugged, snap.status = int(plugged), int(status)
    return snap


def android_power_probe():
    """PowerSnapshot from BatteryManager / PowerManager. No permission needed."""
    from jnius import autoclass, cast  # type: ignore
    ctx = android_context()
    Intent, IntentFilter = autoclass("android.content.Intent"), autoclass("android.content.IntentFilter")
    BM = autoclass("android.os.BatteryManager")
    sticky = ctx.registerReceiver(None, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    if sticky is None:               # v2.7.2: no reading is an error (PowerWatch counts it), not "0 %, unplugged"
        raise RuntimeError("no ACTION_BATTERY_CHANGED sticky intent")
    Context = autoclass("android.content.Context")
    pm = cast("android.os.PowerManager", ctx.getSystemService(Context.POWER_SERVICE))
    return power_snapshot(sticky.getIntExtra(BM.EXTRA_PLUGGED, 0), sticky.getIntExtra(BM.EXTRA_LEVEL, -1),
                          sticky.getIntExtra(BM.EXTRA_SCALE, 100), pm.isPowerSaveMode(),
                          pm.getCurrentThermalStatus(), pm.isInteractive(),
                          sticky.getIntExtra(BM.EXTRA_STATUS, 0))


class WakeLock:
    """Partial wake lock held only while a job runs (Doze would otherwise stall a cycle on battery)."""

    def __init__(self, tag: str = "isa:job"):
        from jnius import autoclass, cast  # type: ignore
        Context = autoclass("android.content.Context")
        PM = autoclass("android.os.PowerManager")
        pm = cast("android.os.PowerManager", android_context().getSystemService(Context.POWER_SERVICE))
        self._wl = pm.newWakeLock(PM.PARTIAL_WAKE_LOCK, tag)
        self._wl.setReferenceCounted(False)

    def acquire(self, hours: float = 12) -> None:
        self._wl.acquire(int(hours * 3600 * 1000))

    def release(self) -> None:
        if self._wl.isHeld():
            self._wl.release()


# -- v2.5.4: why did the service process die? (ActivityManager exit reasons, API 30+) ---------------------
EXIT_REASONS = {0: "UNKNOWN", 1: "EXIT_SELF", 2: "SIGNALED", 3: "LOW_MEMORY", 4: "CRASH", 5: "CRASH_NATIVE",
                6: "ANR", 7: "INITIALIZATION_FAILURE", 8: "PERMISSION_CHANGE", 9: "EXCESSIVE_RESOURCE_USAGE",
                10: "USER_REQUESTED", 11: "USER_STOPPED", 12: "DEPENDENCY_DIED", 13: "OTHER", 14: "FREEZER",
                15: "PACKAGE_STATE_CHANGE", 16: "PACKAGE_UPDATED"}


def exit_reason_name(code) -> str:
    try:
        return EXIT_REASONS.get(int(code), f"REASON_{code}")
    except (TypeError, ValueError):
        return "UNKNOWN"


def android_exit_reasons(limit: int = 8) -> list:
    """The last `limit` process deaths of this app as the OS recorded them (every process of the
    package: the service, the UI; llama-server is not an app process and has none). Each entry:
    pid, process, reason (name), status (signal/exit code), importance, rss_mb, pss_mb, at (UTC),
    description (the system's own note, e.g. the low-memory-killer or phantom-process text)."""
    from jnius import autoclass, cast  # type: ignore
    ctx = android_context()
    Context = autoclass("android.content.Context")
    am = cast("android.app.ActivityManager", ctx.getSystemService(Context.ACTIVITY_SERVICE))
    infos = am.getHistoricalProcessExitReasons(ctx.getPackageName(), 0, int(limit))
    out = []
    for i in range(infos.size()):
        info = cast("android.app.ApplicationExitInfo", infos.get(i))
        ts = int(info.getTimestamp())
        out.append({"pid": int(info.getPid()), "process": str(info.getProcessName() or ""),
                    "reason": exit_reason_name(info.getReason()), "status": int(info.getStatus()),
                    "importance": int(info.getImportance()),
                    "rss_mb": int(info.getRss()) // 1024, "pss_mb": int(info.getPss()) // 1024,
                    "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts / 1000.0)),
                    "description": str(info.getDescription() or "")[:300]})
    return out


def boot_at() -> str:
    """v2.7.1 (APK): ISO UTC time this device last booted (now - SystemClock.elapsedRealtime); '' off
    Android. Tells a death with no OS exit record apart: reboot vs force-stop / unrecorded kill."""
    try:
        from jnius import autoclass  # type: ignore
        up_ms = int(autoclass("android.os.SystemClock").elapsedRealtime())
    except Exception:
        return ""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - up_ms / 1000.0))


def exit_summary(reasons: list, process_suffix: str = "service", after: str = "", boot: str = "") -> str:
    """One line about the most recent death of the service process, for the runner's interruption
    event and the heartbeat: 'LOW_MEMORY status=9 rss=812MB at 02:38Z: <description>'.
    v2.6.0 `after` (ISO UTC): a record older than that moment belongs to an earlier process (the OS
    keeps the last record even when the latest death left none: reboot, force-stop) -- 10-23 the
    10-22 PACKAGE_UPDATED record was reported as the 10-23 exit. Such a record is reported as stale.
    v2.7.1 `boot` (ISO UTC, boot_at()): when the device booted after the previous process's last
    sample, a death without a fresh record was the reboot (GrapheneOS auto-reboot, power-off)."""
    rebooted = bool(boot and after and boot > after)
    reboot_note = f"device rebooted at {boot[11:16]}Z (last sample {after[11:16]}Z)" if rebooted else ""
    for r in reasons:
        if process_suffix in r.get("process", "") or len(reasons) == 1:
            at = str(r.get("at", ""))
            if after and at and at < after:
                if rebooted:
                    return f"{reboot_note}; previous record {r.get('reason')} at {at[:16]}Z"
                return (f"no OS exit record for the last death (reboot or force-stop?); "
                        f"previous record {r.get('reason')} at {at[:16]}Z")
            d = f": {r['description']}" if r.get("description") else ""
            return (f"last exit {r.get('reason')} status={r.get('status')} rss={r.get('rss_mb')}MB "
                    f"at {at[11:16]}Z{d}")
    return reboot_note


# -- memory telemetry (v2.5.6: why LOW_MEMORY kills the service every ~80 min) -------------------------
_MEMINFO_KEYS = ("MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "SwapFree", "Shmem",
                 "Unevictable", "Mlocked")
_STATUS_KEYS = {"VmRSS": "rss_mb", "VmSwap": "swap_mb", "RssAnon": "anon_mb", "RssFile": "file_mb",
                "RssShmem": "shmem_mb", "VmHWM": "hwm_mb"}


def _kb_to_mb(line: str) -> int:
    return int(line.split()[1]) // 1024


def meminfo(proc_root: str = "/proc") -> dict:
    """System memory from /proc/meminfo in MB (keys above); {} if unreadable."""
    out = {}
    try:
        for line in Path(proc_root, "meminfo").read_text().splitlines():
            k = line.split(":")[0]
            if k in _MEMINFO_KEYS:
                out[k] = _kb_to_mb(line)
    except (OSError, ValueError, IndexError):
        pass
    return out


def proc_mem(pid: int, proc_root: str = "/proc") -> dict:
    """One process from /proc/<pid>/status: name, uid and its memory in MB; {} if gone/unreadable."""
    out: dict = {"pid": int(pid)}
    try:
        for line in Path(proc_root, str(pid), "status").read_text().splitlines():
            k = line.split(":")[0]
            if k == "Name":
                out["name"] = line.split(":", 1)[1].strip()[:40]
            elif k == "Uid":
                out["uid"] = int(line.split()[1])
            elif k in _STATUS_KEYS:
                out[_STATUS_KEYS[k]] = _kb_to_mb(line)
    except (OSError, ValueError, IndexError):
        return {}
    return out


def own_processes(proc_root: str = "/proc", uid: Optional[int] = None) -> list:
    """Every visible process of this app's uid (Android's hidepid shows no others): the service, the UI
    and llama-server, with their RSS/swap in MB, largest first."""
    uid = os.getuid() if uid is None else uid
    procs = []
    try:
        names = os.listdir(proc_root)
    except OSError:
        return procs
    for n in names:
        if n.isdigit():
            pm = proc_mem(int(n), proc_root)
            if pm and pm.get("uid") == uid:
                procs.append(pm)
    procs.sort(key=lambda d: -(d.get("rss_mb") or 0))
    return procs


def android_memory_info() -> dict:
    """ActivityManager.getMemoryInfo(): the low-memory killer's own view, MB. Raises off-device."""
    from jnius import autoclass, cast  # type: ignore
    ctx = android_context()
    Context = autoclass("android.content.Context")
    am = cast("android.app.ActivityManager", ctx.getSystemService(Context.ACTIVITY_SERVICE))
    mi = autoclass("android.app.ActivityManager$MemoryInfo")()
    am.getMemoryInfo(mi)
    return {"avail_mb": int(mi.availMem) // (1024 * 1024), "threshold_mb": int(mi.threshold) // (1024 * 1024),
            "total_mb": int(mi.totalMem) // (1024 * 1024), "low": bool(mi.lowMemory)}


def mem_snapshot(server_pid: Optional[int] = None, proc_root: str = "/proc", with_am: bool = True) -> dict:
    """One sample: {at, sys (meminfo), am (ActivityManager, device only), procs (own uid), llama_mb}."""
    snap = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sys": meminfo(proc_root),
            "procs": own_processes(proc_root)}
    if with_am:
        try:
            snap["am"] = android_memory_info()
        except Exception:
            pass
    if server_pid:
        pm = proc_mem(server_pid, proc_root)
        if pm:
            snap["llama_mb"] = pm.get("rss_mb")
            snap["llama_swap_mb"] = pm.get("swap_mb")
    return snap


def mem_brief(snap: dict) -> dict:
    """The few numbers worth carrying in the heartbeat / status card."""
    sys_, am = snap.get("sys", {}), snap.get("am", {})
    b = {"avail_mb": am.get("avail_mb", sys_.get("MemAvailable")), "swap_free_mb": sys_.get("SwapFree"),
         "llama_mb": snap.get("llama_mb"), "procs_mb": sum(int(p.get("rss_mb") or 0) for p in snap.get("procs", []))}
    if "threshold_mb" in am:
        b["threshold_mb"] = am["threshold_mb"]
    if am.get("low"):
        b["low"] = True
    return b


class MemLog:
    """Rolling memory log (runner/mem-log.json): one sample per `interval_s`, the last `keep` kept, so the
    minutes before an OS kill are on record and mirrored to the PC (/mem-log)."""

    def __init__(self, path: Path, keep: int = 240, interval_s: float = 60.0):
        self.path, self.keep, self.interval_s = Path(path), int(keep), float(interval_s)
        self._last = 0.0
        try:
            self.samples = list((json.loads(self.path.read_text()) or {}).get("samples", []))[-self.keep:]
        except (OSError, ValueError, AttributeError):
            self.samples = []

    def last(self) -> Optional[dict]:
        return self.samples[-1] if self.samples else None

    def add(self, snap: dict, force: bool = False, **tags) -> bool:
        now = time.monotonic()
        if not force and self._last and now - self._last < self.interval_s:
            return False
        self._last = now
        self.samples = (self.samples + [dict(snap, **tags)])[-self.keep:]
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"at": snap.get("at"), "keep": self.keep, "interval_s": self.interval_s,
                                       "samples": self.samples}))
            os.replace(tmp, self.path)
        except OSError:
            pass
        return True


def last_mem_note(path: Path) -> str:
    """'mem before exit: avail 412MB, llama 2730MB, swap free 0MB at 12:46Z' from the previous
    process's mem-log (read before this process overwrites it); '' if none."""
    try:
        s = (json.loads(Path(path).read_text()) or {}).get("samples") or []
    except (OSError, ValueError, AttributeError):
        return ""
    if not s:
        return ""
    b = mem_brief(s[-1])

    def mb(v):   # v2.6.0: "llama ?MB" when llama-server was not running at that sample (was "NoneMB")
        return "?MB" if v is None else f"{v}MB"
    return (f"mem before exit: avail {mb(b.get('avail_mb'))}, llama {mb(b.get('llama_mb'))}, "
            f"swap free {mb(b.get('swap_free_mb'))} at {str(s[-1].get('at', ''))[11:16]}Z")


def last_mem_at(path: Path) -> str:
    """ISO UTC time of the previous process's last mem-log sample ('' if none): anything that died
    before it was not that process (exit_summary `after`)."""
    try:
        s = (json.loads(Path(path).read_text()) or {}).get("samples") or []
    except (OSError, ValueError, AttributeError):
        return ""
    return str(s[-1].get("at", "")) if s else ""


# -- v2.7.2 (APK): live charger state, hysteresis, and a gate that holds a running job ------------------
# Why (the owner 2026-11-13: "does not recognise on/off charger, slow to HOLD if ever"): the runner read the
# power state only between jobs and after each cycle of an iterate (median 1.2 h, max 6.5 h on the phone),
# so an unplugged phone kept running the model, and showing "charging", until the cycle ended; under HOLD
# it never read it at all ("no power data"). The gate below holds the job at its next model request.
def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class PowerWatch:
    """Charger state with hysteresis, read on demand by whoever asks (runner tick, heartbeat, job gate).

    `snapshot()` is what a power policy sees. Its `charging` turns False only after `unplug_grace_s` of
    unplugged readings and True again only after `plug_grace_s` of plugged readings (wall-clock time, so a
    suspended phone still counts). Fail closed: with no valid reading yet, or `fail_limit` failed readings
    in a row, the answer is "not on a charger" and `status()["error"]` says why.
    """

    def __init__(self, probe: Callable, *, unplug_grace_s: float = 45.0, plug_grace_s: float = 90.0,
                 fail_limit: int = 3, max_age_s: float = 15.0, keep: int = 20, wall: Callable[[], float] = time.time):
        self.probe = probe
        self.unplug_grace_s, self.plug_grace_s = float(unplug_grace_s), float(plug_grace_s)
        self.fail_limit, self.max_age_s, self.keep, self.wall = int(fail_limit), float(max_age_s), int(keep), wall
        self._lock = threading.RLock()
        self._raw = None              # last valid PowerSnapshot
        self._raw_at = 0.0
        self._tried_at: Optional[float] = None
        self._on: Optional[bool] = None   # filtered "on a charger"; None until the first valid reading
        self._since: Optional[float] = None   # when the raw reading first disagreed with _on
        self._fails, self._error = 0, ""
        self.log: list = []           # last `keep` transitions / gate events (goes into service-status.json)

    def note(self, event: str, **kw) -> None:
        with self._lock:
            self.log.append(dict({"at": _iso(self.wall()), "event": event}, **kw))
            del self.log[:-self.keep]

    def sample(self) -> None:
        now = self.wall()
        try:
            snap = self.probe()
            if snap is None:
                raise RuntimeError("probe returned no data")
            raw = bool(snap.charging)
        except Exception as e:           # counted; the service keeps running and keeps asking
            with self._lock:
                self._tried_at = now
                self._fails += 1
                self._error = f"{type(e).__name__}: {e}"[:160]
                if self._fails == self.fail_limit:
                    self.note("no power data", error=self._error)
            return
        with self._lock:
            if self._fails >= self.fail_limit:
                self.note("power data back")
            self._tried_at = self._raw_at = now
            self._raw, self._fails, self._error = snap, 0, ""
            if self._on is None:
                self._on, self._since = raw, None
                self.note("first reading", on_charger=raw, level=snap.level)
            elif raw == self._on:
                self._since = None
            else:
                if self._since is None or now < self._since:    # a clock step back restarts the wait
                    self._since = now
                if now - self._since >= (self.plug_grace_s if raw else self.unplug_grace_s):
                    self._on, self._since = raw, None
                    self.note("plugged in" if raw else "unplugged", on_charger=raw, level=snap.level)

    def fresh(self) -> None:
        with self._lock:
            now = self.wall()
            stale = self._tried_at is None or now - self._tried_at >= self.max_age_s or now < self._tried_at
        if stale:
            self.sample()

    @property
    def known(self) -> bool:
        with self._lock:
            return self._on is not None and self._fails < self.fail_limit

    def snapshot(self):
        """PowerSnapshot for a power policy. Never None (see class docstring: fail closed)."""
        from isa_core.power import PowerSnapshot
        self.fresh()
        with self._lock:
            if self._on is None or self._fails >= self.fail_limit:
                return PowerSnapshot(charging=False, level=0)
            r = self._raw
            return PowerSnapshot(charging=bool(self._on), level=r.level, power_saver=r.power_saver,
                                 thermal=r.thermal, screen_on=r.screen_on)

    def status(self) -> dict:
        with self._lock:
            r, known = self._raw, self._on is not None and self._fails < self.fail_limit
            out = {"on_charger": bool(self._on) if known else None,
                   "plugged": getattr(r, "plugged", None), "battery_status": getattr(r, "status", None),
                   "level": getattr(r, "level", None), "thermal": getattr(r, "thermal", None),
                   "read_at": _iso(self._raw_at) if r is not None else "", "error": self._error,
                   "log": [dict(x) for x in self.log]}
            if self._since is not None and r is not None:
                out["pending"] = f"{'plugged in' if r.charging else 'unplugged'} for {int(self.wall() - self._since)} s"
            return out


class JobGate:
    """Holds the running job at its next model request while `reason()` is non-empty.

    `install(cls)` wraps `cls._request` (the one HTTP entry of the OpenAI-compatible backend) so that the
    job's own thread waits here before a request goes out; isa_core itself is not changed. A hold never
    reaches the agent as an error and never changes a reply: the request is only sent later. Other threads
    and requests outside a job (`begin()` .. `end()`) pass straight through. `on_hold(why)` runs once when
    a hold starts (stop llama-server, drop the wake lock); `on_release()` once when it ends (it may raise:
    retried `release_tries` times, then the request goes out and fails like any server outage).
    """

    def __init__(self, reason: Callable[[], str], *, on_hold: Optional[Callable[[str], None]] = None,
                 on_release: Optional[Callable[[], None]] = None, poll_s: float = 5.0, min_hold_s: float = 30.0,
                 release_tries: int = 3, wall: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, note: Optional[Callable[..., None]] = None):
        self.reason, self.on_hold, self.on_release = reason, on_hold, on_release
        self.poll_s, self.min_hold_s, self.release_tries = float(poll_s), float(min_hold_s), int(release_tries)
        self.wall, self.sleep, self.note = wall, sleep, note or (lambda *a, **k: None)
        self._thread: Optional[int] = None
        self.job = ""
        self.held = ""                # why the job is held right now ('' = not held)
        self.holds, self.held_s, self.error = 0, 0.0, ""

    def begin(self, job_id: str = "") -> None:
        self._thread, self.job, self.held = threading.get_ident(), str(job_id), ""

    def end(self) -> None:
        self._thread, self.job, self.held = None, "", ""

    def _why(self) -> str:
        try:
            return str(self.reason() or "")
        except Exception as e:            # a broken reason must not park the job for ever
            self.error = f"reason failed: {type(e).__name__}: {e}"[:160]
            return ""

    def wait(self) -> float:
        """Called before every backend request. Returns the seconds held (0.0 = not held)."""
        if self._thread is None or self._thread != threading.get_ident():
            return 0.0
        why = self._why()
        if not why:
            return 0.0
        t0 = self.wall()
        self.held, self.holds = why, self.holds + 1
        self.note("job held", job=self.job, why=why)
        try:
            if self.on_hold:
                self.on_hold(why)
        except Exception as e:
            self.error = f"on_hold failed: {type(e).__name__}: {e}"[:160]
        tries = 0
        while True:
            self.sleep(self.poll_s)
            why = self._why()
            if why:
                self.held = why
                continue
            if 0 <= self.wall() - t0 < self.min_hold_s:
                continue
            try:
                if self.on_release:
                    self.on_release()
                self.error = ""
                break
            except Exception as e:        # e.g. llama-server did not come up: stay held and try again
                tries += 1
                self.error = f"on_release failed ({tries}/{self.release_tries}): {type(e).__name__}: {e}"[:160]
                if tries >= self.release_tries:
                    break
        dt = max(0.0, self.wall() - t0)
        self.held_s += dt
        self.held = ""
        self.note("job released", job=self.job, held_s=int(dt), **({"error": self.error} if self.error else {}))
        return dt

    def install(self, cls, attr: str = "_request") -> bool:
        """Wrap `cls.attr` once; a second install only points the existing wrapper at this gate."""
        orig = getattr(cls, attr, None)
        if not callable(orig):
            return False
        ref = getattr(orig, "_isa_gate_ref", None)
        if ref is not None:
            ref[0] = self
            return True
        ref = [self]

        def gated(obj, *a, **kw):
            ref[0].wait()
            return orig(obj, *a, **kw)
        gated._isa_gate_ref, gated.__wrapped__, gated.__name__ = ref, orig, getattr(orig, "__name__", attr)
        setattr(cls, attr, gated)
        return True


class PowerControl:
    """What service.py wires into the runner (the tests wire it the same way).

      runner power_probe  = snapshot          hysteresis-filtered, never None
      runner on_heartbeat += heartbeat_extra  live power in every heartbeat (also under HOLD), "held: ..." state
      backend             <- install()        the job gate
    The gate holds a running job when the live policy says pause (unplugged, thermal, ...) or the HOLD file
    exists; before 2.7.2 both only took effect between jobs / after the cycle.
    """

    def __init__(self, probe: Callable, power_cfg: Optional[dict], hold_file: Path, *,
                 on_hold: Optional[Callable[[str], None]] = None, on_release: Optional[Callable[[], None]] = None,
                 unplug_grace_s: float = 45.0, plug_grace_s: float = 90.0, poll_s: float = 5.0,
                 min_hold_s: float = 30.0, wall: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        from isa_core.power import PowerPolicy
        self.watch = PowerWatch(probe, unplug_grace_s=unplug_grace_s, plug_grace_s=plug_grace_s, wall=wall)
        self.hold_file = Path(hold_file)
        self._policy, self._plock = PowerPolicy(power_cfg), threading.Lock()   # own policy: own hysteresis
        self.gate = JobGate(self.hold_reason, on_hold=on_hold, on_release=on_release, poll_s=poll_s,
                            min_hold_s=min_hold_s, wall=wall, sleep=sleep, note=self.watch.note)

    def snapshot(self):
        return self.watch.snapshot()

    def decision(self):
        snap = self.watch.snapshot()
        with self._plock:
            dec = self._policy.decide(snap)
        if dec.mode == "pause" and not self.watch.known:
            err = self.watch.status()["error"]
            dec.reason = "no power data" + (f" ({err})" if err else "") + ": treated as on battery"
        return dec

    def hold_reason(self) -> str:
        if self.hold_file.exists():
            return "HOLD"
        dec = self.decision()
        return dec.reason if dec.mode == "pause" else ""

    def heartbeat_extra(self) -> dict:
        dec, st = self.decision(), self.watch.status()
        out = {"power": dict(dec.as_dict(), on_charger=st["on_charger"], plugged=st["plugged"], level=st["level"])}
        if self.gate.held:
            out["state"] = f"held: {self.gate.held}"
        return out

    def install(self) -> bool:
        from isa_core.backends.openai_compat import OpenAICompatBackend
        return self.gate.install(OpenAICompatBackend)
