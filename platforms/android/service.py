"""ISA foreground service (v2.4): runs unattended in its own process (p4a service "Isaworker").

  model download (pinned SHA-256) -> LAN link server -> job runner (power-gated) -> llama-server per profile
The UI process (main.py) only reads/writes files under the same app-private folder; see layout() below.

v2.7.2: the charger state is read live (droid.PowerControl: every runner tick and heartbeat, also under HOLD
and during a job) with hysteresis, and a running job is held at its next model request when the phone is
unplugged (or HOLD is set) and released when it is back on the charger. No reading = not on a charger.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import yaml  # noqa: E402

import droid  # noqa: E402
from isa_core.config import load_config  # noqa: E402
from isa_core.jobrunner import JobRunner, cli_executor, write_json  # noqa: E402
from isa_core.link import LinkServer, new_code  # noqa: E402
from isa_core.power import PowerPolicy  # noqa: E402

# v2.7.2: hysteresis of the charger state (seconds of continuous readings before the state changes)
UNPLUG_GRACE_S = 45.0     # unplugged this long -> hold (a bumped cable does not stop a job)
PLUG_GRACE_S = 90.0       # plugged this long -> run again (llama-server is not restarted for a brief contact)


def files_dir() -> Path:
    try:
        return Path(droid.android_context().getFilesDir().getAbsolutePath())
    except Exception:                       # desktop run (tests / development)
        return Path(os.environ.get("ISA_ANDROID_HOME", str(Path.home() / "isa_android_sim")))


def layout(base: Path) -> dict:
    d = {"base": base, "state": base / "isa_state", "runner": base / "runner", "models": base / "models",
         "status": base / "service-status.json", "link": base / "link.json",
         "server_log": base / "llama-server.log", "accel": base / "accel.json",
         "user_cfg": base / "isa-android.yaml"}
    for k in ("state", "runner", "models"):
        d[k].mkdir(parents=True, exist_ok=True)
    return d


def wifi_ip() -> str:
    """v2.7.1 (APK): IPv4 of wlan0 (the address the PC's link reaches); '' if none or off Android.
    lan_ip() follows the default route, which is the VPN tunnel (10.2.0.2) when one is up."""
    try:
        from jnius import autoclass  # type: ignore
        nif = autoclass("java.net.NetworkInterface").getByName("wlan0")
        if nif is None:
            return ""
        addrs = nif.getInetAddresses()
        while addrs.hasMoreElements():
            a = addrs.nextElement().getHostAddress()
            if a and ":" not in a:
                return str(a)
    except Exception:
        pass
    return ""


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


class Status:
    def __init__(self, path: Path):
        self.path, self.data, self.lock = path, {}, threading.Lock()

    def set(self, **kw) -> None:
        with self.lock:
            self.data.update(kw, updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
            try:
                write_json(self.path, self.data)
            except OSError:
                pass


def link_code(path: Path) -> str:
    try:
        return json.loads(path.read_text())["code"]
    except (OSError, ValueError, KeyError):
        code = new_code()
        write_json(path, {"code": code})
        return code


def transfer_seed(state_dir: Path, seed_file: Path = HERE / "seed_task.yaml") -> str:
    """Once, on a fresh phone: make the transferred Windows task prompt active (human override, logged).

    Skipped if the task store already has more than its packaged seed (never overrides ISA's own history).
    """
    from isa_core import __version__
    from isa_core.prompts import PromptStore
    marker = state_dir / "transfer-seed.json"
    if marker.exists() or not seed_file.exists():
        return "skipped"
    store = PromptStore(state_dir / "prompts", "task")
    if store.active_version != 1 or len(store.history()) != 1:
        write_json(marker, {"result": "skipped: store not fresh", "active": store.active_version})
        return "skipped"
    seed = yaml.safe_load(seed_file.read_text(encoding="utf-8"))
    fields = {k: v for k, v in seed.items() if k in ("system_prompt", "tool_guidance", "instructions")}
    v = store.save_candidate(fields, parent=1,
                             notes=f"human: transfer windows-testbed task v113 (ISA {__version__}, Android first start)")
    store.promote(v)
    write_json(marker, {"result": "adopted", "version": v, "source": "windows-testbed v113",
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return f"adopted v{v}"


def main() -> None:
    L = layout(files_dir())
    st = Status(L["status"])
    st.set(state="starting", pid=os.getpid())
    boot = droid.boot_at()                       # v2.7.1: reboot detection + who started this process
    st.set(boot_at=boot, started_by=os.environ.get("PYTHON_SERVICE_ARGUMENT", "") or "app")
    # v2.5.4: why did the previous service process die? (nothing of its own gets logged on a kill)
    exit_note = ""
    memlog_path = L["runner"] / "mem-log.json"
    try:
        reasons = droid.android_exit_reasons()
        write_json(L["runner"] / "exit-reasons.json", {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                       "pid": os.getpid(), "exits": reasons})
        # v2.6.0: a record older than the previous process's last mem sample is not its death
        # v2.7.1: a boot after that sample means the reboot was the death (no record expected)
        exit_note = droid.exit_summary(reasons, after=droid.last_mem_at(memlog_path), boot=boot)
    except Exception as e:                       # desktop run / old API: not fatal
        exit_note = ""
        st.set(exit_reasons_error=f"{type(e).__name__}: {e}"[:200])
    # v2.5.6: what memory looked like in the last minute of the previous process (its mem-log survives)
    mem_note = droid.last_mem_note(memlog_path)
    if exit_note and mem_note:
        exit_note = f"{exit_note}; {mem_note}"[:200]
    st.set(last_exit=exit_note, last_mem=mem_note)
    memlog = droid.MemLog(memlog_path)
    L["user_cfg"].write_text(yaml.safe_dump({"paths": {"state_dir": str(L["state"])}}))
    cfg = load_config("android", str(L["user_cfg"]))
    exports = L["state"] / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    try:
        st.set(transfer_seed=transfer_seed(L["state"]))
    except Exception as e:                       # never block the service on this convenience
        st.set(transfer_seed=f"failed: {type(e).__name__}: {e}"[:200])

    code = link_code(L["link"])
    try:
        link = LinkServer(L["runner"], exports, code, device_name="pixel-9a",
                          files={"/service": L["status"], "/accel": L["accel"],
                                 "/server-log": L["server_log"],
                                 "/exit-reasons": L["runner"] / "exit-reasons.json",
                                 "/mem-log": memlog_path}).start()
        st.set(link=f"{wifi_ip() or lan_ip()}:{link.port}", link_error="")
    except OSError as e:
        st.set(link_error=f"{type(e).__name__}: {e}")

    def dl_progress(what, have, total):
        st.set(state="model: " + what, model_bytes=have, model_total=total)
    while True:
        try:
            model_path = droid.ensure_model(L["models"], progress=dl_progress)
            break
        except Exception as e:
            st.set(state="model download failed; retrying in 10 min", error=f"{type(e).__name__}: {e}"[:300])
            time.sleep(600)

    try:
        bin_dir = droid.android_native_lib_dir()
    except Exception:
        bin_dir = Path(os.environ.get("ISA_LLAMA_BIN_DIR", str(HERE / "libs")))
    server = droid.LlamaServer(bin_dir, model_path, L["server_log"], alias=droid.MODEL.alias,
                               ctx=int(cfg["backend"].get("context_length", 8192)))

    def on_profile(decision):
        prof = dict(decision.profile or {"threads": 4, "gpu_layers": 0})
        if prof.get("gpu_layers") == "auto":
            st.set(state="accelerator autotune (CPU vs Vulkan GPU)")
            prof["gpu_layers"] = droid.autotune(server, int(prof.get("threads") or 4), cache=L["accel"],
                                                log=lambda m: st.set(accel_log=m))
        try:
            server.ensure(prof)
        except droid.ServerError:
            if int(prof.get("gpu_layers") or 0) > 0:          # Vulkan failed at runtime: fall back to CPU
                st.set(accel_fallback=f"GPU profile failed at {time.strftime('%H:%M')}; CPU used")
                prof["gpu_layers"] = 0
                server.ensure(prof)
            else:
                raise
        st.set(state="running", server_profile=prof, mode=decision.mode, mode_reason=decision.reason)

    def on_pause(decision):
        server.stop()
        st.set(server_profile=None, mode=decision.mode, mode_reason=decision.reason)

    base_exec = cli_executor(["--platform", "android", "--config", str(L["user_cfg"]), "--state", str(L["state"])])
    try:
        wl = droid.WakeLock()
    except Exception:
        wl = None

    # v2.7.2: live charger state + job gate. Before: probed once here and switched off for good if that one
    # reading failed (every later decision "no power data" = run), and read only between jobs / cycles.
    def on_gate_hold(why):
        server.stop()                          # frees ~3 GB while the phone is in use
        if wl:
            wl.release()
        st.set(server_profile=None, mode="pause", mode_reason=why, held=why)

    def on_gate_release():
        if wl:
            wl.acquire()
        on_profile(pc.decision())              # llama-server back with the profile of the current mode
        st.set(held="", error="")

    try:
        droid.android_power_probe()
        have_probe = True
    except ImportError:                        # desktop run (tests / development): no power data, policy "full"
        have_probe = False
    except Exception:                          # a failed first reading is not "no probe": PowerWatch asks again
        have_probe = True
    pc = None
    if have_probe:
        pc = droid.PowerControl(droid.android_power_probe, cfg.get("power"), L["runner"] / "HOLD",
                                on_hold=on_gate_hold, on_release=on_gate_release,
                                unplug_grace_s=UNPLUG_GRACE_S, plug_grace_s=PLUG_GRACE_S)
        try:
            gate_on = pc.install()
        except Exception:
            gate_on = False
        st.set(power_gate="on" if gate_on else "unavailable: a running job stops after its cycle")

    def execute(job, log_path, should_stop):
        if wl:
            wl.acquire()
        if pc:
            pc.gate.begin(str(job.get("id", "")))
        try:
            return base_exec(job, log_path, should_stop)
        finally:
            if pc:
                pc.gate.end()
            if wl:
                wl.release()

    shown = {}

    def on_heartbeat(hb):
        """v2.5.6: one memory sample per minute (system, own processes, llama-server) -> runner/mem-log.json,
        the brief in the heartbeat and the status card. v2.7.2: + the live power state (and "held: ...");
        the two parts cannot take each other down (an exception here would drop the whole extra)."""
        out = {}
        if pc:
            try:
                out.update(pc.heartbeat_extra())
                live = pc.watch.status()
                key = (live["on_charger"], live["error"], out["power"]["mode"], pc.gate.held, len(live["log"]),
                       live["log"][-1]["at"] if live["log"] else "")
                if shown.get("key") != key:        # written on a change only (flash wear)
                    shown["key"] = key
                    st.set(power_live=live, held=pc.gate.held)
            except Exception as e:
                out["power_error"] = f"{type(e).__name__}: {e}"[:160]
        try:
            pid = server.proc.pid if server.running() else None
            snap = droid.mem_snapshot(pid)
            brief = droid.mem_brief(snap)
            if memlog.add(snap, job=hb.get("job", ""), state=out.get("state") or hb.get("state", "")):
                st.set(mem=brief)
            out["mem"] = brief
        except Exception as e:
            out["mem_error"] = f"{type(e).__name__}: {e}"[:160]
        return out

    runner = JobRunner(L["runner"], execute, policy=PowerPolicy(cfg.get("power")),
                       power_probe=pc.snapshot if pc else None,
                       on_profile=on_profile, on_pause=on_pause, host="pixel-9a", interrupt_note=exit_note,
                       on_heartbeat=on_heartbeat)
    st.set(state="running", error="")
    try:
        runner.loop()
    except Exception:
        st.set(state="crashed", error=traceback.format_exc()[-1500:])
        raise
    finally:
        server.stop()
        st.set(state="stopped")


if __name__ == "__main__":
    main()
