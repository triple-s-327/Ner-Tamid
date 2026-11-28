"""ISA 2.5 — Android UI (Kivy; status-card layout since 2.4.1). Control panel for the unattended foreground service (service.py).

The UI never runs inference. It starts the service, shows its status, and writes the same queue / control
files the LAN link and the Windows runner use (isa_core.jobrunner contract).
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("KIVY_NO_FILELOG", "1")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from kivy.app import App  # noqa: E402
from kivy.clock import Clock  # noqa: E402
from kivy.uix.boxlayout import BoxLayout  # noqa: E402
from kivy.utils import platform  # noqa: E402

from isa_core import __version__  # noqa: E402
from isa_core.jobrunner import read_json, validate_job, write_json  # noqa: E402

PACKAGE = "org.isa.isa_agent"
SERVICE_CLASS = PACKAGE + ".ServiceIsaworker"


def files_dir() -> Path:
    if platform == "android":
        from jnius import autoclass  # type: ignore
        act = autoclass("org.kivy.android.PythonActivity").mActivity
        return Path(act.getFilesDir().getAbsolutePath())
    return Path(os.environ.get("ISA_ANDROID_HOME", str(Path.home() / "isa_android_sim")))


def _job_id(cmd: str) -> str:
    return f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-ui-{cmd}"


GOOD, BUSY, BAD, IDLE = (0.30, 0.78, 0.47, 1), (0.98, 0.74, 0.25, 1), (0.94, 0.38, 0.38, 1), (0.55, 0.58, 0.64, 1)
BTN, BTN_ON, BTN_HOLD, BTN_STOP = (0.20, 0.24, 0.30, 1), (0.16, 0.48, 0.30, 1), (0.62, 0.45, 0.10, 1), (0.45, 0.16, 0.18, 1)


def tone(state: str) -> tuple:
    """Status-dot colour for a service state string."""
    s = (state or "").lower()
    if not s or s.startswith(("not started", "stopped")):
        return IDLE
    if any(w in s for w in ("crash", "fail", "error", "retry")):
        return BAD
    return GOOD if s.startswith("running") else BUSY


def esc(text) -> str:
    """Escape Kivy markup (same as kivy.utils.escape_markup) so job lines like '[cycle 1]' render as text."""
    return str(text).replace("&", "&amp;").replace("[", "&bl;").replace("]", "&br;")


def _short(text, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "\u2026"


def profile_text(prof) -> str:
    """Inference-row text for service-status server_profile (a dict {threads, gpu_layers} while the server runs,
    None when paused). v2.5.1: 2.4.1-2.5.0 did `prof + str`, a TypeError that closed the UI whenever the
    server was up (i.e. while charging)."""
    if not prof:
        return "stopped"
    if isinstance(prof, dict):
        thr, gl = prof.get("threads", "?"), prof.get("gpu_layers")
        acc = "CPU" if gl in (0, None, "0") else f"Vulkan GPU ({gl} layers)" if gl != "auto" else "autotune"
        return f"{acc}, {thr} threads"
    return str(prof)


def mem_text(mem) -> str:
    """v2.5.6: '  mem: avail 412 MB, llama 2730 MB' from service-status `mem` (the heartbeat's brief); '' if none."""
    if not isinstance(mem, dict) or mem.get("avail_mb") is None:
        return ""
    s = f"  mem: avail {mem.get('avail_mb')} MB"
    if mem.get("llama_mb") is not None:
        s += f", llama {mem.get('llama_mb')} MB"
    if mem.get("low"):
        s += " (LOW)"
    return s


def status(base: Path) -> dict:
    """Status-card fields from service-status.json, runner heartbeat/digest and link.json (v2.4.1)."""
    st = read_json(base / "service-status.json", {}) or {}
    hb = read_json(base / "runner" / "heartbeat.json", {}) or {}
    dg = read_json(base / "runner" / "digest.json", {}) or {}
    code = (read_json(base / "link.json", {}) or {}).get("code", "-")
    state = st.get("state", "not started")
    have, total = int(st.get("model_bytes") or 0), int(st.get("model_total") or 0)
    downloading = bool(total) and have < total
    pw = hb.get("power") or dg.get("power") or {}
    prof = st.get("server_profile")
    job = hb.get("job") or ""
    return {
        "service": _short(state, 70), "tone": tone(state), "updated": st.get("updated", "-"),
        "model_frac": (have / total) if downloading else None,
        "model": (f"{have / 1e9:.2f} / {total / 1e9:.2f} GB" if downloading else
                  "ready" if total else "-"),
        "inference": profile_text(prof) + (f"  ({st['accel_fallback']})" if st.get("accel_fallback") else "")
                     + mem_text(st.get("mem")),    # v2.5.6
        "power": f"{pw.get('mode', '-')} \u2014 {pw.get('reason', '-')}" if pw else "-",
        "runner": f"{hb.get('state', '-')}" + (f"  {job}" if job else ""),
        "autopilot": str(dg.get("autopilot", "off")),
        "link": st.get("link") or (f"error: {_short(st['link_error'], 60)}" if st.get("link_error") else "-"),
        "code": code or "-",
        "prompt": str(st.get("transfer_seed") or "-"),
        # v2.5.4: with no live error, show why the previous service process died (exit-reasons)
        "error": _short(st.get("error") or (f"previous service process: {st['last_exit']}" if st.get("last_exit") else ""), 300),
    }


def service_alive(base: Path, max_age_s: float = 180.0, now: float | None = None) -> bool:
    """True if the runner heartbeat (written every 30 s while the service runs) is fresh."""
    at = (read_json(base / "runner" / "heartbeat.json", {}) or {}).get("at")
    try:
        t = datetime.strptime(str(at), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return False
    return ((time.time() if now is None else now) - t) <= max_age_s


def history(base: Path, jobs: int = 6) -> str:
    """Recent jobs and events as Kivy markup, newest first."""
    dg = read_json(base / "runner" / "digest.json", {}) or {}
    out = []
    for e in reversed((dg.get("events") or [])[-3:]):
        out.append(f"[color=f5bd41]! {esc(e.get('at', ''))}  {esc(e.get('text', ''))}[/color]")
    for j in reversed((dg.get("jobs") or [])[-jobs:]):
        rc = j.get("rc")
        mark = "[color=4dc778]OK[/color]" if rc == 0 else f"[color=f06161]rc {esc(rc)}[/color]"
        note = f"  {esc(j.get('note'))}" if j.get("note") else ""
        out.append(f"[b]{esc(j.get('cmd', '?'))}[/b] {mark}  [color=8c94a3]{esc(j.get('id', ''))}{note}[/color]")
        out += [f"   {esc(ln)}" for ln in (j.get("lines") or [])[-4:]]
    return "\n".join(out) or "[color=8c94a3]No jobs yet. Start the service; first start downloads the model " \
                              "(2.1 GB, Wi-Fi), then tap Health.[/color]"


def summarize(base: Path) -> str:
    """Plain-text status (desktop / debugging)."""
    s = status(base)
    keys = ("service", "model", "inference", "power", "runner", "autopilot", "link", "code", "prompt", "error")
    return "\n".join(f"{k}: {s[k]}" for k in keys if s[k] not in ("", None))


def system_insets() -> tuple:
    """(top, bottom) px of system bars the window draws under (Android 15 edge-to-edge for targetSdk 35).
    (0, 0) when the window already sits between the bars, off Android, or on any error."""
    if platform != "android":
        return 0, 0
    try:
        from jnius import autoclass  # type: ignore
        from kivy.core.window import Window
        act = autoclass("org.kivy.android.PythonActivity").mActivity
        if autoclass("android.os.Build$VERSION").SDK_INT < 30:
            return 0, 0
        full = act.getWindowManager().getCurrentWindowMetrics().getBounds().height()
        if Window.system_size[1] < full - 4:
            return 0, 0
        ins = act.getWindow().getDecorView().getRootWindowInsets()
        if ins is not None:
            T = autoclass("android.view.WindowInsets$Type")
            i = ins.getInsets(T.systemBars() | T.displayCutout())
            return int(i.top), int(i.bottom)
        res = act.getResources()
        dim = lambda n: res.getDimensionPixelSize(res.getIdentifier(n, "dimen", "android"))  # noqa: E731
        return int(dim("status_bar_height")), int(dim("navigation_bar_height"))
    except Exception:
        return 0, 0


class ISARoot(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base = files_dir()
        self.runner = self.base / "runner"
        for d in (self.runner / "queue",):
            d.mkdir(parents=True, exist_ok=True)

    # -- helpers ------------------------------------------------------------------
    def say(self, text: str) -> None:
        self.ids.status_label.text = text

    def _set(self, wid: str, **attrs) -> None:
        w = getattr(self.ids, wid, None)
        if w is not None:
            for k, v in attrs.items():
                setattr(w, k, v)

    def refresh(self, *_a) -> None:
        # v2.5.1: a status/render error must never close the UI (Kivy exits on an exception in a Clock callback).
        try:
            self._refresh()
        except Exception as e:
            try:
                self.say(f"UI refresh error: {type(e).__name__}: {e}"[:200])
            except Exception:
                pass

    def _refresh(self) -> None:
        s = status(self.base)
        self._set("svc_state", text=s["service"])
        self._set("svc_dot", rgba=s["tone"])
        self._set("svc_updated", text=str(s["updated"])[-8:])
        dl = s["model_frac"] is not None
        self._set("model_box", opacity=1 if dl else 0, height=self._dp(26) if dl else 0)
        self._set("model_bar", value=round(100 * (s["model_frac"] or 0), 1))
        self._set("model_text", text=s["model"])
        for k in ("inference", "power", "runner", "autopilot", "link", "prompt"):
            self._set(f"row_{k}", value=s[k])
        self._set("code_text", text=s["code"])
        self._set("err_text", text=s["error"], opacity=1 if s["error"] else 0)
        self.ids.output_log.text = history(self.base)
        auto, hold = (self.runner / "AUTO").exists(), (self.runner / "HOLD").exists()
        self.ids.auto_btn.text = "Autopilot: ON" if auto else "Autopilot: off"
        self.ids.hold_btn.text = "HOLD: on" if hold else "HOLD: off"
        self._set("auto_btn", bg=BTN_ON if auto else BTN)
        self._set("hold_btn", bg=BTN_HOLD if hold else BTN)

    @staticmethod
    def _dp(v: float) -> float:
        try:
            from kivy.metrics import dp
            return dp(v)
        except Exception:
            return v

    def apply_insets(self, *_a) -> None:
        top, bottom = system_insets()
        self.padding = [self._dp(12), top + self._dp(8), self._dp(12), bottom + self._dp(8)]

    def queue(self, cmd: str, args=()) -> bool:
        job = {"id": _job_id(cmd), "cmd": cmd, "args": list(args)}
        why = validate_job(job)
        if why:
            self.say(f"rejected: {why}")
            return False
        write_json(self.runner / "queue" / f"{job['id']}.job", job)
        self.say(f"queued {cmd}")
        self.refresh()
        return True

    # -- actions --------------------------------------------------------------------
    def start_service(self) -> None:
        if platform != "android":
            self.say("service runs only on Android (desktop: python service.py)")
            return
        from jnius import autoclass  # type: ignore
        act = autoclass("org.kivy.android.PythonActivity").mActivity
        try:
            from android.permissions import request_permissions  # type: ignore
            request_permissions(["android.permission.POST_NOTIFICATIONS"])
        except Exception:
            pass
        autoclass(SERVICE_CLASS).start(act, "")
        self.say("service started")

    def ensure_service(self, *_a) -> None:
        """v2.5.2: start the service when the app opens and the runner heartbeat is stale. An APK
        update kills the service and nothing restarted it (2.5.1 install, 2026-10-20: the link stayed
        down until Start service was tapped). Never raises (Clock callback)."""
        try:
            if platform == "android" and not service_alive(self.base):
                self.start_service()
                self.say("service was not running — started")
        except Exception as e:
            try:
                self.say(f"service start failed: {type(e).__name__}: {e}"[:200])
            except Exception:
                pass

    def battery_settings(self) -> None:
        """Ask Android to exempt ISA from battery optimisation (needed for unattended runs under Doze)."""
        if platform != "android":
            return
        from jnius import autoclass  # type: ignore
        act = autoclass("org.kivy.android.PythonActivity").mActivity
        Intent, Settings, Uri = (autoclass("android.content.Intent"), autoclass("android.provider.Settings"),
                                 autoclass("android.net.Uri"))
        it = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS)
        it.setData(Uri.parse("package:" + PACKAGE))
        act.startActivity(it)

    def toggle_auto(self) -> None:
        f = self.runner / "AUTO"
        if f.exists():
            f.unlink()
        else:
            write_json(f, {"n": 10, "max_runs": 24})
            (self.runner / "AUTO.paused").unlink(missing_ok=True)
        self.refresh()

    def toggle_hold(self) -> None:
        f = self.runner / "HOLD"
        if f.exists():
            f.unlink()
        else:
            f.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        self.refresh()

    def cancel(self) -> None:
        (self.runner / "CANCEL").write_text("ui")
        self.say("cancel requested (iterate stops after its current cycle)")

    def run_task(self) -> None:
        text = self.ids.task_input.text.strip()
        if text and self.queue("run", [text]):
            self.ids.task_input.text = ""


class ISAApp(App):
    title = f"ISA {__version__}"
    kv_directory = str(HERE)

    def build(self):
        # isa.kv is auto-loaded by App (class ISAApp -> isa.kv, before build()). 2.4.0 also called
        # an explicit kv load here, which applied every rule twice: the whole layout rendered doubled.
        root = ISARoot()
        Clock.schedule_interval(root.refresh, 3)
        Clock.schedule_once(root.apply_insets, 0.3)       # insets are known once the window is attached
        Clock.schedule_once(root.apply_insets, 2.0)
        Clock.schedule_once(root.refresh, 0)
        Clock.schedule_once(root.ensure_service, 1.0)
        return root

    def on_pause(self):
        return True


if __name__ == "__main__":
    ISAApp().run()
