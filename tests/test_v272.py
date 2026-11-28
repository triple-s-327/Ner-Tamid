"""APK 2.7.2: live charger state with hysteresis and a gate that holds a running job (platforms/android).

Runs against the repo, and against the files of a patched APK when ISA_ANDROID_TREE points at its extracted
assets/private.tar (droid.py + service.py next to that APK's own isa_core): the phone pairs the new adapter
with isa_core 2.6.0, so the runner and backend it meets there are the ones tested.
"""
import http.server
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TREE = os.environ.get("ISA_ANDROID_TREE", "")
ANDROID = Path(TREE) if TREE else ROOT / "platforms" / "android"
sys.path.insert(0, str(ANDROID))

import droid  # noqa: E402
from isa_core.backends.openai_compat import OpenAICompatBackend  # noqa: E402
from isa_core.jobrunner import JobRunner, read_json, write_json  # noqa: E402
from isa_core.power import PowerPolicy  # noqa: E402

ON = {"enabled": True, "battery": {"allowed": False}}          # = android.yaml: charging only
ON_BATTERY = "on battery: runs only while charging"


class Phone:
    """Raw probe: what BatteryManager / PowerManager would say."""

    def __init__(self, plugged=1, level=80):
        self.plugged, self.level, self.thermal, self.fail, self.none, self.calls = plugged, level, 0, None, False, 0

    def __call__(self):
        self.calls += 1
        if self.fail:
            raise self.fail
        if self.none:
            return None
        return droid.power_snapshot(self.plugged, self.level, 100, False, self.thermal, False,
                                    2 if self.plugged else 3)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def add(self, s):
        self.t += s


@pytest.fixture(autouse=True)
def _restore_backend():
    orig = OpenAICompatBackend._request
    yield
    OpenAICompatBackend._request = getattr(orig, "__wrapped__", orig) if hasattr(orig, "_isa_gate_ref") else orig


@pytest.fixture
def server():
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            body = b'{"ok": 1}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1", hits
    srv.shutdown()
    srv.server_close()


def _wait(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def _queue(root, jid="20261113-000000-001-a-iterate"):
    (root / "queue").mkdir(parents=True, exist_ok=True)
    write_json(root / "queue" / f"{jid}.job", {"id": jid, "cmd": "iterate", "args": ["-n", "1"]})
    return jid


# -- the charger state --------------------------------------------------------------------------------
def test_on_charger_means_plugged_not_taking_charge():
    """A charge limit / full battery reads NOT_CHARGING (4) or FULL (5) while plugged: ISA may still run."""
    for plugged, status in ((1, 2), (1, 4), (1, 5), (2, 4), (4, 5), (8, 4)):
        s = droid.power_snapshot(plugged, 80, 100, False, 0, False, status)
        assert s.charging and (s.plugged, s.status) == (plugged, status)
        assert PowerPolicy(ON).decide(s).mode == "full"
    s = droid.power_snapshot(0, 80, 100, False, 0, False, 3)
    assert not s.charging and PowerPolicy(ON).decide(s).reason == ON_BATTERY
    assert droid.power_snapshot(1, 40, 50, True, 3, True).level == 80
    assert droid.power_snapshot(1, -1, 100, False, 0, False).level == 0


def test_hysteresis_unplug_and_plug():
    phone, clock = Phone(), Clock()
    w = droid.PowerWatch(phone, wall=clock, max_age_s=0, unplug_grace_s=45, plug_grace_s=90)
    assert w.snapshot().charging and w.known                  # first reading counts at once
    phone.plugged = 0
    assert w.snapshot().charging                              # 0 s unplugged
    clock.add(30)
    assert w.snapshot().charging and "unplugged for 30 s" in w.status()["pending"]
    clock.add(16)
    assert not w.snapshot().charging                          # 46 s >= 45 s
    assert w.status()["on_charger"] is False and "pending" not in w.status()
    phone.plugged = 1
    assert not w.snapshot().charging
    clock.add(80)
    assert not w.snapshot().charging                          # 80 s plugged < 90 s
    clock.add(11)
    assert w.snapshot().charging
    assert [e["event"] for e in w.log] == ["first reading", "unplugged", "plugged in"]
    assert w.status()["log"][-1]["on_charger"] is True and w.status()["level"] == 80


def test_bumped_cable_does_not_hold():
    phone, clock = Phone(), Clock()
    w = droid.PowerWatch(phone, wall=clock, max_age_s=0)
    w.snapshot()
    phone.plugged = 0
    w.snapshot()
    clock.add(20)
    phone.plugged = 1
    assert w.snapshot().charging                              # back within the grace: timer cleared
    clock.add(20)
    phone.plugged = 0
    assert w.snapshot().charging
    clock.add(40)
    assert w.snapshot().charging                              # only 40 s since the second unplug
    clock.add(6)
    assert not w.snapshot().charging
    # a suspended phone: two readings far apart still count the wall-clock time in between
    phone.plugged = 1
    w.snapshot()
    clock.add(600)
    assert w.snapshot().charging


def test_readings_are_rate_limited():
    phone, clock = Phone(), Clock()
    w = droid.PowerWatch(phone, wall=clock, max_age_s=15)
    for _ in range(5):
        w.snapshot()
    assert phone.calls == 1
    clock.add(15)
    w.snapshot()
    assert phone.calls == 2
    clock.add(-100)                                            # clock stepped back: read again, no crash
    w.snapshot()
    assert phone.calls == 3


def test_no_power_data_fails_closed(tmp_path):
    phone, clock = Phone(), Clock()
    phone.fail = RuntimeError("no ACTION_BATTERY_CHANGED sticky intent")
    pc = droid.PowerControl(phone, ON, tmp_path / "HOLD", wall=clock)
    pc.watch.max_age_s = 0
    assert PowerPolicy(ON).decide(None).mode == "full"         # isa_core alone: no data = run (unchanged)
    snap = pc.snapshot()
    assert snap is not None and not snap.charging and not pc.watch.known
    dec = pc.decision()
    assert dec.mode == "pause" and dec.reason.startswith("no power data (RuntimeError: no ACTION_BATTERY")
    assert pc.hold_reason() == dec.reason
    assert PowerPolicy(ON).decide(pc.snapshot()).mode == "pause"   # what the runner's own policy concludes
    phone.fail = None                                          # the probe is asked again: first reading counts
    assert pc.snapshot().charging and pc.decision().mode == "full" and pc.hold_reason() == ""
    # a known state survives two failed readings, not three; None from the probe is a failed reading
    phone.none = True
    assert pc.snapshot().charging and pc.snapshot().charging and pc.watch.known     # failed readings 1 and 2
    assert not pc.snapshot().charging and not pc.watch.known                        # the third
    assert "probe returned no data" in pc.decision().reason
    w2 = droid.PowerWatch(Phone(), wall=clock, max_age_s=10 ** 9)
    w2.sample()
    w2.probe.fail = OSError("binder died")
    w2.sample(); w2.sample()
    assert w2.known and w2.snapshot().charging
    w2.sample()
    assert not w2.known and not w2.snapshot().charging and w2.status()["on_charger"] is None
    assert "OSError: binder died" in w2.status()["error"]
    w2.probe.fail = None
    w2.sample()
    assert w2.known and w2.snapshot().charging and w2.status()["error"] == ""
    assert [e["event"] for e in w2.log] == ["first reading", "no power data", "power data back"]
    json.dumps(w2.status())                                    # goes into service-status.json


def test_policy_off_never_holds(tmp_path):
    pc = droid.PowerControl(Phone(plugged=0), {"enabled": False}, tmp_path / "HOLD")
    assert pc.hold_reason() == "" and pc.decision().mode == "full"
    (tmp_path / "HOLD").write_text("")
    assert pc.hold_reason() == "HOLD"


def test_thermal_pause_holds_while_charging(tmp_path):
    phone = Phone()
    pc = droid.PowerControl(phone, ON, tmp_path / "HOLD")
    pc.watch.max_age_s = 0
    assert pc.hold_reason() == ""
    phone.thermal = 4
    assert pc.hold_reason() == "charging but thermal status 4 >= 4"


# -- the gate -----------------------------------------------------------------------------------------
def test_gate_passes_other_threads_and_requests_outside_a_job():
    g = droid.JobGate(lambda: "on battery", sleep=lambda s: 1 / 0)
    assert g.wait() == 0.0                                     # no job running
    out = []
    g.begin("j")
    th = threading.Thread(target=lambda: out.append(g.wait()))
    th.start(); th.join()
    assert out == [0.0] and g.holds == 0                       # not the job's thread
    g.end()
    assert g.wait() == 0.0


def test_gate_min_hold_release_retry_and_broken_reason():
    clock, why, calls, tries = Clock(), ["on battery"], [], []

    def sleep(s):
        clock.add(s)
        if clock.t >= 1_000_000.0 + 20:
            why[0] = ""

    def release():
        tries.append(clock.t)
        if len(tries) < 3:
            raise RuntimeError("llama-server did not come up")
    notes = []
    g = droid.JobGate(lambda: why[0], on_hold=lambda w: calls.append(w), on_release=release, poll_s=5,
                      min_hold_s=30, wall=clock, sleep=sleep, note=lambda e, **k: notes.append((e, k)))
    g.begin("j1")
    dt = g.wait()
    assert calls == ["on battery"] and len(tries) == 3        # held once; released on the third try
    assert tries[0] - 1_000_000.0 == 30                        # reason gone at 20 s, min hold 30 s
    assert dt == 40 and g.held == "" and g.holds == 1 and g.held_s == 40 and g.error == ""
    assert [n[0] for n in notes] == ["job held", "job released"] and notes[1][1]["held_s"] == 40
    # release keeps failing: after release_tries the request goes out (and fails like any outage)
    why[0], clock.t = "on battery", 1_000_000.0
    g2 = droid.JobGate(lambda: why[0], on_release=lambda: 1 / 0, poll_s=5, min_hold_s=0, wall=clock, sleep=sleep)
    g2.begin("j2")
    g2.wait()
    assert "on_release failed (3/3): ZeroDivisionError" in g2.error and g2.held == ""
    # a reason that raises never parks the job
    g3 = droid.JobGate(lambda: 1 / 0, sleep=lambda s: 1 / 0)
    g3.begin("j3")
    assert g3.wait() == 0.0 and "reason failed" in g3.error


def test_install_wraps_the_backend_once(tmp_path):
    plain = OpenAICompatBackend._request
    assert not hasattr(plain, "_isa_gate_ref")
    pc = droid.PowerControl(Phone(), ON, tmp_path / "HOLD")
    assert pc.install()
    first = OpenAICompatBackend._request
    assert first.__wrapped__ is plain and first._isa_gate_ref[0] is pc.gate
    pc2 = droid.PowerControl(Phone(), ON, tmp_path / "HOLD")
    assert pc2.install() and OpenAICompatBackend._request is first and first._isa_gate_ref[0] is pc2.gate
    assert droid.JobGate(lambda: "").install(object, "nope") is False


def _run_held_job(tmp_path, server, trip, untrip, expect):
    """A job of 6 backend requests; `trip` after the 2nd; `untrip` once it is held. Real runner, real
    backend class, real threads; the heartbeat is read while the job is held."""
    base_url, hits = server
    root = tmp_path / "runner"
    phone, events, progress, seen = Phone(), [], [], {}
    pc = droid.PowerControl(phone, ON, root / "HOLD", on_hold=lambda why: events.append(("hold", why)),
                            on_release=lambda: events.append(("release",)), unplug_grace_s=0.15,
                            plug_grace_s=0.25, poll_s=0.02, min_hold_s=0.0)
    pc.watch.max_age_s = 0.0
    assert pc.install()
    be = OpenAICompatBackend(base_url, "m", retries=0, timeout_s=5)

    def execute(job, log_path, should_stop):
        pc.gate.begin(job["id"])
        try:
            for i in range(6):
                be._request("GET", "/models")
                progress.append(i)
                if i == 1:
                    trip(phone, root)
                    time.sleep(0.4)                            # longer than the unplug grace
            stopped = should_stop()
            Path(log_path).write_text(f"[cycle 1] no_candidate: test | stop={stopped}\n", encoding="utf-8")
            return 0, ""
        finally:
            pc.gate.end()

    def on_heartbeat(hb):                                      # as service.py merges it
        out = {"mem": {}}
        out.update(pc.heartbeat_extra())
        return out
    r = JobRunner(root, execute, policy=PowerPolicy(ON), power_probe=pc.snapshot, on_heartbeat=on_heartbeat,
                  heartbeat_s=0.02, poll_s=0.01, host="pixel-9a")
    jid = _queue(root)

    def helper():
        seen["held"] = _wait(lambda: pc.gate.held == expect)
        _wait(lambda: (read_json(root / "heartbeat.json", {}) or {}).get("state", "").startswith("held"))
        seen["hb"] = read_json(root / "heartbeat.json", {})
        n = len(hits)
        time.sleep(0.3)
        seen["extra_hits"] = len(hits) - n
        seen["progress_held"] = list(progress)
        untrip(phone, root)
    th = threading.Thread(target=helper, daemon=True)
    th.start()
    assert r.tick() == "ran"
    th.join(5)
    done = read_json(root / "done" / f"{jid}.json")
    digest = read_json(root / "digest.json")
    return dict(seen=seen, events=events, progress=progress, done=done, digest=digest, pc=pc, hits=hits,
                root=root, jid=jid, log=(root / "done" / f"{jid}.log").read_text(encoding="utf-8"))


def test_running_job_is_held_on_unplug_and_released_on_plug(tmp_path, server):
    def unplug(phone, root):
        phone.plugged = 0

    def plug(phone, root):
        phone.plugged = 1
    x = _run_held_job(tmp_path, server, unplug, plug, ON_BATTERY)
    hb = x["seen"]["hb"]
    assert x["seen"]["held"] and x["seen"]["progress_held"] == [0, 1]       # stopped at the next request
    assert x["seen"]["extra_hits"] == 0                                     # nothing sent while held
    assert hb["state"] == "held: " + ON_BATTERY and hb["job"] == x["jid"] and hb["host"] == "pixel-9a"
    assert hb["power"]["mode"] == "pause" and hb["power"]["reason"] == ON_BATTERY
    assert hb["power"]["on_charger"] is False and hb["power"]["plugged"] == 0 and hb["power"]["level"] == 80
    assert x["events"] == [("hold", ON_BATTERY), ("release",)]
    assert x["progress"] == [0, 1, 2, 3, 4, 5] and len(x["hits"]) == 6      # the job then finished whole
    assert x["done"]["rc"] == 0 and x["done"]["note"] == "" and "stop=False" in x["log"]
    texts = [e["text"] for e in x["digest"]["events"]]
    assert not any("job error" in t or "stopped after cycle" in t or "autopilot paused" in t for t in texts)
    assert [e["event"] for e in x["pc"].watch.log] == ["first reading", "unplugged", "job held", "plugged in",
                                                       "job released"]
    assert x["pc"].gate.holds == 1 and x["pc"].gate.held == ""
    hb2 = read_json(x["root"] / "heartbeat.json")
    assert hb2["state"] == "idle" and hb2["power"]["mode"] == "full" and hb2["power"]["on_charger"] is True


def test_hold_file_holds_a_running_job(tmp_path, server):
    def hold(phone, root):
        (root / "HOLD").write_text("")

    def unhold(phone, root):
        os.replace(root / "HOLD", root / "HOLD.released")
    x = _run_held_job(tmp_path, server, hold, unhold, "HOLD")
    assert x["seen"]["held"] and x["seen"]["hb"]["state"] == "held: HOLD"
    assert x["seen"]["hb"]["power"]["mode"] == "full"                       # on the charger: HOLD is the reason
    assert x["seen"]["extra_hits"] == 0 and x["events"] == [("hold", "HOLD"), ("release",)]
    assert x["progress"] == [0, 1, 2, 3, 4, 5] and x["done"]["rc"] == 0


def test_power_is_read_under_hold(tmp_path):
    """Cause of "no power data" after a boot with HOLD set: the runner returns from tick() before it reads
    the power state, so the heartbeat kept the constructor's answer. 2.7.2 reads it in every heartbeat."""
    root = tmp_path / "runner"
    root.mkdir()
    (root / "HOLD").write_text("")
    phone = Phone(plugged=0, level=63)
    old = JobRunner(root, lambda *a: (0, ""), policy=PowerPolicy(ON), power_probe=phone, host="pixel-9a")
    assert old.tick() == "hold"
    hb = read_json(root / "heartbeat.json")
    assert hb["state"] == "hold" and hb["power"] == {"mode": "full", "reason": "no power data", "profile":
                                                     hb["power"]["profile"]}
    pc = droid.PowerControl(phone, ON, root / "HOLD")
    new = JobRunner(root, lambda *a: (0, ""), policy=PowerPolicy(ON), power_probe=pc.snapshot, host="pixel-9a",
                    on_heartbeat=lambda hb: pc.heartbeat_extra())
    assert new.tick() == "hold"
    hb = read_json(root / "heartbeat.json")
    assert hb["state"] == "hold" and hb["power"]["mode"] == "pause" and hb["power"]["reason"] == ON_BATTERY
    assert hb["power"]["on_charger"] is False and hb["power"]["level"] == 63
    os.replace(root / "HOLD", root / "HOLD.released")
    assert new.tick() == "paused"                                           # unplugged: nothing starts
    assert read_json(root / "heartbeat.json")["state"] == "paused: " + ON_BATTERY


@pytest.mark.skipif(bool(TREE), reason="UI file is checked in the repo run")
def test_ui_power_row_under_hold(monkeypatch, tmp_path):
    """Status card against the files the 2.7.2 service writes under HOLD while unplugged."""
    from test_android_droid import _stub_kivy
    _stub_kivy(monkeypatch)
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        root = tmp_path / "runner"
        root.mkdir()
        (root / "HOLD").write_text("")
        pc = droid.PowerControl(Phone(plugged=0), ON, root / "HOLD")
        r = JobRunner(root, lambda *a: (0, ""), policy=PowerPolicy(ON), power_probe=pc.snapshot, host="pixel-9a",
                      on_heartbeat=lambda hb: dict({"mem": {}}, **pc.heartbeat_extra()))
        r.tick()
        write_json(tmp_path / "service-status.json", {
            "state": "running", "pid": 1, "updated": "2026-11-13T12:14:42", "boot_at": "2026-11-13T02:04:12Z",
            "started_by": "boot", "server_profile": None, "mode": "pause", "mode_reason": ON_BATTERY,
            "power_gate": "on", "held": "", "power_live": pc.watch.status()})
        s = main.status(tmp_path)
        assert s["power"] == "pause — " + ON_BATTERY and s["runner"] == "hold"
        hb = read_json(root / "heartbeat.json")
        hb.update(state="held: " + ON_BATTERY, job="20261113-000000-001-a-iterate")
        write_json(root / "heartbeat.json", hb)
        assert main.status(tmp_path)["runner"] == "held: " + ON_BATTERY + "  20261113-000000-001-a-iterate"
        assert main.service_alive(tmp_path)
    finally:
        sys.modules.pop("main", None)


def test_service_wiring_source():
    src = (ANDROID / "service.py").read_text(encoding="utf-8")
    assert "probe = None" not in src                                        # the one-shot probe is gone
    assert "pc = droid.PowerControl(droid.android_power_probe, cfg.get(\"power\"), L[\"runner\"] / \"HOLD\"," in src
    assert "power_probe=pc.snapshot if pc else None" in src and "out.update(pc.heartbeat_extra())" in src
    assert "pc.gate.begin(str(job.get(\"id\", \"\")))" in src and "pc.gate.end()" in src
    assert src.index("pc.install()") < src.index("runner = JobRunner(")
    assert "except ImportError:" in src and "UNPLUG_GRACE_S = 45.0" in src and "PLUG_GRACE_S = 90.0" in src
    with pytest.raises(ImportError):
        droid.android_power_probe()                                         # no jnius off Android
