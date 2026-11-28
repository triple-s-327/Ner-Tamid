"""v2.4: power policy, in-process job runner (Windows-runner contract), HMAC LAN link."""

import json
import time
from pathlib import Path

import pytest

from isa_core import link as L
from isa_core.jobrunner import JobRunner, validate_job, read_json
from isa_core.power import FULL, PAUSE, PERMISSIVE, PowerPolicy, PowerSnapshot

ON = {"enabled": True}


# -- power -------------------------------------------------------------------------
def test_policy_off_is_full():
    assert PowerPolicy().decide(PowerSnapshot(False, 5, True, 6, True)).mode == FULL


def test_charging_full_unless_critical():
    p = PowerPolicy(ON)
    d = p.decide(PowerSnapshot(True, 3, True, 3, True))   # charging: screen, saver, low level don't matter
    assert d.mode == FULL and d.profile["gpu_layers"] == "auto"
    assert p.decide(PowerSnapshot(True, 90, thermal=4)).mode == PAUSE


@pytest.mark.parametrize("snap,mode", [
    (PowerSnapshot(False, 80, False, 0, False), PERMISSIVE),
    (PowerSnapshot(False, 50, False, 2, False), PERMISSIVE),
    (PowerSnapshot(False, 49, False, 0, False), PAUSE),
    (PowerSnapshot(False, 80, True, 0, False), PAUSE),     # Battery Saver
    (PowerSnapshot(False, 80, False, 3, False), PAUSE),    # severe thermal
    (PowerSnapshot(False, 80, False, 0, True), PAUSE),     # screen on = not idle
])
def test_battery_rules(snap, mode):
    d = PowerPolicy(ON).decide(snap)
    assert d.mode == mode, d.reason
    if mode == PERMISSIVE:
        assert d.profile == {"threads": 2, "gpu_layers": 0}


def test_battery_hysteresis():
    p = PowerPolicy(ON)
    assert p.decide(PowerSnapshot(False, 49)).mode == PAUSE
    assert p.decide(PowerSnapshot(False, 52)).mode == PAUSE          # needs 55 after a low-battery pause
    assert p.decide(PowerSnapshot(False, 55)).mode == PERMISSIVE
    assert p.decide(PowerSnapshot(False, 52)).mode == PERMISSIVE     # above 50 again: no pause


def test_base_config_has_power_off_and_android_on():
    from isa_core.config import load_config
    assert load_config("windows-testbed")["power"]["enabled"] is False
    a = load_config("android")
    assert a["power"]["enabled"] is True and a["power"]["battery"]["min_level"] == 50


# -- job validation: parity with isa-runner.ps1 1.6.1 ---------------------------------------
@pytest.mark.parametrize("job,ok", [
    ({"id": "a", "cmd": "health", "args": []}, True),
    ({"id": "a", "cmd": "health", "args": [""]}, False),     # the 2026-10-18 "args" lesson
    ({"id": "a", "cmd": "iterate", "args": ["-n", "10"]}, True),
    ({"id": "a", "cmd": "iterate", "args": ["-n", "31"]}, False),
    ({"id": "a", "cmd": "bench", "args": ["-n", "3"]}, True),
    ({"id": "a", "cmd": "eval", "args": ["--suite", "holdout"]}, True),
    ({"id": "a", "cmd": "run", "args": ["Sum 1 to 10", "-v"]}, True),
    ({"id": "a", "cmd": "run", "args": ["rm -rf / && echo"]}, False),
    ({"id": "a", "cmd": "rollback-to", "args": ["113"]}, True),
    ({"id": "a", "cmd": "manifest", "args": []}, False),
    ({"id": "a", "cmd": "adopt-seed", "args": []}, False),
    ({"id": "a/../x", "cmd": "health", "args": []}, False),
    ({"id": "a", "cmd": "reset-status", "args": ["--reason", "gate v3"]}, False),
])
def test_validate_job(job, ok):
    assert (validate_job(job) == "") is ok


# -- runner ---------------------------------------------------------------------------------
class FakeExec:
    def __init__(self, rc=0, lines=("[cycle 1] rejected: x", "clean cycles: 1"), cycles=1):
        self.rc, self.lines, self.cycles, self.calls = rc, lines, cycles, []

    def __call__(self, job, log, should_stop):
        self.calls.append(job["cmd"])
        out = []
        for i in range(self.cycles):
            out.append(f"[cycle {i + 1}] rejected: x")
            if should_stop():
                out.append("[loop] stop requested; finished cleanly after this cycle")
                break
        Path(log).write_text("\n".join(list(self.lines) + out) + "\n", encoding="utf-8")
        return self.rc, ""


def q(root, jid, cmd, args=()):
    (root / "queue").mkdir(parents=True, exist_ok=True)
    (root / "queue" / f"{jid}.job").write_text(json.dumps({"id": jid, "cmd": cmd, "args": list(args)}))


def test_runner_runs_queue_and_digest(tmp_path):
    ex = FakeExec(lines=("[cycle 1] promoted: improved", "clean cycles: 3"))
    r = JobRunner(tmp_path, ex, heartbeat_s=0.05)
    q(tmp_path, "01-health", "health")
    assert r.tick() == "ran"
    d = read_json(tmp_path / "digest.json")
    assert d["jobs"][-1]["id"] == "01-health" and d["jobs"][-1]["rc"] == 0
    assert any("promoted" in e["text"] for e in d["events"])
    assert read_json(tmp_path / "done" / "01-health.json")["rc"] == 0
    assert r.tick() == "idle"


def test_runner_rejects_and_pauses_auto(tmp_path):
    r = JobRunner(tmp_path, FakeExec())
    (tmp_path / "AUTO").write_text(json.dumps({"n": 5, "max_runs": 2}))
    q(tmp_path, "02-bad", "health", [""])
    assert r.tick() == "rejected"
    assert (tmp_path / "AUTO.paused").exists() and not (tmp_path / "AUTO").exists()
    assert read_json(tmp_path / "done" / "02-bad.json")["rc"] == -2


def test_autopilot_respects_max_runs(tmp_path):
    ex = FakeExec()
    r = JobRunner(tmp_path, ex)
    (tmp_path / "AUTO").write_text(json.dumps({"n": 5, "max_runs": 1}))
    assert r.tick() == "auto"
    assert r.tick() == "ran" and r.tick() == "ran"      # iterate then export
    assert ex.calls == ["iterate", "export"]
    assert r.tick() == "idle"                          # max_runs reached
    assert read_json(tmp_path / "digest.json")["autopilot"] == "on (1/1 runs, n=5)"


def test_run_probe_failure_is_a_result(tmp_path):
    r = JobRunner(tmp_path, FakeExec(rc=1))
    (tmp_path / "AUTO").write_text("{}")
    q(tmp_path, "03-run", "run", ["Sum 1 to 10"])
    r.tick()
    assert (tmp_path / "AUTO").exists()


def test_power_pause_and_mode_change_stop(tmp_path):
    snaps = [PowerSnapshot(False, 30)]
    r = JobRunner(tmp_path, FakeExec(cycles=5), policy=PowerPolicy(ON), power_probe=lambda: snaps[0])
    q(tmp_path, "04-it", "iterate", ["-n", "5"])
    assert r.tick() == "paused" and (tmp_path / "queue" / "04-it.job").exists()
    hb = read_json(tmp_path / "heartbeat.json")
    assert hb["state"].startswith("paused") and hb["power"]["mode"] == PAUSE
    # charging -> runs; unplugged mid-run (screen on) -> stops after the cycle, clean (rc 0, no AUTO pause)
    seq = iter([PowerSnapshot(True, 60)] * 2 + [PowerSnapshot(False, 60, screen_on=True)] * 10)
    r.power_probe = lambda: next(seq)
    profiles = []
    r.on_profile = lambda d: profiles.append(d.mode)
    (tmp_path / "AUTO").write_text("{}")
    assert r.tick() == "ran"
    log = (tmp_path / "done" / "04-it.log").read_text()
    assert "stop requested" in log and log.count("[cycle") < 1 + 5
    d = read_json(tmp_path / "digest.json")
    assert d["jobs"][-1]["rc"] == 0 and any("stopped after cycle: power" in e["text"] for e in d["events"])
    assert (tmp_path / "AUTO").exists() and profiles == [FULL]
    paused = []
    r.on_pause = lambda d: paused.append(d.mode)
    r.power_probe = lambda: PowerSnapshot(False, 10)
    r.tick(); r.tick()
    assert paused == [PAUSE]                               # once per pause, not every poll


def test_cancel_and_hold_and_stop(tmp_path):
    r = JobRunner(tmp_path, FakeExec(cycles=3))
    (tmp_path / "HOLD").write_text("")
    q(tmp_path, "05-it", "iterate", ["-n", "3"])
    assert r.tick() == "hold"
    (tmp_path / "HOLD").unlink()
    (tmp_path / "CANCEL").write_text("")
    (tmp_path / "AUTO").write_text("{}")
    r.tick()
    assert read_json(tmp_path / "done" / "05-it.json")["note"] == "cancelled"
    assert (tmp_path / "AUTO.paused").exists()            # a cancel is a job event, as on Windows
    (tmp_path / "STOP").write_text("")
    assert r.tick() == "stopped"


def test_interrupted_streak_pauses_auto(tmp_path):
    (tmp_path / "AUTO").write_text("{}")
    for i in range(3):
        (tmp_path / "running").mkdir(parents=True, exist_ok=True)
        # v2.5.4: an interrupted iterate is re-queued and does not strike; a non-resumable job (export) does
        (tmp_path / "running" / f"x{i}.job").write_text(json.dumps({"id": f"x{i}", "cmd": "export", "args": []}))
        JobRunner(tmp_path, FakeExec())
        assert (tmp_path / "AUTO").exists() == (i < 2)
    assert read_json(tmp_path / "done" / "x0.json")["rc"] == -1


def test_profile_failure_is_job_error(tmp_path):
    def boom(_d):
        raise RuntimeError("server did not start")
    r = JobRunner(tmp_path, FakeExec(), on_profile=boom)
    q(tmp_path, "06-h", "health")
    assert r.tick() == "error"
    assert "profile failed" in read_json(tmp_path / "done" / "06-h.json")["note"]


def test_cli_executor_runs_in_process(tmp_path):
    from isa_core.jobrunner import cli_executor
    ex = cli_executor(["--platform", "linux", "--state", str(tmp_path / "st")])
    rc, _ = ex({"id": "s", "cmd": "status", "args": []}, tmp_path / "s.log", lambda: False)
    assert rc == 0 and "clean_cycles" in (tmp_path / "s.log").read_text()
    rc, _ = ex({"id": "s", "cmd": "iterate", "args": ["-n", "x"]}, tmp_path / "e.log", lambda: False)
    assert rc == 2                                   # argparse error is a job result


# -- link ------------------------------------------------------------------------------------
CODE = "ABCD-EFGH-JK23"


def signed(srv, method, path, body=b"", code=CODE, ts=None, ip="192.168.1.20"):
    ts = ts or str(int(time.time()))
    sig = L.sign(L.norm_code(code), method, path, ts, body)
    return srv.handle(method, path, {"x-isa-time": ts, "x-isa-sig": sig}, body, ip)


def test_code_roundtrip():
    c = L.new_code()
    assert len(c) == 14 and L.norm_code(c.lower()) == L.norm_code(c)
    with pytest.raises(ValueError):
        L.norm_code("short")


def test_link_auth_rules(tmp_path):
    srv = L.LinkServer(tmp_path, tmp_path / "exp", CODE)
    (tmp_path / "digest.json").write_text('{"jobs": []}')
    assert signed(srv, "GET", "/digest")[0] == 200
    assert signed(srv, "GET", "/digest", code="ZZZZ-ZZZZ-ZZ22")[0] == 401
    assert signed(srv, "GET", "/digest", ts=str(int(time.time()) - 900))[0] == 401
    assert signed(srv, "GET", "/digest", ip="8.8.8.8")[0] == 403
    ts = str(int(time.time()))
    assert signed(srv, "GET", "/heartbeat", ts=ts)[0] == 200
    assert signed(srv, "GET", "/heartbeat", ts=ts)[0] == 409               # replay
    assert srv.handle("GET", "/hello", {}, b"", "10.0.0.5")[0] == 200
    for _ in range(10):
        signed(srv, "GET", "/digest", code="ZZZZ-ZZZZ-ZZ22", ip="10.0.0.9")
    assert signed(srv, "GET", "/digest", ip="10.0.0.9")[0] == 429           # blocked after 10 bad sigs


def test_link_queue_and_control(tmp_path):
    srv = L.LinkServer(tmp_path, tmp_path / "exp", CODE)
    ok = json.dumps({"id": "20261019-91-health", "cmd": "health", "args": []}).encode()
    assert signed(srv, "POST", "/queue", ok)[0] == 200
    assert (tmp_path / "queue" / "20261019-91-health.job").exists()
    assert signed(srv, "POST", "/queue", ok)[0] == 409
    bad = json.dumps({"id": "x", "cmd": "manifest", "args": []}).encode()
    assert signed(srv, "POST", "/queue", bad)[0] == 400
    assert signed(srv, "POST", "/control", json.dumps({"name": "AUTO", "auto": {"n": 10, "max_runs": 24}}).encode())[0] == 200
    assert read_json(tmp_path / "AUTO") == {"n": 10, "max_runs": 24}
    assert signed(srv, "POST", "/control", json.dumps({"name": "HOLD"}).encode())[0] == 200
    assert (tmp_path / "HOLD").exists()
    assert signed(srv, "POST", "/control", json.dumps({"name": "rm"}).encode())[0] == 400
    assert signed(srv, "GET", "/done/../../etc.log")[0] == 404


def test_mirror_end_to_end(tmp_path):
    dev, exp, pc = tmp_path / "dev", tmp_path / "exp", tmp_path / "pc"
    dev.mkdir(); exp.mkdir(); pc.mkdir()
    r = JobRunner(dev, FakeExec())
    q(dev, "07-health", "health")
    r.tick()
    (exp / "isa_export_20261019_010203.zip").write_bytes(b"PK\x03\x04zip")
    (tmp_path / "svc.json").write_text('{"state": "running"}')
    (tmp_path / "srv.log").write_bytes(b"x" * 40000 + b"END")
    srv = L.LinkServer(dev, exp, CODE, port=0, host="127.0.0.1",
                       files={"/service": tmp_path / "svc.json", "/server-log": tmp_path / "srv.log",
                              "/accel": tmp_path / "none.json"}).start()
    try:
        port = srv.httpd.server_address[1]
        (pc / "link.json").write_text(json.dumps({"code": CODE, "host": "127.0.0.1", "port": port}))
        (pc / "outbox").mkdir()
        (pc / "outbox" / "20261019-92-status.job").write_text(json.dumps({"id": "20261019-92-status", "cmd": "status", "args": []}))
        (pc / "outbox" / "control-hold.json").write_text(json.dumps({"name": "HOLD", "on": True}))
        st = L.mirror_once(pc)
        assert st["ok"] and st["sent"] == 2 and st["export"]
        assert read_json(pc / "digest.json")["jobs"][-1]["id"] == "07-health"
        assert (pc / "done" / "07-health.log").exists()
        assert (pc / "exports" / "isa_export_20261019_010203.zip").read_bytes() == b"PK\x03\x04zip"
        assert (dev / "queue" / "20261019-92-status.job").exists() and (dev / "HOLD").exists()
        assert read_json(pc / "service-status.json") == {"state": "running"} and not (pc / "accel.json").exists()
        tail = L.LinkClient("127.0.0.1", CODE, port).request("GET", "/server-log")
        assert len(tail) == 32768 and tail.endswith(b"END")
        # wrong code: response signature check fails on the PC side
        with pytest.raises(L.LinkError):
            L.LinkClient("127.0.0.1", "ZZZZ-ZZZZ-ZZ22", port).get_json("/digest")
    finally:
        srv.stop()


def test_mirror_reports_unreachable(tmp_path):
    (tmp_path / "link.json").write_text(json.dumps({"code": CODE, "host": "127.0.0.1", "port": 9,
                                                    "subnet": "127.0.0.1/32"}))
    with pytest.raises(L.LinkError):
        L.mirror_once(tmp_path)
