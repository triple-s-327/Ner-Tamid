"""v2.5.3: charging-only phone (battery.allowed false); a drill stops between top-up runs on a power change
and waits in the queue for the next charging window."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from isa_core import cli
from isa_core.config import load_config
from isa_core.jobrunner import DRILL_STOPPED_RC, JobRunner, read_json
from isa_core.loop import StopRequested
from isa_core.power import FULL, PAUSE, PERMISSIVE, PowerPolicy, PowerSnapshot
from isa_core.runtime import build_runtime

from conftest import SimModel


def test_android_runs_only_while_charging():
    cfg = load_config("android", state_dir="/tmp/isa-test")
    assert cfg["power"]["battery"]["allowed"] is False
    assert cfg["power"]["battery"]["min_level"] == 50          # merged, not replaced
    pol = PowerPolicy(cfg["power"])
    assert pol.decide(PowerSnapshot(charging=True, level=30)).mode == FULL
    d = pol.decide(PowerSnapshot(charging=False, level=100, screen_on=False))
    assert d.mode == PAUSE and "only while charging" in d.reason


def test_battery_runs_unchanged_by_default():
    pol = PowerPolicy({"enabled": True})
    assert pol.decide(PowerSnapshot(charging=False, level=100, screen_on=False)).mode == PERMISSIVE
    assert load_config("linux", state_dir="/tmp/isa-test")["power"]["battery"]["allowed"] is True


def test_drill_stops_between_top_up_runs_and_keeps_runs(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    rep = int(cfg["promotion"]["repeats"])
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] >= 2                                  # allow one top-up run, then "unplugged"
    eng.should_stop = stop
    with pytest.raises(StopRequested, match="runs kept"):
        eng.rollback_drill()
    v = rt.task_store.active_version
    assert rt.task_store.run_history(v, "train", eng.hkey)["runs"] == rep + 1
    from isa_core.loop import load_status
    assert load_status(eng.root).get("rollback_drill_passed") is False      # a stopped drill records nothing


def test_cmd_drill_returns_stopped_rc(cfg, no_manifest, monkeypatch, capsys):
    class _Eng:
        should_stop = None

        def rollback_drill(self):
            raise StopRequested("stopped during the baseline top-up (5 runs kept)")

    class _RT:
        logger = type("L", (), {"close": lambda self: None})()

        def engine(self):
            return _Eng()
    monkeypatch.setattr(cli, "_rt", lambda args: _RT())
    assert cli.cmd_drill(None) == DRILL_STOPPED_RC == cli.DRILL_STOPPED_RC
    assert "[drill] stopped:" in capsys.readouterr().out


class _StopExec:
    """Drill executor that sees a stop request (power change) and returns the stopped rc."""
    def __init__(self, rc=DRILL_STOPPED_RC):
        self.rc, self.calls = rc, 0

    def __call__(self, job, log, should_stop):
        self.calls += 1
        Path(log).write_text("[drill] stopped: x\n")
        should_stop()
        return self.rc, ""


def _q(root, jid, cmd):
    (root / "queue").mkdir(parents=True, exist_ok=True)
    (root / "queue" / f"{jid}.job").write_text(json.dumps({"id": jid, "cmd": cmd, "args": []}))


class _Pol:
    def __init__(self):
        self.modes = [FULL, FULL, PAUSE]

    def decide(self, snap):
        from isa_core.power import Decision
        m = self.modes.pop(0) if len(self.modes) > 1 else self.modes[0]
        return Decision(m, "charging" if m == FULL else "on battery: runs only while charging")


def test_power_stopped_drill_is_requeued_not_an_error(tmp_path):
    ex = _StopExec()
    r = JobRunner(tmp_path, ex, policy=_Pol())
    (tmp_path / "AUTO").write_text(json.dumps({"n": 5, "max_runs": 3}))
    _q(tmp_path, "p14-drill", "drill")
    assert r.tick() == "requeued"
    assert (tmp_path / "queue" / "p14-drill.job").exists() and not list((tmp_path / "running").glob("*"))
    d = read_json(tmp_path / "digest.json")
    assert any("drill paused (power: pause" in e["text"] for e in d["events"])
    assert not any("job error" in e["text"] for e in d["events"])
    assert (tmp_path / "AUTO").exists()                          # autopilot not paused
    assert r.tick() == "paused"                                  # on battery: waits for the charger


def test_cancelled_drill_is_not_requeued(tmp_path):
    def ex(job, log, should_stop):
        Path(log).write_text("")
        (tmp_path / "CANCEL").write_text("ui")
        should_stop()
        return DRILL_STOPPED_RC, ""
    r = JobRunner(tmp_path, ex)
    _q(tmp_path, "p15-drill", "drill")
    assert r.tick() == "ran"
    assert not (tmp_path / "queue" / "p15-drill.job").exists()
    assert read_json(tmp_path / "done" / "p15-drill.json")["note"] == "cancelled"
