"""v2.5.4: resumable candidate evaluation (phone process kills), iterate re-queue without the
three-strike pause, Android exit reasons, link 409-replay fix, server version in health."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from isa_core import link as L
from isa_core.evaluator import combine, pass_counts
from isa_core.jobrunner import MAX_RESUMES_BY_CMD, RUNNER_VERSION, JobRunner, read_json, write_json
from isa_core.loop import CHECKPOINT, _synthetic, evaluate_until_decided, runs_from_counts
from isa_core.runtime import build_runtime

from conftest import SimModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platforms" / "android"))

CODE = "ABCD-EFGH-JK23"


# -- runs_from_counts / evaluate_until_decided ------------------------------------------------------
def test_runs_from_counts_round_trips_pass_counts():
    runs = runs_from_counts("train", {"a": 3, "b": 0, "c": 5}, 5)
    assert len(runs) == 5 and all(r.runs == 1 for r in runs)
    c = combine(runs)
    assert c.runs == 5 and pass_counts(c) == {"a": 3, "b": 0, "c": 5}
    assert runs_from_counts("train", {}, 0) == []


def test_evaluate_until_decided_counts_prior_runs_and_records_each_run():
    calls, recorded = [], []

    class Ev:
        def evaluate_runs(self, prompt, suite, repeats=1):
            calls.append(repeats)
            return [_synthetic({"a": 1.0, "b": 1.0}, 1) for _ in range(repeats)]
    hist = {"runs": 20, "passes": {"a": 18, "b": 18}}
    pcfg = {"repeats": 2, "max_repeats": 4, "alpha": 0.01, "harm_alpha": 0.05, "pooled_alpha": 0.005,
            "promising_p": 0.25, "harm_min_runs": 4}
    prior = runs_from_counts("train", {"a": 1, "b": 1}, 1)           # one run kept from before the kill
    cand, verdict = evaluate_until_decided(Ev(), {}, "train", None, hist, pcfg,
                                           on_run=lambda r: recorded.append(pass_counts(r)), prior=prior)
    assert calls[0] == 1 and len(recorded) == len(calls)             # only NEW runs are recorded
    assert cand.runs == 1 + len(calls) and all(r == {"a": 1, "b": 1} for r in recorded)


# -- the loop resumes an interrupted candidate -----------------------------------------------------
def _engine(cfg, backend):
    rt = build_runtime(cfg, backend=backend)
    return rt, rt.engine(echo=None)


def test_iterate_resumes_checkpointed_candidate(cfg, no_manifest, monkeypatch):
    cfg["promotion"]["min_history"] = 2
    rt, eng = _engine(cfg, SimModel())
    base = eng.baseline()                                             # history for the active prompt
    active = rt.task_store.active_version
    cand_v = rt.task_store.save_candidate({"system_prompt": "SKILL candidate", "tool_guidance": ""}, parent=active)
    # one run of the candidate was recorded before the "kill"
    one = eng.evaluator.evaluate_runs(rt.task_store.load(cand_v), "train", repeats=1)[0]
    eng._record(cand_v, one)
    eng._write_checkpoint(cand_v, 1)
    assert (eng.root / CHECKPOINT).exists()
    # a fresh engine (new process) continues that candidate and does NOT re-score the baseline
    rt2 = build_runtime(cfg, backend=SimModel())
    eng2 = rt2.engine(echo=None)
    calls = []
    real = eng2.evaluator.evaluate_runs

    def spy(prompt, suite, repeats=1):
        calls.append((prompt.get("system_prompt", "")[:5], suite, repeats))
        return real(prompt, suite, repeats)
    monkeypatch.setattr(eng2.evaluator, "evaluate_runs", spy)
    out = eng2.run(1)
    assert out["cycles"] == 1
    assert all(p == "SKILL" for p, _s, _r in calls), calls            # no baseline runs of the active prompt
    st = next(h for h in rt2.task_store.history() if h["version"] == cand_v)
    assert st["status"] in ("rejected", "active")
    assert not (eng2.root / CHECKPOINT).exists()
    hist = rt2.task_store.run_history(cand_v, "train", eng2.hkey)
    assert hist["runs"] == 1 + len(calls)                             # kept run + new runs, none twice


def test_stale_checkpoint_is_dropped_and_candidate_closed(cfg, no_manifest):
    rt, eng = _engine(cfg, SimModel())
    active = rt.task_store.active_version
    cand_v = rt.task_store.save_candidate({"system_prompt": "x", "tool_guidance": ""}, parent=active)
    (eng.root / CHECKPOINT).write_text(json.dumps({"cand_v": cand_v, "active_v": active, "hkey": "b-other",
                                                   "cycle": 1}))
    assert eng.pending_candidate() is None
    assert not (eng.root / CHECKPOINT).exists()
    assert next(h for h in rt.task_store.history() if h["version"] == cand_v)["status"] == "rejected"
    (eng.root / CHECKPOINT).write_text("not json")
    assert eng.pending_candidate() is None and not (eng.root / CHECKPOINT).exists()


def test_normal_cycle_leaves_no_checkpoint_and_records_candidate_runs(cfg, no_manifest):
    cfg["promotion"]["min_history"] = 2
    rt, eng = _engine(cfg, SimModel())
    out = eng.run(1)
    assert not (eng.root / CHECKPOINT).exists()
    cands = [h for h in rt.task_store.history() if h.get("status") in ("rejected", "active") and h["version"] > 1]
    for h in cands:
        if h.get("history"):
            assert h["history"]["train"]["runs"] >= int(cfg["promotion"]["repeats"])


# -- runner: an interrupted iterate is re-queued and does not strike ----------------------------------
class _NoExec:
    def __call__(self, job, log_path, should_stop):
        return 0, ""


def test_interrupted_iterate_requeued_without_strike(tmp_path):
    root = tmp_path / "r"
    (root / "running").mkdir(parents=True)
    write_json(root / "AUTO", {"n": 10, "max_runs": 24})
    write_json(root / "running" / "20261021-001-a-iterate.job", {"id": "20261021-001-a-iterate", "cmd": "iterate",
                                                                   "args": ["-n", "10"]})
    r = JobRunner(root, _NoExec(), interrupt_note="last exit LOW_MEMORY status=9 rss=812MB at 02:38Z")
    assert (root / "queue" / "20261021-001-a-iterate.job").exists()
    st = read_json(root / "auto-state.json")
    assert st["resumes"] == {"20261021-001-a-iterate": 1} and not st.get("interrupted_streak")
    assert (root / "AUTO").exists()                                   # not paused
    ev = read_json(root / "digest.json")["events"]
    assert "LOW_MEMORY" in ev[-2]["text"] and ev[-1]["text"].endswith(f"(1/{MAX_RESUMES_BY_CMD['iterate']})")
    assert RUNNER_VERSION == "py-1.3.1"


def test_unresumable_interruptions_still_strike(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    write_json(root / "AUTO", {"n": 10, "max_runs": 24})
    for i in range(3):
        (root / "running").mkdir(parents=True, exist_ok=True)
        write_json(root / "running" / f"0{i}-export.job", {"id": f"0{i}-export", "cmd": "export", "args": []})
        JobRunner(root, _NoExec())
    assert (root / "AUTO.paused").exists() and read_json(root / "auto-state.json")["interrupted_streak"] == 3


# -- link: discovery reuses the probe reply; a same-second GET is retried once ------------------------
def test_discover_returns_host_and_heartbeat(tmp_path):
    dev, exp = tmp_path / "dev", tmp_path / "exp"
    dev.mkdir(); exp.mkdir()
    JobRunner(dev, _NoExec()).heartbeat("idle")
    srv = L.LinkServer(dev, exp, CODE, port=0, host="127.0.0.1").start()
    try:
        port = srv.httpd.server_address[1]
        found = L.discover(CODE, port, subnet="127.0.0.1/32")
        assert found and found[0] == "127.0.0.1" and found[1]["runner_version"] == RUNNER_VERSION
        # the mirror right after discovery must not hit a 409 replay
        pc = tmp_path / "pc"
        pc.mkdir()
        (pc / "link.json").write_text(json.dumps({"code": CODE, "host": "", "port": port, "subnet": "127.0.0.1/32"}))
        st = L.mirror_once(pc)
        assert st["ok"] and read_json(pc / "link.json")["host"] == "127.0.0.1"
        # two identical GETs in the same second: the second is retried with the next timestamp
        c = L.LinkClient("127.0.0.1", CODE, port)
        a = c.get_json("/heartbeat")
        b = c.get_json("/heartbeat")
        assert a["runner_version"] == b["runner_version"]
    finally:
        srv.stop()


def test_mirror_pulls_exit_reasons(tmp_path):
    dev, exp, pc = tmp_path / "dev", tmp_path / "exp", tmp_path / "pc"
    dev.mkdir(); exp.mkdir(); pc.mkdir()
    JobRunner(dev, _NoExec())
    write_json(dev / "exit-reasons.json", {"exits": [{"reason": "LOW_MEMORY"}]})
    srv = L.LinkServer(dev, exp, CODE, port=0, host="127.0.0.1",
                       files={"/exit-reasons": dev / "exit-reasons.json"}).start()
    try:
        port = srv.httpd.server_address[1]
        (pc / "link.json").write_text(json.dumps({"code": CODE, "host": "127.0.0.1", "port": port}))
        L.mirror_once(pc)
        assert read_json(pc / "exit-reasons.json")["exits"][0]["reason"] == "LOW_MEMORY"
    finally:
        srv.stop()


# -- Android exit reasons (pure-Python parts) -----------------------------------------------------------
def test_exit_reason_names_and_summary():
    import droid
    assert droid.exit_reason_name(3) == "LOW_MEMORY" and droid.exit_reason_name(9) == "EXCESSIVE_RESOURCE_USAGE"
    assert droid.exit_reason_name("x") == "UNKNOWN" and droid.exit_reason_name(99) == "REASON_99"
    reasons = [{"pid": 2, "process": "org.isa.agent", "reason": "USER_REQUESTED", "status": 0, "rss_mb": 100,
                "at": "2026-10-21T01:00:00Z", "description": ""},
               {"pid": 1, "process": "org.isa.agent:service_isaworker", "reason": "LOW_MEMORY", "status": 9,
                "rss_mb": 812, "at": "2026-10-21T02:38:00Z", "description": "lmkd"}]
    s = droid.exit_summary(reasons)
    assert s == "last exit LOW_MEMORY status=9 rss=812MB at 02:38Z: lmkd"
    assert droid.exit_summary([]) == ""


def test_service_starts_without_android(tmp_path, monkeypatch):
    """service.main() on a desktop: exit reasons unavailable -> noted, not fatal (smoke up to the model)."""
    import droid
    import service
    monkeypatch.setenv("ISA_ANDROID_HOME", str(tmp_path))
    with pytest.raises(Exception):
        droid.android_exit_reasons()                                  # no jnius here
    L_ = service.layout(service.files_dir())
    assert L_["runner"].exists()


# -- health: server version note ------------------------------------------------------------------------
def test_openai_compat_server_version_note(monkeypatch):
    from isa_core.backends.openai_compat import OpenAICompatBackend
    b = OpenAICompatBackend("http://127.0.0.1:1/v1", "m")
    assert b.server_version() == ""                                   # unreachable: empty, never raises
    monkeypatch.setattr(b, "_get_json", lambda url: {"version": "0.12.6"} if url.endswith("/api/version") else {})
    assert b.server_version() == "ollama 0.12.6"
    monkeypatch.setattr(b, "_get_json", lambda url: {"build_info": "b11723-abc"} if url.endswith("/props") else {})
    assert b.server_version() == "llama.cpp b11723-abc"


def test_ui_status_shows_previous_exit_reason(monkeypatch, tmp_path):
    """Status card reads service-status.json as the running service writes it (charging, server up) and
    shows the previous process's exit reason in the error row when there is no live error."""
    import importlib
    from test_android_droid import REPO, _stub_kivy
    _stub_kivy(monkeypatch)
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        (tmp_path / "runner").mkdir()
        (tmp_path / "service-status.json").write_text(json.dumps(
            {"state": "running", "pid": 19565, "server_profile": {"threads": 4, "gpu_layers": 99}, "mode": "full",
             "mode_reason": "charging", "error": "", "model_total": 2000, "model_bytes": 2000,
             "last_exit": "last exit LOW_MEMORY status=9 rss=812MB at 02:38Z: lmkd"}))
        s = main.status(tmp_path)
        assert s["inference"].startswith("Vulkan GPU (99 layers)") and s["model"] == "ready"
        assert s["error"].startswith("previous service process: last exit LOW_MEMORY")
        (tmp_path / "service-status.json").write_text(json.dumps({"state": "running", "error": "boom", "last_exit": "x"}))
        assert main.status(tmp_path)["error"] == "boom"
    finally:
        sys.modules.pop("main", None)


def test_mirror_loop_exits_when_source_changes(tmp_path, monkeypatch):
    """v2.5.5: the long-running mirror exits when link.py changes on disk (the runner restarts it with the new code)."""
    (tmp_path / "link.json").write_text(json.dumps({"code": CODE, "host": "127.0.0.1", "port": 9, "subnet": "127.0.0.1/32"}))
    stamps = iter(["a", "a", "b"])
    monkeypatch.setattr(L, "source_stamp", lambda: next(stamps))
    monkeypatch.setattr(L, "mirror_once", lambda local, log=print: (_ for _ in ()).throw(L.LinkError("down")))
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    monkeypatch.setattr(L.socket, "socket", lambda *a, **k: type("S", (), {"bind": lambda self, x: None})())
    assert L.main(["mirror", "--dir", str(tmp_path), "--loop", "300"]) == 0
    assert read_json(tmp_path / "link-status.json")["ok"] is False          # one failed pass ran, then it exited
