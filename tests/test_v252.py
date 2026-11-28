"""v2.5.2: repetition aborts are failed replies (not outages); resumable drill top-up; phone runner
re-queues an interrupted drill; UI starts a stopped service; heartbeat memory diagnostic."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from isa_core.agent import Agent
from isa_core.backends import BackendError
from isa_core.backends.base import is_generation_abort
from isa_core.backends.openai_compat import OpenAICompatBackend
from isa_core.jobrunner import MAX_RESUMES, JobRunner, read_json
from isa_core.runtime import build_runtime
from isa_core.tools.registry import ToolRegistry

from conftest import SimModel

REPO = Path(__file__).resolve().parents[1]
ABORT = {"error": {"message": "prediction aborted, token repeat limit reached", "type": "api_error",
                   "param": None, "code": None}}


class _H(BaseHTTPRequestHandler):
    mode = "abort"
    hits = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        type(self).hits += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = ABORT if self.mode == "abort" else {"error": {"message": "model runner has crashed"}}
        data = json.dumps(body).encode()
        self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def srv():
    s = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    _H.hits = 0
    yield f"http://127.0.0.1:{s.server_port}/v1"
    s.shutdown()


def test_abort_marker():
    assert is_generation_abort(json.dumps(ABORT))
    assert not is_generation_abort('{"error":{"message":"model runner has crashed"}}')
    assert not is_generation_abort("")


def test_repeat_abort_is_an_empty_reply_not_an_outage(srv):
    _H.mode = "abort"
    b = OpenAICompatBackend(base_url=srv, model="m", retries=2)
    assert b.chat([{"role": "user", "content": "hi"}]) == ""
    assert b.last_finish == "aborted" and b.aborts == 1
    assert _H.hits == 1                                   # same request is not retried


def test_other_500_is_still_a_backend_error(srv):
    _H.mode = "crash"
    b = OpenAICompatBackend(base_url=srv, model="m", retries=1)
    with pytest.raises(BackendError):
        b.chat([{"role": "user", "content": "hi"}])
    assert _H.hits == 2                                   # transient 5xx keeps its retry


def test_agent_run_with_aborts_fails_without_backend_error(srv, tmp_path):
    _H.mode = "abort"
    b = OpenAICompatBackend(base_url=srv, model="m", retries=0)
    tools = ToolRegistry(tmp_path, {"python": "off"})
    agent = Agent(b, tools, {"system_prompt": "x", "tool_guidance": ""}, max_steps=2)
    res = agent.run("say hi")
    assert not (res.error or "").startswith("backend")   # the evaluator flags backend errors by this prefix
    assert res.parse_failures == 2 and not res.final_answer


def test_baseline_top_up_is_recorded_run_by_run(cfg, no_manifest):
    """A process killed mid top-up keeps the finished runs; the next baseline needs only the rest."""
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    need = int(cfg["promotion"]["min_history"])
    rep = int(cfg["promotion"]["repeats"])
    assert need - rep >= 2, "fixture must need a top-up"
    real, calls = rt.evaluator.evaluate_runs, []

    def dying(prompt, suite, repeats=1):
        calls.append(repeats)
        if len(calls) == 3:                               # 1 baseline call + 1 top-up run, then the kill
            raise KeyboardInterrupt("killed")
        return real(prompt, suite, repeats)
    eng.evaluator.evaluate_runs = dying
    with pytest.raises(KeyboardInterrupt):
        eng.baseline()
    v = rt.task_store.active_version
    assert rt.task_store.run_history(v, "train", eng.hkey)["runs"] == rep + 1
    eng.evaluator.evaluate_runs = real
    eng2 = rt.engine(echo=None)
    calls.clear()
    eng2.evaluator.evaluate_runs = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    eng2.baseline()
    # resumed: the kept runs count, so only max(repeats, remainder) runs are scored now
    assert eng2.history["runs"] == rep + 1 + max(rep, need - rep - 1)
    assert len(calls) == 1 + max(0, need - (rep + 1) - rep)


class _Ex:
    def __init__(self):
        self.calls = []

    def __call__(self, job, log, should_stop):
        self.calls.append(job["cmd"])
        Path(log).write_text("[drill] result: PASS\n")
        return 0, ""


def _running(root, jid, cmd):
    (root / "running").mkdir(parents=True, exist_ok=True)
    (root / "running" / f"{jid}.job").write_text(json.dumps({"id": jid, "cmd": cmd, "args": []}))


def test_interrupted_drill_is_requeued_up_to_the_limit(tmp_path):
    for i in range(MAX_RESUMES + 1):
        _running(tmp_path, "p12-drill", "drill")
        JobRunner(tmp_path, _Ex())
        queued = (tmp_path / "queue" / "p12-drill.job").exists()
        assert queued == (i < MAX_RESUMES)
        (tmp_path / "queue" / "p12-drill.job").unlink(missing_ok=True)
    ev = [e["text"] for e in read_json(tmp_path / "digest.json")["events"]]
    assert f"re-queued to resume (1/{MAX_RESUMES})" in ev and f"re-queued to resume ({MAX_RESUMES}/{MAX_RESUMES})" in ev
    assert read_json(tmp_path / "auto-state.json")["resumes"] == {"p12-drill": MAX_RESUMES}


def test_interrupted_export_is_not_requeued_and_drill_runs_after_resume(tmp_path):
    _running(tmp_path, "ex-export", "export")          # v2.5.4: an iterate IS re-queued now; export is not
    JobRunner(tmp_path, _Ex())
    assert not list((tmp_path / "queue").glob("*.job"))
    _running(tmp_path, "p13-drill", "drill")
    ex = _Ex()
    r = JobRunner(tmp_path, ex, heartbeat_s=0.05)
    assert r.tick() == "ran" and ex.calls == ["drill"]
    assert read_json(tmp_path / "done" / "p13-drill.json")["rc"] == 0


def test_heartbeat_has_runner_start_and_memory(tmp_path):
    r = JobRunner(tmp_path, _Ex())
    r.heartbeat("idle")
    hb = read_json(tmp_path / "heartbeat.json")
    assert hb["runner_started"] == r.started and hb["runner_version"] == "py-1.3.1"
    if Path("/proc/self/status").exists():
        assert isinstance(hb["rss_mb"], int) and hb["rss_mb"] > 0


def _stub_kivy(monkeypatch):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    mod("kivy")
    mod("kivy.app", App=type("App", (), {}))
    mod("kivy.clock", Clock=types.SimpleNamespace(schedule_interval=lambda *a: None,
                                                   schedule_once=lambda *a: None))
    mod("kivy.uix")
    mod("kivy.uix.boxlayout", BoxLayout=type("BoxLayout", (), {"__init__": lambda self, **k: None}))
    mod("kivy.utils", platform="linux")


def test_ui_starts_a_stopped_service(monkeypatch, tmp_path):
    _stub_kivy(monkeypatch)
    monkeypatch.setenv("ISA_ANDROID_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        (tmp_path / "runner").mkdir(exist_ok=True)
        hb = tmp_path / "runner" / "heartbeat.json"
        assert not main.service_alive(tmp_path)                                    # no heartbeat
        now = time.time()
        hb.write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 60))}))
        assert main.service_alive(tmp_path, now=now)
        assert not main.service_alive(tmp_path, now=now + 600)                     # stale: service died
        root = main.ISARoot()
        monkeypatch.setattr(main, "platform", "android")
        root.ids = types.SimpleNamespace(status_label=types.SimpleNamespace(text=""))
        started = []
        root.start_service = lambda: started.append(1)
        hb.write_text(json.dumps({"at": "2026-10-20T02:17:35Z"}))                  # killed by the update
        root.ensure_service()
        assert started == [1] and "started" in root.ids.status_label.text
        hb.write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        root.ensure_service()
        assert started == [1]                                                      # alive: not restarted
        root.start_service = lambda: 1 / 0
        hb.unlink()
        root.ensure_service()                                                      # must not raise
        assert "service start failed" in root.ids.status_label.text
    finally:
        sys.modules.pop("main", None)
