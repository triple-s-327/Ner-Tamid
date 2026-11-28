"""v2.4 Android adapter (platforms/android/droid.py, main.py) — runs on Linux.

The live tests start a real host build of the bundled llama-server tag (b11723) with a small GGUF:
  ISA_TEST_LLAMA_SERVER=/path/to/llama-server  ISA_TEST_GGUF=/path/to/small.gguf
They are skipped when those are not set.
"""

import hashlib
import importlib
import io
import json
import os
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "platforms" / "android"))
droid = importlib.import_module("droid")
sys.path.pop(0)

BIN = os.environ.get("ISA_TEST_LLAMA_SERVER", "")
GGUF = os.environ.get("ISA_TEST_GGUF", "")
live = pytest.mark.skipif(not (BIN and GGUF and Path(BIN).exists() and Path(GGUF).exists()),
                          reason="set ISA_TEST_LLAMA_SERVER and ISA_TEST_GGUF")


# -- model download -------------------------------------------------------------------------
class FakeResp(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Serves `data`; drops the connection after `cut` bytes on the first call; honours Range."""
    def __init__(self, data, cut=None):
        self.data, self.cut, self.calls = data, cut, []

    def open(self, req, timeout=None):
        rng = req.headers.get("Range")
        self.calls.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        body = self.data[start:]
        if self.cut is not None and len(self.calls) == 1:
            body = body[: self.cut]
        return FakeResp(body, 206 if rng else 200)


def spec_for(data):
    return droid.ModelSpec("m.gguf", "http://x/m.gguf", len(data), hashlib.sha256(data).hexdigest(), "m")


def test_download_resumes_and_verifies(tmp_path, monkeypatch):
    monkeypatch.setattr(droid.time, "sleep", lambda s: None)
    data = os.urandom(3 << 20)
    op = FakeOpener(data, cut=1 << 20)
    # first call delivers 1 MiB then "ends"; the loop re-requests with Range
    p = droid.ensure_model(tmp_path, spec_for(data), opener=op)
    assert p.read_bytes() == data and (tmp_path / "m.gguf.ok").exists()
    assert op.calls[0] is None and op.calls[1] == f"bytes={1 << 20}-"
    # second call: already verified, no network
    assert droid.ensure_model(tmp_path, spec_for(data), opener=FakeOpener(b"")) == p


def test_download_rejects_bad_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(droid.time, "sleep", lambda s: None)
    data = os.urandom(1 << 20)
    bad = droid.ModelSpec("m.gguf", "http://x/m.gguf", len(data), "0" * 64, "m")
    with pytest.raises(RuntimeError, match="SHA-256"):
        droid.ensure_model(tmp_path, bad, opener=FakeOpener(data))
    assert not list(tmp_path.glob("m.gguf*"))


def test_hand_copied_model_is_verified_not_refetched(tmp_path):
    data = os.urandom(1 << 20)
    (tmp_path / "m.gguf").write_bytes(data)
    assert droid.ensure_model(tmp_path, spec_for(data), opener=FakeOpener(b"")).exists()


def test_default_opener_uses_certifi_context(tmp_path, monkeypatch):
    """v2.4.1: 2.4.0 built its opener with Python's default context, which on Android (p4a) has no CA
    store -> CERTIFICATE_VERIFY_FAILED. The default opener must carry the certifi-backed context."""
    import ssl
    import urllib.request
    ctx = ssl.create_default_context()
    monkeypatch.setattr(droid, "_ssl_context", lambda: ctx)
    seen = {}

    class Stop(Exception):
        pass

    def fake_build_opener(*handlers):
        seen["handlers"] = handlers
        raise Stop()
    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    with pytest.raises(Stop):
        droid.ensure_model(tmp_path, droid.ModelSpec("m.gguf", "https://x/m.gguf", 3, "0" * 64, "m"))
    https = [h for h in seen["handlers"] if isinstance(h, urllib.request.HTTPSHandler)]
    assert https and https[0]._context is ctx


def test_web_ssl_context_prefers_certifi():
    certifi = pytest.importorskip("certifi")
    from isa_core.tools.web import _ssl_context
    ctx = _ssl_context()
    assert ctx.verify_mode.name == "CERT_REQUIRED" and ctx.cert_store_stats()["x509_ca"] > 50


def test_pinned_model_spec():
    assert droid.MODEL.size == 2104932800 and len(droid.MODEL.sha256) == 64
    assert "f74adce6aa16316c625447af059dbebe4983757c" in droid.MODEL.url
    from isa_core.config import load_config
    assert load_config("android")["backend"]["model"] == droid.MODEL.alias


# -- server argv / cost ------------------------------------------------------------------------
def test_argv_picks_binary_by_profile(tmp_path):
    s = droid.LlamaServer(tmp_path, tmp_path / "m.gguf", tmp_path / "log")
    cpu = s.argv({"threads": 2, "gpu_layers": 0})
    vk = s.argv({"threads": 4, "gpu_layers": 99})
    assert cpu[0].endswith("libllama_server_cpu.so") and vk[0].endswith("libllama_server_vk.so")
    assert cpu[cpu.index("-t") + 1] == "2" and vk[vk.index("-ngl") + 1] == "99"
    assert cpu[cpu.index("-c") + 1] == "8192" and "-np" in cpu and "127.0.0.1" in cpu


def test_agent_cost_prefers_faster_step():
    assert droid.agent_cost(100, 10) > droid.agent_cost(300, 8)      # prompt-heavy agent steps
    assert droid.agent_cost(0, 10) == float("inf")


def test_missing_binary_is_server_error(tmp_path):
    s = droid.LlamaServer(tmp_path, tmp_path / "m.gguf", tmp_path / "log")
    with pytest.raises(droid.ServerError, match="missing"):
        s.start({"threads": 1, "gpu_layers": 0})


# -- live: real llama-server ---------------------------------------------------------------------
@pytest.fixture
def server(tmp_path):
    bins = tmp_path / "bin"
    bins.mkdir()
    os.symlink(BIN, bins / "libllama_server_cpu.so")
    os.symlink(BIN, bins / "libllama_server_vk.so")    # host build has no GPU: stands in for the Vulkan binary
    s = droid.LlamaServer(bins, Path(GGUF), tmp_path / "server.log", alias="test-model", port=18080, ctx=4096)
    yield s
    s.stop()


@live
def test_live_server_profile_restart_and_probe(server):
    server.ensure({"threads": 2, "gpu_layers": 0})
    assert server.health()
    pid = server.proc.pid
    server.ensure({"threads": 2, "gpu_layers": 0})          # same profile: no restart
    assert server.proc.pid == pid
    r = server.probe(16)
    assert r["pp_tps"] > 0 and r["tg_tps"] > 0, r
    server.ensure({"threads": 1, "gpu_layers": 0})          # profile change: restart
    assert server.proc.pid != pid and server.profile["threads"] == 1


@live
def test_live_autotune_caches(server, tmp_path):
    cache = tmp_path / "accel.json"
    logs = []
    ngl = droid.autotune(server, 2, candidates=(0, 99), cache=cache, log=logs.append)
    assert ngl in (0, 99) and len(logs) == 2
    c = json.loads(cache.read_text())
    assert c["gpu_layers"] == ngl and len(c["results"]) == 2
    assert droid.autotune(server, 2, candidates=(0, 99), cache=cache, log=logs.append) == ngl
    assert len(logs) == 2                                    # cached: no second measurement


@live
def test_live_isa_backend_structured_chat(server):
    """The shared OpenAI-compatible backend, json_schema mode, against the bundled server tag."""
    from isa_core.backends.openai_compat import OpenAICompatBackend
    server.ensure({"threads": 2, "gpu_layers": 0})
    b = OpenAICompatBackend(base_url=server.base + "/v1", model="test-model", structured="json_schema",
                            seed="random", retries=0, timeout_s=300)
    schema = {"type": "object", "properties": {"thought": {"type": "string"}, "answer": {"type": "integer"}},
              "required": ["thought", "answer"]}
    out = json.loads(b.chat([{"role": "user", "content": "What is 6*7? Reply as JSON."}], schema=schema,
                            max_tokens=96))
    assert set(out) >= {"thought", "answer"} and isinstance(out["answer"], int)
    assert b.health() == "reachable"


@live
def test_live_agent_task_through_runtime(server, tmp_path):
    """One real ISA agent task (in-process python tool, as on the phone) through the bundled server."""
    from isa_core.config import load_config
    from isa_core.runtime import build_runtime
    import yaml
    server.ensure({"threads": 2, "gpu_layers": 0})
    user = tmp_path / "u.yaml"
    user.write_text(yaml.safe_dump({"backend": {"base_url": server.base + "/v1", "model": "test-model",
                                                "timeout_s": 600}, "tools": {"web": False},
                                    "paths": {"state_dir": str(tmp_path / "st")}}))
    rt = build_runtime(load_config("android", str(user)))
    res = rt.run_task("Using Python, compute 17 * 23 and give the number.")
    rt.logger.close()
    assert res.steps >= 1 and res.trace_text(4000)   # a 0.5B model may fail the task; the contract is that it runs


# -- UI (Kivy stubbed) ----------------------------------------------------------------------------------
class _W:  # minimal widget stand-in
    def __init__(self, *a, **k):
        self.text = ""


def _stub_kivy(monkeypatch):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    mod("kivy")
    mod("kivy.app", App=type("App", (), {}))
    mod("kivy.clock", Clock=types.SimpleNamespace(schedule_interval=lambda *a: None))
    mod("kivy.lang", Builder=types.SimpleNamespace(load_file=lambda p: None))
    mod("kivy.uix")
    mod("kivy.uix.boxlayout", BoxLayout=type("BoxLayout", (), {"__init__": lambda self, **k: None}))
    mod("kivy.utils", platform="linux")


def test_ui_queue_controls_and_summary(monkeypatch, tmp_path):
    _stub_kivy(monkeypatch)
    monkeypatch.setenv("ISA_ANDROID_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        root = main.ISARoot()
        root.ids = types.SimpleNamespace(status_label=_W(), output_log=_W(), auto_btn=_W(), hold_btn=_W(),
                                         task_input=_W(), code_text=_W(), row_link=_W(), svc_state=_W(),
                                         model_box=_W(), model_bar=_W(), err_text=_W())
        assert root.queue("bench", ["-n", "3"])
        assert not root.queue("manifest")                       # not allow-listed
        assert "rejected" in root.ids.status_label.text
        root.ids.task_input.text = "Sum the numbers 1 to 10"
        root.run_task()
        jobs = sorted(p.name for p in (tmp_path / "runner" / "queue").glob("*.job"))
        assert len(jobs) == 2 and any(j.endswith("-ui-run.job") for j in jobs)
        root.toggle_auto()
        assert json.loads((tmp_path / "runner" / "AUTO").read_text()) == {"n": 10, "max_runs": 24}
        root.toggle_hold()
        assert (tmp_path / "runner" / "HOLD").exists() and root.ids.hold_btn.text == "HOLD: on"
        (tmp_path / "service-status.json").write_text(json.dumps({"state": "running", "link": "192.168.1.5:8765"}))
        (tmp_path / "link.json").write_text(json.dumps({"code": "ABCD-EFGH-JK23"}))
        root.refresh()
        assert root.ids.code_text.text == "ABCD-EFGH-JK23" and root.ids.row_link.value == "192.168.1.5:8765"
        assert root.ids.svc_state.text == "running" and root.ids.model_box.opacity == 0
        assert root.ids.auto_btn.bg == main.BTN_ON and root.ids.hold_btn.bg == main.BTN_HOLD
    finally:
        sys.modules.pop("main", None)


def test_ui_status_card_history_and_single_kv_load(monkeypatch, tmp_path):
    """v2.4.1 status card: download fraction, tones, markup-safe history; isa.kv loaded once (by App)."""
    _stub_kivy(monkeypatch)
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        (tmp_path / "runner").mkdir()
        (tmp_path / "service-status.json").write_text(json.dumps(
            {"state": "model: downloading", "model_bytes": 500, "model_total": 2000, "error": ""}))
        s = main.status(tmp_path)
        assert s["model_frac"] == 0.25 and s["tone"] == main.BUSY and s["code"] == "-"
        assert main.tone("running") == main.GOOD and main.tone("crashed") == main.BAD
        assert main.tone("model: retry 3: <urlopen error>") == main.BAD and main.tone("") == main.IDLE
        (tmp_path / "runner" / "digest.json").write_text(json.dumps({"jobs": [
            {"id": "j1", "cmd": "iterate", "rc": 0, "lines": ["[cycle 1] rejected: fib 5/8"]},
            {"id": "j2", "cmd": "health", "rc": 2, "note": "x"}]}))
        h = main.history(tmp_path)
        assert "&bl;cycle 1&br;" in h and "[cycle 1]" not in h          # escaped, not parsed as markup
        assert h.index("health") < h.index("iterate")                   # newest first
        assert "No jobs yet" in main.history(tmp_path / "nowhere")
        src = (REPO / "platforms" / "android" / "main.py").read_text()
        assert "Builder.load_file(" not in src and "from kivy.lang import Builder" not in src  # App auto-loads isa.kv
        kv = (REPO / "platforms" / "android" / "isa.kv").read_text()
        for wid in ("svc_state", "svc_dot", "model_box", "model_bar", "model_text", "code_text", "err_text",
                    "row_link", "row_power", "row_runner", "row_inference", "row_autopilot", "row_prompt",
                    "auto_btn", "hold_btn", "output_log", "task_input", "status_label"):
            assert f"id: {wid}" in kv, wid
        assert main.system_insets() == (0, 0)                            # off Android
    finally:
        sys.modules.pop("main", None)


def test_service_layout_and_code(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("service", None)
    svc = importlib.import_module("service")
    try:
        L = svc.layout(tmp_path)
        assert L["runner"].is_dir() and L["models"].is_dir()
        c1 = svc.link_code(L["link"])
        assert c1 == svc.link_code(L["link"])                   # stable across restarts
    finally:
        sys.modules.pop("service", None)


def test_transfer_seed_once_and_only_on_fresh_store(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("service", None)
    svc = importlib.import_module("service")
    try:
        from isa_core.prompts import PromptStore
        st = tmp_path / "state"
        assert svc.transfer_seed(st) == "adopted v2"
        store = PromptStore(st / "prompts", "task")
        assert store.active_version == 2
        assert "Run code and print values to verify results" in store.load()["system_prompt"]
        assert svc.transfer_seed(st) == "skipped"                       # marker: once only
        st2 = tmp_path / "state2"
        s2 = PromptStore(st2 / "prompts", "task")
        s2.promote(s2.save_candidate({"system_prompt": "x"}, parent=1))  # ISA already has its own history
        assert svc.transfer_seed(st2) == "skipped" and s2.active_version == 2
    finally:
        sys.modules.pop("service", None)


def test_ui_refresh_with_running_server_profile(monkeypatch, tmp_path):
    """v2.5.1: server_profile is a dict while llama-server runs (charging); 2.4.1-2.5.0 did `prof + str` -> TypeError
    in the 3 s Clock refresh, which closed the app right after the loading screen. refresh() must also never raise."""
    _stub_kivy(monkeypatch)
    monkeypatch.setenv("ISA_ANDROID_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        assert main.profile_text(None) == "stopped"
        assert main.profile_text({"threads": 4, "gpu_layers": 99}) == "Vulkan GPU (99 layers), 4 threads"
        assert main.profile_text({"threads": 2, "gpu_layers": 0}) == "CPU, 2 threads"
        assert main.profile_text("legacy") == "legacy"
        (tmp_path / "runner").mkdir(exist_ok=True)
        (tmp_path / "service-status.json").write_text(json.dumps(
            {"state": "running", "server_profile": {"threads": 4, "gpu_layers": 99}, "link": "192.168.1.223:8765",
             "accel_fallback": ""}))
        s = main.status(tmp_path)
        assert s["inference"] == "Vulkan GPU (99 layers), 4 threads"
        root = main.ISARoot()
        root.ids = types.SimpleNamespace(status_label=_W(), output_log=_W(), auto_btn=_W(), hold_btn=_W(),
                                         task_input=_W(), code_text=_W(), row_link=_W(), svc_state=_W(),
                                         model_box=_W(), model_bar=_W(), err_text=_W(), row_inference=_W())
        root.refresh()
        assert root.ids.row_inference.value == "Vulkan GPU (99 layers), 4 threads"
        monkeypatch.setattr(main, "status", lambda base: 1 / 0)                  # any render error
        root.refresh()                                                           # must not raise
        assert "UI refresh error: ZeroDivisionError" in root.ids.status_label.text
        svc = (REPO / "platforms" / "android" / "service.py").read_text()
        assert 'st.set(state="running", server_profile=prof' in svc            # autotune label cleared
    finally:
        sys.modules.pop("main", None)
