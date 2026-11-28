"""Platform adapter smoke tests: RKLLM shim (RKLLM stubbed), staging."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


# Android UI: see tests/test_android_droid.py (v2.4 service + control panel).


# -- RKLLM shim with RKLLM stubbed ---------------------------------------------
@pytest.fixture
def shim(monkeypatch):
    pytest.importorskip("flask")
    calls = {}

    class SP:
        pass

    fs = types.ModuleType("flask_server")
    fs.RKLLMSamplingParam = SP

    def run_inference(model, prompt, role, think, sp, max_tokens):
        calls.update(prompt=prompt, role=role, max_tokens=max_tokens, temp=sp.temperature,
                     keep=model.rkllm_infer_params.keep_history)
        return '{"ok": 1}<|im_end|>trailing'
    fs.run_inference = run_inference
    monkeypatch.setitem(sys.modules, "flask_server", fs)
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "odroid"))
    sys.modules.pop("rkllm_isa_server", None)
    mod = importlib.import_module("rkllm_isa_server")
    mod._model = types.SimpleNamespace(rkllm_infer_params=types.SimpleNamespace(keep_history=1))
    yield mod, calls
    sys.modules.pop("rkllm_isa_server", None)


def test_rkllm_shim_renders_full_conversation(shim):
    mod, calls = shim
    client = mod.app.test_client()
    msgs = [{"role": "system", "content": "PROTOCOL"}, {"role": "user", "content": "Task: x"},
            {"role": "assistant", "content": "{}"}, {"role": "user", "content": "Observation: 42"}]
    r = client.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 77, "temperature": 0.1})
    assert r.status_code == 200
    assert r.get_json()["choices"][0]["message"]["content"] == '{"ok": 1}'
    p = calls["prompt"]
    assert p.startswith("<|im_start|>system\nPROTOCOL<|im_end|>") and "Observation: 42" in p
    assert p.endswith("<|im_start|>assistant\n") and calls["keep"] == 0 and calls["max_tokens"] == 77


def test_rkllm_shim_works_with_isa_backend(shim):
    """End-to-end over real HTTP: OpenAICompatBackend(structured=none) -> shim."""
    import threading
    from werkzeug.serving import make_server
    from isa_core.backends.openai_compat import OpenAICompatBackend
    mod, _ = shim
    srv = make_server("127.0.0.1", 0, mod.app)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        b = OpenAICompatBackend(base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="rkllm",
                                structured="none", retries=0)
        assert b.chat([{"role": "user", "content": "hi"}], schema={"type": "object"}) == '{"ok": 1}'
        assert b.health() == "reachable"
    finally:
        srv.shutdown()


# -- Android staging ---------------------------------------------------------
def test_android_stage(tmp_path):
    sys.path.insert(0, str(REPO / "platforms" / "android"))
    try:
        stage = importlib.import_module("stage")
        out = stage.stage(tmp_path / "android")
    finally:
        sys.path.pop(0)
    for rel in ("main.py", "service.py", "droid.py", "isa.kv", "buildozer.spec",
                "isa_core/data/integrity.json", "isa_core/data/evals/train.yaml"):
        assert (out / rel).exists(), rel
    assert not list(out.rglob("__pycache__")) and not (out / "recipes").exists()
    spec = (out / "buildozer.spec").read_text()
    assert "foregroundServiceType=specialUse" in spec and "llama_cpp_python" not in spec
    assert "android.no-byte-compile-python = True" in spec and "pyyaml" not in spec.split("requirements =")[1].split("\n")[0]
    assert (out / "yaml" / "__init__.py").exists() and not list((out / "yaml").glob("*.so"))
