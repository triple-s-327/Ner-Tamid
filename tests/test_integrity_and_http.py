"""Integrity manifest checks and the OpenAI-compatible backend against a local fake server."""

from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import isa_core.integrity as integ
from isa_core.backends import BackendError
from isa_core.backends.openai_compat import OpenAICompatBackend

PKG = Path(integ.__file__).resolve().parent


@pytest.fixture
def pkg_copy(tmp_path, monkeypatch):
    dst = tmp_path / "isa_core"
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(integ, "PKG_DIR", dst)
    monkeypatch.setattr(integ, "MANIFEST", dst / "data" / "integrity.json")
    return dst


def test_shipped_manifest_matches():
    assert integ.verify_manifest() == []


def test_manifest_detects_tampering(pkg_copy):
    integ.write_manifest()
    assert integ.verify_manifest() == []
    p = pkg_copy / "data" / "evals" / "train.yaml"
    p.write_text(p.read_text() + "\n# tampered\n")
    with pytest.raises(integ.IntegrityError, match="train.yaml"):
        integ.verify_manifest()


def test_manifest_tolerates_compiled_only(pkg_copy):
    integ.write_manifest()
    src = pkg_copy / "meta.py"
    (pkg_copy / "__pycache__").mkdir(exist_ok=True)
    (pkg_copy / "__pycache__" / "meta.cpython-314.pyc").write_bytes(b"x")
    src.unlink()
    notes = integ.verify_manifest()
    assert any("compiled-only" in n for n in notes)


def test_missing_manifest_fails(pkg_copy):
    (pkg_copy / "data" / "integrity.json").unlink(missing_ok=True)
    with pytest.raises(integ.IntegrityError, match="missing"):
        integ.verify_manifest()


def test_runtime_guard(pkg_copy):
    g = integ.RuntimeGuard()
    g.verify()
    (pkg_copy / "data" / "evals" / "holdout.yaml").write_text("tasks: []\n")
    with pytest.raises(integ.IntegrityError):
        g.verify()


# -- fake OpenAI-compatible server ------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    last_body: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"data": [{"id": "m1"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.last_body = body
        if body.get("model") == "bad":
            return self._send(400, {"error": "bad model"})
        if body.get("model") == "trunc":
            return self._send(200, {"choices": [{"message": {"content": '{"analysis": "abc'},
                                                 "finish_reason": "length"}]})
        self._send(200, {"choices": [{"message": {"content": '{"ok": true}'}}]})


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compat_json_schema(server):
    b = OpenAICompatBackend(base_url=server, model="m1", structured="json_schema", retries=0)
    assert b.chat([{"role": "user", "content": "hi"}], schema={"type": "object"}) == '{"ok": true}'
    rf = _Handler.last_body["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == {"type": "object"}
    assert b.health() == "reachable"


def test_openai_compat_json_object_schema(server):
    b = OpenAICompatBackend(base_url=server, model="m1", structured="json_object_schema", retries=0)
    b.chat([{"role": "user", "content": "hi"}], schema={"type": "object"})
    assert _Handler.last_body["response_format"] == {"type": "json_object", "schema": {"type": "object"}}


def test_openai_compat_none_mode_omits_response_format(server):
    b = OpenAICompatBackend(base_url=server, model="m1", structured="none", retries=0)
    b.chat([{"role": "user", "content": "hi"}], schema={"type": "object"})
    assert "response_format" not in _Handler.last_body


def test_openai_compat_4xx_not_retried(server):
    b = OpenAICompatBackend(base_url=server, model="bad", retries=3)
    with pytest.raises(BackendError, match="HTTP 400"):
        b.chat([{"role": "user", "content": "hi"}])


def test_openai_compat_unreachable():
    b = OpenAICompatBackend(base_url="http://127.0.0.1:9/v1", model="m", retries=0, timeout_s=2)
    with pytest.raises(BackendError, match="Cannot reach"):
        b.chat([{"role": "user", "content": "hi"}])


def test_openai_compat_records_finish_reason(server):
    from isa_core.loop import reply_diag
    b = OpenAICompatBackend(base_url=server, model="trunc", structured="json_schema", retries=0)
    raw = b.chat([{"role": "user", "content": "hi"}], schema={"type": "object"})
    assert b.last_finish == "length"
    assert reply_diag(b, raw) == """17 chars, finish=length, ends '{"analysis": "abc'"""
    ok = OpenAICompatBackend(base_url=server, model="m1", structured="json_schema", retries=0)
    ok.chat([{"role": "user", "content": "hi"}])
    assert ok.last_finish is None
