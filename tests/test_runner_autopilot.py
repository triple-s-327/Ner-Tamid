"""Runner 1.7.0 autopilot + digest (end-to-end with a fake isa command). Needs PowerShell 7:
set ISA_PWSH to its path (skipped otherwise)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1] / "platforms" / "windows" / "isa-runner.ps1"
PWSH = os.environ.get("ISA_PWSH") or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(not PWSH or os.name == "nt", reason="needs pwsh on a POSIX host")

FAKE = """#!/bin/sh
case "$1" in
  iterate) echo "[loop] baseline task v27: 0.833"; echo "[cycle 1] rejected: insufficient gain"
           [ -f "$(dirname "$0")/promote" ] && echo "[cycle 2] promoted: improved: collatz27 2/2"
           echo "noise"; echo "clean cycles: 60 (with a candidate: 31)"
           [ -f "$(dirname "$0")/fail" ] && exit 3 ;;
  export) echo "exported" ;;
  run) echo "Answer: got[$2]"; echo "steps=2 success=True tools=['run_python']"
       case "$2" in FAIL*) exit 1 ;; esac ;;
esac
exit 0
"""


def _run(tmp: Path, seconds: int) -> Path:
    rd = tmp / "runner"
    proc = subprocess.Popen([PWSH, "-NoProfile", "-File", str(RUNNER), "-RunnerDir", str(rd),
                             "-IsaCmd", str(tmp / "isa.sh"), "-PollSeconds", "1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(seconds)
    (rd / "STOP").write_text("")
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    return rd


def _setup(tmp: Path, auto: str | None) -> None:
    (tmp / "isa.sh").write_text(FAKE)
    (tmp / "isa.sh").chmod(0o755)
    (tmp / "runner").mkdir()
    if auto is not None:
        (tmp / "runner" / "AUTO").write_text(auto)


def _digest(rd: Path) -> dict:
    return json.loads((rd / "digest.json").read_text(encoding="utf-8-sig"))


def test_autopilot_respects_max_runs_and_reports_promotion(tmp_path):
    _setup(tmp_path, '{"n": 7, "max_runs": 2}')
    (tmp_path / "promote").write_text("")
    rd = _run(tmp_path, 10)
    done = sorted(p.name for p in (rd / "done").glob("*.json"))
    assert len(done) == 4 and done[0].endswith("-001-a-iterate.json") and done[3].endswith("-002-b-export.json")
    d = _digest(rd)
    assert d["runner_version"] == "1.9.2" and d["autopilot"].startswith("on (2/2")
    it = [j for j in d["jobs"] if j["cmd"] == "iterate"]
    assert it[0]["args"] == "-n 7" and "noise" not in it[0]["lines"]
    assert it[0]["lines"][-1].startswith("clean cycles:")
    assert sum("promoted" in e["text"] for e in d["events"]) == 2


def test_autopilot_pauses_on_job_error(tmp_path):
    _setup(tmp_path, "not json")                     # bad content -> defaults (n=10)
    (tmp_path / "fail").write_text("")
    rd = _run(tmp_path, 8)
    assert not (rd / "AUTO").exists() and (rd / "AUTO.paused").exists()
    d = _digest(rd)
    assert d["autopilot"] == "paused"
    assert [j["args"] for j in d["jobs"] if j["cmd"] == "iterate"] == ["-n 10"]
    assert any(e["text"].startswith("job error: rc=3") for e in d["events"])
    assert any("autopilot paused" in e["text"] for e in d["events"])


def test_no_auto_jobs_without_auto_or_on_hold(tmp_path):
    _setup(tmp_path, None)
    rd = _run(tmp_path, 4)
    assert not list((rd / "done").glob("*.json"))
    tmp2 = tmp_path / "h"
    tmp2.mkdir()
    _setup(tmp2, "{}")
    (tmp2 / "runner" / "HOLD").write_text("")
    rd2 = _run(tmp2, 4)
    assert not list((rd2 / "queue").glob("*.job")) and not list((rd2 / "done").glob("*.json"))


def test_run_job_passes_task_as_one_argument_and_rejects_metacharacters(tmp_path):
    _setup(tmp_path, None)
    rd = tmp_path / "runner"
    (rd / "queue").mkdir()
    good = "Using Python, reverse the string 'stressed'. Report only the result."
    (rd / "queue" / "20261017-78-run.job").write_text(json.dumps({"id": "20261017-78-run", "cmd": "run", "args": [good]}))
    (rd / "queue" / "20261017-79-run.job").write_text(json.dumps({"id": "20261017-79-run", "cmd": "run",
                                                                  "args": ["x; rm -rf \"$HOME\" | cat > /etc/passwd"]}))
    (rd / "queue" / "20261017-80-run.job").write_text(json.dumps({"id": "20261017-80-run", "cmd": "run",
                                                                  "args": [good, "--state", "/tmp"]}))
    _run(tmp_path, 6)
    log = (rd / "done" / "20261017-78-run.log").read_text()
    assert f"Answer: got[{good}]" in log                       # arrived as one argument, quotes intact
    assert json.loads((rd / "done" / "20261017-78-run.json").read_text(encoding="utf-8-sig"))["rc"] == 0
    for bad in ("79", "80"):
        j = json.loads((rd / "done" / f"20261017-{bad}-run.json").read_text(encoding="utf-8-sig"))
        assert j["rc"] == -2 and j["note"].startswith("rejected: run accepts one task string")
        assert not (rd / "done" / f"20261017-{bad}-run.log").exists()
    d = _digest(rd)
    lines = [l for j in d["jobs"] if j["id"] == "20261017-78-run" for l in j["lines"]]
    assert any(l.startswith("Answer: got[") for l in lines) and any(l.startswith("steps=2") for l in lines)


def test_failed_run_probe_is_a_result_not_a_job_error(tmp_path):
    _setup(tmp_path, '{"n": 1, "max_runs": 1}')
    rd = tmp_path / "runner"
    (rd / "queue").mkdir()
    (rd / "queue" / "20261017-81-run.job").write_text(json.dumps({"id": "20261017-81-run", "cmd": "run",
                                                                  "args": ["FAIL this one"]}))
    _run(tmp_path, 6)
    assert json.loads((rd / "done" / "20261017-81-run.json").read_text(encoding="utf-8-sig"))["rc"] == 1
    assert (rd / "AUTO").exists() and not (rd / "AUTO.paused").exists()
    d = _digest(rd)
    assert not any("job error" in e["text"] or "paused" in e["text"] for e in d["events"])
    assert [j for j in d["jobs"] if j["id"] == "20261017-81-run"][0]["rc"] == 1


def test_runner_keeps_android_mirror_alive(tmp_path):
    """1.7.0: android\\link.json present -> one `isa_core.link mirror` process; it reports an unreachable phone."""
    repo = Path(__file__).resolve().parents[1]
    _setup(tmp_path, None)
    py = tmp_path / "py.sh"
    py.write_text(f'#!/bin/sh\nPYTHONPATH="{repo}" exec python3 "$@"\n')
    py.chmod(0o755)
    ad = tmp_path / "android"
    ad.mkdir()
    (ad / "link.json").write_text(json.dumps({"code": "ABCD-EFGH-JK23", "host": "127.0.0.1", "port": 9,
                                              "subnet": "127.0.0.1/32"}))
    rd = tmp_path / "runner"
    proc = subprocess.Popen([PWSH, "-NoProfile", "-File", str(RUNNER), "-RunnerDir", str(rd),
                             "-IsaCmd", str(tmp_path / "isa.sh"), "-PollSeconds", "1", "-MirrorPy", str(py)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while time.time() - t0 < 30 and not (ad / "link-status.json").exists():
            time.sleep(0.5)
        st = json.loads((ad / "link-status.json").read_text())
        assert st["ok"] is False and "not found" in st["error"]
    finally:
        (rd / "STOP").write_text("")
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        subprocess.run(["pkill", "-f", str(ad)], check=False)


def test_iterate_waits_for_backend_then_runs(tmp_path):
    """1.9.0: with ISA_BACKEND_PROBE set to a dead URL an iterate stays queued (heartbeat waiting-backend);
    once the server answers, the job runs."""
    import http.server
    import json
    import socket
    import threading
    _setup(tmp_path, None)
    rd = tmp_path / "runner"
    (rd / "queue").mkdir()
    (rd / "queue" / "20260101-000000-001-a-iterate.job").write_text(
        json.dumps({"id": "20260101-000000-001-a-iterate", "cmd": "iterate", "args": ["-n", "1"]}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, ISA_BACKEND_PROBE=f"http://127.0.0.1:{port}/api/version")
    proc = subprocess.Popen([PWSH, "-NoProfile", "-File", str(RUNNER), "-RunnerDir", str(rd),
                             "-IsaCmd", str(tmp_path / "isa.sh"), "-PollSeconds", "1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        time.sleep(6)
        hb = json.loads((rd / "heartbeat.json").read_text(encoding="utf-8-sig"))
        assert hb["state"] == "waiting-backend" and hb["job"] == "20260101-000000-001-a-iterate"
        assert list((rd / "queue").glob("*.job")) and not list((rd / "done").glob("*.json"))

        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.end_headers(); self.wfile.write(b'{"version":"0"}')

            def log_message(self, *a):
                pass
        srv = http.server.HTTPServer(("127.0.0.1", port), _H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        time.sleep(6)
        srv.shutdown()
        done = sorted(p.name for p in (rd / "done").glob("*.json"))
        assert done == ["20260101-000000-001-a-iterate.json"]
    finally:
        (rd / "STOP").write_text("")
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
