"""v2.6.1: run_python / run_shell children cannot hang the loop (10-26: iterate 005 hung 4 h on agent code
`os.system('run.sh')` -- a grandchild kept the captured pipes open after the 30 s timeout)."""
from __future__ import annotations

import os
import sys
import time

import pytest

from isa_core.tools.registry import ToolRegistry, _child_env, run_child
import subprocess


def _reg(tmp_path, **pol):
    return ToolRegistry(workspace=tmp_path, policy={"python": "subprocess", "timeout_s": 2, **pol})


def test_normal_output_unchanged(tmp_path):
    r = _reg(tmp_path).execute("run_python", {"code": "print(6 * 7)"})
    assert r.success and r.output == "42"
    r = _reg(tmp_path).execute("run_python", {"code": "import sys; print('x'); sys.exit(3)"})
    assert not r.success and "[exit 3]" in r.output


def test_grandchild_holding_the_pipes_cannot_hang(tmp_path):
    code = ("import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "time.sleep(60)\n")
    t0 = time.monotonic()
    r = _reg(tmp_path).execute("run_python", {"code": code})
    assert not r.success and "TIMEOUT" in r.output
    assert time.monotonic() - t0 < 15


def test_escaped_grandchild_cannot_hang(tmp_path):
    # the child exits at once, a detached grandchild (own session) keeps stdout open
    code = ("import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
            "print('started')\n")
    t0 = time.monotonic()
    r = _reg(tmp_path).execute("run_python", {"code": code})
    assert "TIMEOUT" in r.output and time.monotonic() - t0 < 20


def test_stdin_is_closed(tmp_path):
    t0 = time.monotonic()
    r = _reg(tmp_path).execute("run_python", {"code": "input('press enter')"})
    assert not r.success and "EOFError" in r.output and time.monotonic() - t0 < 2


def test_shell_uses_the_same_guard(tmp_path):
    reg = _reg(tmp_path, shell=True)
    assert reg.execute("run_shell", {"command": "echo hi"}).output == "hi"
    t0 = time.monotonic()
    r = reg.execute("run_shell", {"command": "sleep 60 & sleep 60"})
    assert "TIMEOUT" in r.output and time.monotonic() - t0 < 15


def test_run_child_raises_like_subprocess_run(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        run_child([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1, cwd=str(tmp_path),
                  env=_child_env())


def test_child_env_keeps_system_drive(monkeypatch):
    monkeypatch.setenv("SYSTEMDRIVE", "C:")
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    env = _child_env()
    assert env.get("SYSTEMDRIVE") == "C:" and "GITHUB_TOKEN" not in env


def test_every_communicate_is_bounded(tmp_path, monkeypatch):
    """CPython's subprocess.run calls an unbounded communicate() after a timeout on Windows only, so the
    10-26 hang cannot be reproduced on Linux; check the mechanism instead: run_child never waits on the
    pipes without a timeout, also on the abandon path (tree kill did not release them)."""
    import isa_core.tools.registry as reg
    seen = []
    real = subprocess.Popen.communicate

    def spy(self, input=None, timeout=None):
        seen.append(timeout)
        return real(self, input=input, timeout=timeout)
    monkeypatch.setattr(subprocess.Popen, "communicate", spy)
    monkeypatch.setattr(reg, "_kill_tree", lambda proc: None)      # simulate a kill that frees nothing
    code = ("import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)\n")
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_child([sys.executable, "-c", code], timeout=1, cwd=str(tmp_path), env=_child_env(), grace_s=1)
    assert time.monotonic() - t0 < 6 and len(seen) == 2 and all(t is not None for t in seen)
