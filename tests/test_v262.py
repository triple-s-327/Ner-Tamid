"""v2.6.2: `eval --probe NAME` evaluates a hand-written prompt from <state>/probes (diagnostic, not recorded)."""
import json
from pathlib import Path

import pytest
import yaml

from isa_core.jobrunner import validate_job


def _rt_factory(tmp_path, seen):
    from isa_core.prompts import PromptStore
    from isa_core.evaluator import SuiteResult, TaskScore

    class Ev:
        def evaluate(self, prompt, suite, repeats=1):
            seen.append(dict(prompt))
            t = TaskScore(id="count3", det=1.0, judge=None, overall=1.0, passed=True, steps=2)
            return SuiteResult(suite=suite, score=1.0, tasks=[t], runs=repeats)

    class RT:
        def __init__(self, cfg):
            self.paths = {"root": tmp_path / "st"}
            self.task_store = PromptStore(tmp_path / "st" / "prompts", "task", keep=5)
            if self.task_store.active_version == 1:     # built once per cli.main call: seed only once
                v = self.task_store.save_candidate({"system_prompt": "ACTIVE", "tool_guidance": "TG"}, parent=1)
                self.task_store.promote(v, 0.5)
            self.evaluator = Ev()

            class L:
                def close(self): pass
            self.logger = L()
    return RT


@pytest.fixture
def probe_env(tmp_path, monkeypatch):
    import isa_core.runtime as rt_mod
    seen = []
    monkeypatch.setattr(rt_mod, "build_runtime", _rt_factory(tmp_path, seen))
    (tmp_path / "st" / "probes").mkdir(parents=True)
    return tmp_path, seen


def _main(tmp_path, *a):
    from isa_core import cli
    return cli.main(["--platform", "linux", "--state", str(tmp_path / "st"), "eval", *a])


def test_probe_replaces_agent_fields_and_is_not_recorded(probe_env, capsys):
    tmp_path, seen = probe_env
    (tmp_path / "st" / "probes" / "cause1.yaml").write_text(
        yaml.safe_dump({"system_prompt": "PROBE RULES"}), encoding="utf-8")
    idx = tmp_path / "st" / "prompts" / "task" / "index.json"
    assert _main(tmp_path, "--probe", "cause1", "-n", "3") == 0
    before = idx.read_text(encoding="utf-8")
    assert seen[-1]["system_prompt"] == "PROBE RULES" and seen[-1]["tool_guidance"] == "TG"
    assert seen[-1]["probe"] == "cause1"
    out = capsys.readouterr().out
    assert "train score (probe cause1 on task v2, 3 run(s)): 1.000" in out
    assert "[eval] probe cause1 on task v2: 3/3 passed, count3=3" in out
    # a second probe eval leaves the store untouched (no candidate, no history)
    assert _main(tmp_path, "--probe", "cause1") == 0
    assert idx.read_text(encoding="utf-8") == before
    assert "history" not in json.loads(before)["versions"]["2"]


def test_plain_eval_still_uses_active(probe_env, capsys):
    tmp_path, seen = probe_env
    assert _main(tmp_path, "-n", "2") == 0
    assert seen[-1]["system_prompt"] == "ACTIVE" and "probe" not in seen[-1]
    assert "train score (task v2, 2 run(s))" in capsys.readouterr().out


@pytest.mark.parametrize("name, body, msg", [
    ("missing", None, "probe not found"),
    ("empty", {"other": 1}, "needs system_prompt"),
    ("long", {"system_prompt": "x" * 6001}, "at most 6000"),
    ("nontext", {"system_prompt": "ok", "tool_guidance": 5}, "must be text"),
])
def test_bad_probes_rc2(probe_env, capsys, name, body, msg):
    tmp_path, seen = probe_env
    if body is not None:
        (tmp_path / "st" / "probes" / f"{name}.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
    assert _main(tmp_path, "--probe", name) == 2
    assert msg in capsys.readouterr().err and not seen


def test_probe_name_cannot_escape(probe_env, capsys):
    tmp_path, seen = probe_env
    (tmp_path / "st" / "x.yaml").write_text(yaml.safe_dump({"system_prompt": "X"}), encoding="utf-8")
    assert _main(tmp_path, "--probe", "../x") == 2
    assert "probe name" in capsys.readouterr().err and not seen


CASES = [([], True), (["--probe", "cause1"], True), (["--probe", "c_1-x", "-n", "10"], True),
         (["-n", "4", "--suite", "train", "--probe", "a"], True),
         (["--probe", "../x"], False), (["--probe", "a b"], False), (["--probe"], False),
         (["--probe", "a", "--probe", "b"], False), (["--probe", "x" * 41], False), (["--probe", "a;b"], False)]


@pytest.mark.parametrize("args, ok", CASES)
def test_runner_allows_eval_probe(args, ok):
    assert (validate_job({"id": "j", "cmd": "eval", "args": args}) == "") is ok, args


def test_powershell_runner_probe_parity(tmp_path):
    import shutil, subprocess
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        pytest.skip("no PowerShell")
    src = Path(__file__).resolve().parents[1] / "platforms" / "windows" / "isa-runner.ps1"
    body = src.read_text(encoding="utf-8")
    assert '$RunnerVersion = "1.9.2"' in body
    fn = body[body.index("function Get-JobArgs"):body.index("function Complete-Job")]
    script = fn + "\n" + "\n".join(
        f"$r = Test-Job (ConvertFrom-Json '{json.dumps({'id': 'j', 'cmd': 'eval', 'args': a})}'); "
        f"Write-Output ('{i}:' + ($r -eq ''))" for i, (a, _) in enumerate(CASES))
    (tmp_path / "t.ps1").write_text(script, encoding="utf-8")
    out = subprocess.run([pwsh, "-NoProfile", "-File", str(tmp_path / "t.ps1")], capture_output=True, text=True).stdout
    got = dict(line.split(":") for line in out.split() if ":" in line)
    assert {str(i): str(ok) for i, (_, ok) in enumerate(CASES)} == got
