"""v2.6.3: `seed-candidate --probe NAME` (human seed gated by the next iterate) and the 14B reflection model."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from isa_core import cli
from isa_core.config import load_config
from isa_core.jobrunner import validate_job
from isa_core.loop import CHECKPOINT, history_key
from isa_core.runtime import build_runtime, refiner_config

from conftest import SimModel


@pytest.fixture
def seeded_env(cfg, no_manifest, monkeypatch):
    """A real runtime on the linux config (SimModel backend); `cli._rt` returns it."""
    cfg["promotion"]["min_history"] = 2
    rt = build_runtime(cfg, backend=SimModel())
    monkeypatch.setattr(cli, "_rt", lambda args: rt)
    probes = Path(rt.paths["root"]) / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    return rt, probes


def _seed(rt, name):
    return cli.main(["--platform", "linux", "--state", str(rt.paths["root"]), "seed-candidate", "--probe", name])


def _probe(probes, name, sp, tg=None):
    body = {"system_prompt": sp}
    if tg is not None:
        body["tool_guidance"] = tg
    (probes / f"{name}.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")


def test_seed_saves_candidate_and_checkpoint(seeded_env, capsys):
    rt, probes = seeded_env
    active = rt.task_store.active_version
    _probe(probes, "cause1", "SKILL seeded rule: each run_python call is a new process.")
    assert _seed(rt, "cause1") == 0
    out = capsys.readouterr().out
    v = max(h["version"] for h in rt.task_store.history())
    assert f"seeded candidate v{v} from probe cause1 (parent v{active}" in out
    meta = next(h for h in rt.task_store.history() if h["version"] == v)
    assert meta["status"] == "candidate" and meta["parent"] == active
    p = rt.task_store.load(v)
    assert p["system_prompt"].startswith("SKILL seeded") and p["tool_guidance"] == rt.task_store.load(active)["tool_guidance"]
    notes = json.loads(p["notes"])
    assert notes["mode"] == "seed" and notes["seed"] == "cause1" and notes["added"]
    ck = json.loads((Path(rt.paths["root"]) / CHECKPOINT).read_text(encoding="utf-8"))
    assert ck["cand_v"] == v and ck["active_v"] == active and ck["hkey"] == history_key(rt.cfg) and ck["seed"] == "cause1"
    assert rt.task_store.active_version == active                      # nothing promoted by seeding


def test_seed_refusals(seeded_env, capsys):
    rt, probes = seeded_env
    active = rt.task_store.load()
    _probe(probes, "same", active["system_prompt"], active["tool_guidance"])
    assert _seed(rt, "same") == 2 and "identical to v" in capsys.readouterr().err
    _probe(probes, "leak", "SKILL the answer is 113.")                # a train answer literal (fc_sum)
    assert _seed(rt, "leak") == 2 and "answer literal" in capsys.readouterr().err
    assert _seed(rt, "../x") == 2 and "probe name" in capsys.readouterr().err
    _probe(probes, "ok1", "SKILL one")
    _probe(probes, "ok2", "SKILL two")
    assert _seed(rt, "ok1") == 0
    n = len(rt.task_store.history())
    assert _seed(rt, "ok2") == 2 and "already pending" in capsys.readouterr().err
    assert len(rt.task_store.history()) == n                           # second seed saved nothing


def test_next_iterate_gates_the_seed_without_the_refiner(seeded_env, monkeypatch):
    rt, probes = seeded_env
    eng0 = rt.engine(echo=None)
    eng0.baseline()                                                    # the active prompt has history
    _probe(probes, "cause1", "SKILL seeded candidate")
    assert _seed(rt, "cause1") == 0
    v = max(h["version"] for h in rt.task_store.history())
    rt2 = build_runtime(rt.cfg, backend=SimModel())
    eng = rt2.engine(echo=None)
    monkeypatch.setattr(eng, "propose", lambda **kw: (_ for _ in ()).throw(AssertionError("refiner called")))
    out = eng.run(1)
    assert out["cycles"] == 1
    st = next(h for h in rt2.task_store.history() if h["version"] == v)
    assert st["status"] in ("rejected", "active")                      # decided by the gate
    assert rt2.task_store.run_history(v, "train", eng.hkey)["runs"] >= 1
    assert not (Path(rt2.paths["root"]) / CHECKPOINT).exists()


CASES = [(["--probe", "cause1"], True), (["--probe", "c_1-x"], True), ([], False), (["--probe"], False),
         (["--probe", "../x"], False), (["--probe", "a b"], False), (["--probe", "a", "-n", "2"], False),
         (["cause1"], False), (["--probe", "x" * 41], False)]


@pytest.mark.parametrize("args, ok", CASES)
def test_runner_allows_seed_candidate(args, ok):
    assert (validate_job({"id": "j", "cmd": "seed-candidate", "args": args}) == "") is ok, args


def test_powershell_runner_seed_parity(tmp_path):
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        pytest.skip("no PowerShell")
    src = Path(__file__).resolve().parents[1] / "platforms" / "windows" / "isa-runner.ps1"
    body = src.read_text(encoding="utf-8")
    assert '$RunnerVersion = "1.9.2"' in body
    fn = body[body.index("function Get-JobArgs"):body.index("function Complete-Job")]
    script = fn + "\n" + "\n".join(
        f"$r = Test-Job (ConvertFrom-Json '{json.dumps({'id': 'j', 'cmd': 'seed-candidate', 'args': a})}'); "
        f"Write-Output ('{i}:' + ($r -eq ''))" for i, (a, _) in enumerate(CASES))
    (tmp_path / "t.ps1").write_text(script, encoding="utf-8")
    out = subprocess.run([pwsh, "-NoProfile", "-File", str(tmp_path / "t.ps1")], capture_output=True, text=True).stdout
    got = dict(line.split(":") for line in out.split() if ":" in line)
    assert {str(i): str(ok) for i, (_, ok) in enumerate(CASES)} == got


def test_14b_refiner_config_keeps_the_history_key():
    w = load_config("windows-testbed")
    rc = refiner_config(w)
    assert rc["model"] == "qwen2.5-coder:14b-instruct-q4_K_M" and rc["timeout_s"] == 3600
    other = json.loads(json.dumps(w))
    other["refiner"]["backend"]["model"] = "qwen2.5-coder:7b-instruct-q4_K_M"
    assert history_key(w) == history_key(other)                        # evaluations stay on the 3B task model
