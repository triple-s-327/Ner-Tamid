"""v2.8.3: probe YAML `model:` evaluates the probe on another task model under its own history key.
(v2.8.4: the 2.8.3 D2 held-schema tests are gone with D2 itself.)"""
import json
import pytest

# -- probe `model:` (Q8_0 test) ------------------------------------------------------------------------
from pathlib import Path
import yaml
from isa_core import cli
from isa_core import runtime as runtime_mod
from isa_core.loop import history_key
from conftest import SimModel


class Listed(SimModel):
    def __init__(self, listed=True):
        super().__init__()
        self.listed = listed

    def health(self):
        return "reachable" if self.listed else "reachable; model 'q8' not listed (have: q4)"


@pytest.fixture
def menv(cfg, no_manifest, monkeypatch):
    rt = runtime_mod.build_runtime(cfg, backend=SimModel())
    monkeypatch.setattr(cli, "_rt", lambda args: rt)
    probes = Path(rt.paths["root"]) / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    built = []
    real = runtime_mod.build_runtime

    def fake(cfg2, backend=None, **kw):
        built.append(cfg2)
        return real(cfg2, backend=Listed(menv_listed[0]), **kw)
    menv_listed = [True]
    monkeypatch.setattr(runtime_mod, "build_runtime", fake)
    return rt, probes, built, menv_listed


def _cli(rt, *args):
    return cli.main(["--platform", "linux", "--state", str(rt.paths["root"]), *args])


def test_model_probe_runs_on_that_model_under_its_own_key(menv, capsys):
    rt, probes, built, _ = menv
    (probes / "q8.yaml").write_text(yaml.safe_dump({"model": "qwen2.5-coder:3b-instruct-q8_0"}), encoding="utf-8")
    assert _cli(rt, "eval", "--probe", "q8", "-n", "1") == 0
    assert built and built[0]["backend"]["model"] == "qwen2.5-coder:3b-instruct-q8_0"
    assert rt.cfg["backend"]["model"] != "qwen2.5-coder:3b-instruct-q8_0"          # active config untouched
    out = capsys.readouterr().out
    assert "[model qwen2.5-coder:3b-instruct-q8_0]" in out and "[eval] probe q8" in out
    d = json.loads((probes / "q8.runs.json").read_text(encoding="utf-8"))
    assert d["hkey"] == history_key(built[0]) != history_key(rt.cfg)
    # the active prompt's text is what ran (no prompt fields in the probe)
    assert len(d["evals"]) == 1 and d["evals"][0]["runs"] == 1


def test_model_probe_missing_tag_fails_fast(menv, capsys):
    rt, probes, built, listed = menv
    listed[0] = False
    (probes / "q8.yaml").write_text(yaml.safe_dump({"model": "q8"}), encoding="utf-8")
    assert _cli(rt, "eval", "--probe", "q8") == 2
    assert "pull it first" in capsys.readouterr().err and not (probes / "q8.runs.json").exists()


@pytest.mark.parametrize("bad", ["", "a b", "x;rm -rf", "q" * 81, 7])
def test_model_probe_rejects_bad_tags(menv, bad, capsys):
    rt, probes, built, _ = menv
    (probes / "bad.yaml").write_text(yaml.safe_dump({"model": bad}), encoding="utf-8")
    assert _cli(rt, "eval", "--probe", "bad") == 2 and not built


def test_model_probe_cannot_be_seeded(menv, capsys):
    rt, probes, built, _ = menv
    (probes / "q8s.yaml").write_text(yaml.safe_dump({"system_prompt": "x", "model": "q8"}), encoding="utf-8")
    assert _cli(rt, "seed-candidate", "--probe", "q8s") != 0
    cap = capsys.readouterr()
    assert "cannot be seeded" in cap.err + cap.out
    assert not (Path(rt.paths["root"]) / "cycle-checkpoint.json").exists()


def test_v284_d2_reverted_and_testbed_on_q8():
    import isa_core.agent as agent
    from isa_core.config import load_config
    assert not hasattr(agent, "held_schema") and not hasattr(agent, "held_pattern")
    assert "pattern" not in agent.FINAL_SCHEMA["properties"]["final_answer"]
    assert load_config("windows-testbed")["backend"]["model"] == "qwen2.5-coder:14b-instruct-q4_K_M"   # 2.8.11 (7B 11-09; 3b-instruct-q8_0 in 2.8.4)
    assert load_config("android")["backend"]["model"] == "qwen2.5-coder-3b-instruct-q4_k_m"   # phone unchanged
