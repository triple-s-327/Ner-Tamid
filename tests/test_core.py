"""Unit tests: config, JSON parsing, tools, sandbox, prompt store, agent, evaluator."""

from __future__ import annotations

import json

import pytest

from isa_core.agent import Agent
from isa_core.config import load_config, deep_merge
from isa_core.evaluator import Evaluator, load_suite
from isa_core.jsonutil import JSONExtractError, extract_json
from isa_core.prompts import PromptStore
from isa_core.tools import ToolRegistry
from isa_core.tools.sandbox import run_inprocess

from conftest import SimModel


# -- config ------------------------------------------------------------------
@pytest.mark.parametrize("plat", ["windows-testbed", "windows-p4200", "android", "odroid-m1s", "odroid-m2", "linux"])
def test_every_platform_config_loads(plat, tmp_path):
    c = load_config(plat, state_dir=str(tmp_path))
    assert c["platform"] == plat and c["backend"]["type"] in ("openai_compat", "llama_inprocess")


def test_old_bug_model_key_mismatch_is_gone():
    # v1 crashed: InferenceEngine(**config["model"]) with key 'name'. Backends now take their own section.
    from isa_core.backends import make_backend
    b = make_backend(load_config("windows-testbed")["backend"])
    assert b.model.startswith("qwen2.5-coder")


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_bad_platform():
    with pytest.raises(ValueError):
        load_config("macos")


# -- json --------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    '{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! {"a": 1} hope that helps', '```\n{"a": 1}\n```'])
def test_extract_json(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_fails():
    with pytest.raises(JSONExtractError):
        extract_json("no json here")


# -- tools -------------------------------------------------------------------
def test_path_guard_blocks_escape(tmp_path):
    reg = ToolRegistry(tmp_path / "ws", {"python": "off"})
    for bad in ("../x.txt", "/etc/passwd", "..\\..\\x"):
        r = reg.execute("write_file", {"path": bad, "content": "x"})
        if r.success:  # backslash is a literal filename char on POSIX; must still be inside ws
            assert (tmp_path / "ws").resolve() in (tmp_path / "ws" / bad).resolve().parents
        else:
            assert "outside workspace" in r.output
    assert not (tmp_path / "x.txt").exists()


def test_subprocess_python(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    r = reg.execute("run_python", {"code": "print(6*7)"})
    assert r.success and r.output == "42"


def test_unknown_tool_and_bad_input(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "off"})
    assert not reg.execute("nope", {}).success
    assert "Bad input" in reg.execute("read_file", {"wrong": 1}).output
    assert "run_shell" not in reg.names()


def test_sandbox_basics(tmp_path):
    assert run_inprocess("import math\nprint(math.factorial(5))", tmp_path) == "120"
    out = run_inprocess("class A:\n    x = 3\nprint(A().x)", tmp_path)
    assert out == "3"


@pytest.mark.parametrize("code", [
    "import os\nprint(os.getcwd())",
    "import os.path\nprint(os.path)",       # v1 escape: 'os.path' returned the whole os module
    "import pathlib",
    "import subprocess",
    "import sys",
    "__import__('os')",
    "open('../escape.txt', 'w').write('x')",
    "eval('1+1')",
])
def test_sandbox_blocks(code, tmp_path):
    out = run_inprocess(code, tmp_path / "ws")
    assert "[ERROR]" in out, out
    assert not (tmp_path / "escape.txt").exists()


def test_sandbox_open_inside_workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    out = run_inprocess("open('f.txt','w').write('hi')\nprint(open('f.txt').read())", ws)
    assert out == "hi" and (ws / "f.txt").read_text() == "hi"


def test_sandbox_timeout(tmp_path):
    out = run_inprocess("while True:\n    pass", tmp_path, timeout_s=0.5)
    assert "TIMEOUT" in out


def test_inprocess_registry_runs_python(tmp_path):
    # v1 bug: __builtins__.__dict__ raised AttributeError in imported modules, so run_python always failed
    reg = ToolRegistry(tmp_path, {"python": "inprocess"})
    r = reg.execute("run_python", {"code": "print(sum(range(10)))"})
    assert r.success and r.output == "45"


# -- prompt store ------------------------------------------------------------
def test_prompt_store_candidate_never_live_until_promoted(tmp_path):
    s = PromptStore(tmp_path, "task", keep=5)
    assert s.active_version == 1
    v = s.save_candidate({"system_prompt": "x", "tool_guidance": ""}, parent=1)
    assert s.active_version == 1
    s.reject(v, "worse")
    assert s.active_version == 1 and s.history()[-1]["status"] == "rejected"
    v3 = s.save_candidate({"system_prompt": "y", "tool_guidance": ""}, parent=1)
    s.promote(v3, 0.9)
    assert s.active_version == v3 and s.load()["system_prompt"] == "y"
    s.rollback_to(1)
    assert s.active_version == 1


def test_prompt_store_prune_keeps_active_and_parent(tmp_path):
    s = PromptStore(tmp_path, "task", keep=3)
    for i in range(8):
        v = s.save_candidate({"system_prompt": f"p{i}", "tool_guidance": ""}, parent=s.active_version)
        s.promote(v, i / 10)
    files = sorted(p.name for p in (tmp_path / "task").glob("v*.yaml"))
    assert len(files) <= 3
    assert f"v{s.active_version:04d}.yaml" in files
    parent = s.history()[-1]["parent"]
    assert f"v{parent:04d}.yaml" in files


# -- agent + evaluator -------------------------------------------------------
def test_agent_solves_with_real_tools(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess"})
    prompt = {"system_prompt": "SKILL", "tool_guidance": ""}
    res = Agent(SimModel(), reg, prompt).run("Using Python, compute the 20th Fibonacci number")
    assert res.success and res.final_answer == "6765" and res.tools_used == ["run_python"]


def test_agent_recovers_from_bad_json(tmp_path):
    class Flaky(SimModel):
        def chat(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                return "not json"
            return json.dumps({"think": "", "action": "", "action_input": {}, "final_answer": "ok"})
    res = Agent(Flaky(), ToolRegistry(tmp_path, {"python": "off"}), {"system_prompt": ""}).run("t")
    assert res.success and res.parse_failures == 1 and res.steps == 2


def test_suites_load_and_unique():
    assert len(load_suite("train")) >= 5 and len(load_suite("holdout")) >= 4
    assert not {t["id"] for t in load_suite("train")} & {t["id"] for t in load_suite("holdout")}


def test_evaluator_skilled_beats_unskilled(tmp_path):
    reg = ToolRegistry(tmp_path / "s", {"python": "subprocess"})
    ev = Evaluator(SimModel(), reg, tmp_path / "ws", judge_weight=0.3)
    good = ev.evaluate({"system_prompt": "SKILL"}, "train")
    weak = ev.evaluate({"system_prompt": "plain"}, "train")
    assert all(t.passed for t in good.tasks), [(t.id, t.notes) for t in good.tasks]
    assert good.score > weak.score
    # suite v3: the unskilled sim fails filecalc (+1), count (one write per file -> step budget, and -1) and
    # the line-count read-backs; transforms, strings and arith pass either way
    # suite v4 (2.8.7) and v5 (2.9.0): the sim solves the added tasks with or without the skill
    assert weak.passed_ids() == {"tr_total", "tr_max", "tr_count", "st_lengths", "st_vowels3", "ar_digits2", "ar_collatz2",
                                 "tr_unique", "tr_filter", "ls_ext", "ar_fact", "he_lines", "he_verse", "he_find",
                                 "h6_words2", "h6_shared_h", "h6_refs_h", "h6_final_h", "heen6_lord", "en6_distinct2", "en6_long2"}
    assert not (tmp_path / "ws" / "eval").exists() or not any((tmp_path / "ws" / "eval").iterdir())


def test_evaluator_skips_tasks_needing_missing_tools(tmp_path):
    reg = ToolRegistry(tmp_path / "s", {"python": "off"})
    r = Evaluator(SimModel(), reg, tmp_path / "ws", judge_weight=0).evaluate({"system_prompt": "SKILL"}, "train")
    assert {t.id for t in r.tasks} == {"count3", "count4", "count_mixed", "rb_lines5", "ls_ext"}   # ls_ext: suite v4
