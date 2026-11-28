"""v2.2: tool failures, repeated-call guard, full traces, refiner redaction, prompt hygiene."""

from __future__ import annotations

import json

import pytest

from isa_core.agent import Agent, RunResult
from isa_core.backends.base import Backend
from isa_core.evaluator import SuiteResult, TaskScore, check_details, combine, load_suite
from isa_core.loop import answer_literals, clean_prompt_text, propose, summarize_for_refiner
from isa_core.tools import ToolRegistry


class Scripted(Backend):
    """Replies with a fixed list of JSON objects (last one repeats)."""
    name = "scripted"

    def __init__(self, replies):
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.calls = 0
        self.seen = []

    def chat(self, messages, **kw):
        self.seen.append([dict(m) for m in messages])
        r = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return r

    def health(self):
        return "ok"


def act(name, inp):
    return {"think": "t", "action": name, "action_input": inp, "final_answer": ""}


def final(ans):
    return {"think": "t", "action": "", "action_input": {}, "final_answer": ans}


# -- E: a crash in run_python is a failure, not a success ------------------------
@pytest.mark.parametrize("mode", ["subprocess", "inprocess"])
def test_python_exception_is_failure(mode, tmp_path):
    reg = ToolRegistry(tmp_path, {"python": mode, "timeout_s": 20})
    r = reg.execute("run_python", {"code": "print('x')\nlist_files()"})
    assert not r.success and "NameError" in r.output
    ok = reg.execute("run_python", {"code": "print(6*7)"})
    assert ok.success and "42" in ok.output


def test_python_timeout_is_failure(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 1})
    r = reg.execute("run_python", {"code": "while True: pass"})
    assert not r.success and "TIMEOUT" in r.output


def test_shell_nonzero_exit_is_failure(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "off", "shell": True, "timeout_s": 10})
    assert not reg.execute("run_shell", {"command": "exit 3"}).success
    assert reg.execute("run_shell", {"command": "echo hi"}).success


def test_agent_sees_error_observation(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    be = Scripted([act("run_python", {"code": "1/0"}), final("done")])
    res = Agent(be, reg, {"system_prompt": "x"}).run("t")
    assert "(error)" in be.seen[1][-1]["content"] and "ZeroDivisionError" in res.last_observation
    assert any("FAIL" in line for line in res.trace)


# -- A: repeated-call guard -------------------------------------------------------
def test_repeat_call_not_rerun(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    call = act("run_python", {"code": "print(10946)"})
    be = Scripted([call, call, final("6765")])
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=6).run("t")
    assert res.tools_used == ["run_python"]          # executed once only
    assert res.repeat_calls == 1 and res.success
    assert "will not change" in be.seen[2][-1]["content"]
    assert "10946" in be.seen[2][-1]["content"]      # previous observation repeated back
    assert sum("REPEAT" in line for line in res.trace) == 1


def test_stuck_agent_stops_after_two_repeats(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    call = act("run_python", {"code": "print(10946)"})
    be = Scripted([call])                            # repeats forever
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=10).run("t")
    assert not res.success and res.steps == 3 and res.error.startswith("stuck")
    assert res.tools_used == ["run_python"]


def test_run_python_can_import_workspace_module(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    assert reg.execute("write_file", {"path": "mymod.py", "content": "def f():\n    return 21\n"}).success
    r = reg.execute("run_python", {"code": "from mymod import f\nprint(f())"})
    assert r.success and r.output == "21"


def test_changed_input_is_rerun(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    be = Scripted([act("run_python", {"code": "print(1)"}), act("run_python", {"code": "print(2)"}),
                   act("run_python", {"code": "print(1)"}), final("1")])
    res = Agent(be, reg, {"system_prompt": "x"}).run("t")
    assert res.tools_used == ["run_python"] * 3 and res.repeat_calls == 0


# -- B: full traces -----------------------------------------------------------------
def test_trace_keeps_long_code_with_marker(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    code = "x = 0\n" + "x += 1\n" * 100 + "print(x)"          # ~830 chars as JSON: fully shown
    long_code = code + "\n#" + "y" * 2000                      # > 1200: clipped with marker
    be = Scripted([act("run_python", {"code": code}), act("run_python", {"code": long_code}),
                   final("100")])
    res = Agent(be, reg, {"system_prompt": "x"}).run("t")
    t = "\n".join(res.trace)
    assert "print(x)" in t and "chars)" in t and res.last_observation == "100"


def test_trace_text_keeps_tail():
    r = RunResult(task="t", trace=[f"[{i}] " + "z" * 300 for i in range(30)] + ["[31] final: 42"])
    out = r.trace_text(2000)
    assert len(out) < 2100 and out.endswith("final: 42") and "omitted" in out


# -- C: refiner never sees expected answers ---------------------------------------------
def _ts(tid, passed, notes, public, answer="11", last="111"):
    return TaskScore(tid, 0.5, None, 0.5, passed, 3, notes=notes, trace="[1] run_python(...)",
                     n_checks=2, public_notes=public, answer=answer, last_output=last)


def test_check_details_public_notes_hide_values(tmp_path):
    for task in load_suite("train"):
        run = RunResult(task=task["prompt"], final_answer="wrong", success=True, steps=1)
        _, _, notes, public = check_details(task, run, tmp_path)
        for lit in answer_literals("train"):
            assert all(lit not in n for n in public), (task["id"], public)
    collatz = next(t for t in load_suite("train") if t["id"] == "ar_collatz2")
    _, _, notes, _ = check_details(collatz, RunResult(task="", final_answer="steps=12 max=9232", steps=1), tmp_path)
    assert any("120" in n for n in notes)     # humans still get the full note


def test_summary_redacted_and_shows_answer_vs_output():
    res = SuiteResult("train", 0.5, [_ts("collatz27", False, ["answer does not match /\\b111\\b/"],
                                         ["final answer is wrong or not in the requested form"])])
    s = summarize_for_refiner(res)
    assert "\\b111\\b" not in s and "requested form" in s
    assert "Last tool output: 111" in s and "Final answer: 11" in s


def test_combine_merges_public_notes():
    a = _ts("x", False, ["answer lacks '6765'"], ["final answer is wrong or incomplete"])
    b = _ts("x", True, [], [])
    c = combine([SuiteResult("s", 0.5, [a], unit=0.1), SuiteResult("s", 1.0, [b], unit=0.1)])
    t = c.tasks[0]
    assert "final answer is wrong or incomplete" in t.public_notes and "passed 1/2 runs" in t.public_notes
    assert t.answer == "11" and t.last_output == "111"


# -- D: prompt hygiene -----------------------------------------------------------------------
def test_clean_prompt_text():
    text = ("- run_python: print() every value.\n- run_python:  print() every value.\n\n\n"
            "Add `list_files` to the tool guidance.\n- Remove the second rule from the system prompt\n"
            "- Add a print() call before answering.")
    out, notes, dups = clean_prompt_text(text)
    assert (notes, dups) == (2, 1)
    assert out == "- run_python: print() every value.\n\n- Add a print() call before answering."


class Refiner(Backend):
    name = "refiner"

    def __init__(self, obj):
        self.obj = obj

    def chat(self, messages, **kw):
        self.user = messages[-1]["content"]
        return json.dumps(self.obj)

    def health(self):
        return "ok"


CUR = {"system_prompt": "Be exact.", "tool_guidance": "- run_python: print()."}
TRAIN = SuiteResult("train", 0.5, [_ts("collatz27", False, ["answer does not match /\\b111\\b/"],
                                       ["final answer is wrong or not in the requested form"])])


def _reply(sp, tg):
    return {"analysis": "a", "changes": [], "system_prompt": sp, "tool_guidance": tg}


def test_propose_rejects_change_that_is_only_junk():
    be = Refiner(_reply("Be exact.\nBe exact.\nAdd X to the tool guidance.", "- run_python: print()."))
    cand, why = propose(be, {"instructions": "m"}, CUR, TRAIN)
    assert cand is None and "unchanged" in why and "after removing" in why
    assert "\\b111\\b" not in be.user


def test_propose_rejects_hardcoded_answer():
    be = Refiner(_reply("Be exact. The Collatz count for 391 is 120.", "- run_python: print()."))
    cand, why = propose(be, {"instructions": "m"}, CUR, TRAIN)
    assert cand is None and "hard-coded" in why


def test_propose_accepts_and_cleans():
    be = Refiner(_reply("Be exact.\nCopy numbers exactly as printed.\nCopy numbers exactly as printed.",
                        "- run_python: print()."))
    cand, why = propose(be, {"instructions": "m"}, CUR, TRAIN)
    assert why == "ok" and cand["system_prompt"] == "Be exact.\nCopy numbers exactly as printed."
    assert json.loads(cand["_notes"])["cleaned"] == {"edit_notes": 0, "duplicates": 1}


def test_answer_literals_skip_values_given_in_task_text():
    lits = answer_literals("train")
    assert "113" in lits and "120" in lits and "87" in lits
    assert "banana" not in lits          # given in the task text (rb_longest)
    assert "alpha" not in lits           # named in rb_letters, no other task answers it


# -- adopt-seed ----------------------------------------------------------------------------
def test_adopt_seed(tmp_path, capsys):
    from isa_core.cli import main
    from isa_core.config import load_config, state_paths
    from isa_core.prompts import PromptStore
    state = str(tmp_path / "st")
    cfg = load_config("linux", None, state)
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    v = store.save_candidate({"system_prompt": "junk", "tool_guidance": ""}, parent=1)
    store.promote(v)
    assert main(["--platform", "linux", "--state", state, "adopt-seed"]) == 0
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    assert store.active_version == 3 and store.load()["system_prompt"] == store.load(1)["system_prompt"]
    assert main(["--platform", "linux", "--state", state, "adopt-seed"]) == 0
    assert "nothing to do" in capsys.readouterr().out
    assert main(["--platform", "linux", "--state", state, "adopt-seed", "--kind", "meta"]) == 0


# -- reset-status -------------------------------------------------------------------------
def test_reset_status_archives_and_zeroes(tmp_path, capsys):
    from isa_core.cli import main
    from isa_core.config import load_config, state_paths
    from isa_core.loop import load_status, save_status
    state = str(tmp_path / "st")
    root = state_paths(load_config("linux", None, state))["root"]
    old = load_status(root)
    old.update(clean_cycles=9, rollback_drill_passed=True, phase2_unlocked=True, promotions=1)
    save_status(root, old)
    assert main(["--platform", "linux", "--state", state, "reset-status", "--reason", "v2.2"]) == 0
    st = load_status(root)
    assert st["clean_cycles"] == 0 and not st["rollback_drill_passed"] and not st["phase2_unlocked"]
    assert st["reset_reason"] == "v2.2" and st["code_version"]
    arch = list(root.glob("status-*.json"))
    assert len(arch) == 1 and json.loads(arch[0].read_text())["clean_cycles"] == 9
    assert "clean_cycles=9" in capsys.readouterr().out
