"""v2.8.2: a repeat of a successful call, and the last step, require a final answer (constrained reply)."""
import json
import pytest
from isa_core.agent import Agent, AGENT_SCHEMA, FINAL_SCHEMA
from isa_core.tools import ToolRegistry
from tests.test_v22 import Scripted, act, final


class Schemas(Scripted):
    def __init__(self, replies):
        super().__init__(replies)
        self.schemas = []

    def chat(self, messages, **kw):
        self.schemas.append(kw.get("schema"))
        return super().chat(messages, **kw)


def test_repeat_of_a_success_requires_the_final_answer(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    call = act("run_python", {"code": "print(33)"})
    be = Schemas([call, call, call, final("33")])        # the third `call` is what a stuck model would send
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=8).run("t")
    # step 2 repeats -> step 3 is constrained; Scripted still answers `call` there, which a real server cannot
    # produce under FINAL_SCHEMA; the agent treats it as one more repeat and gives the plain note (streak 2 -> stuck).
    assert be.schemas[0] is AGENT_SCHEMA and be.schemas[1] is AGENT_SCHEMA and be.schemas[2] is FINAL_SCHEMA
    note = be.seen[2][-1]["content"]
    assert "succeeded" in note and "33" in note and '"final_answer"' in note
    assert res.forced_finals == 1 and res.repeat_calls >= 1
    assert any("final answer required (repeat of a successful call)" in t for t in res.trace)


def test_constrained_reply_ends_the_run_with_the_printed_value(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    call = act("run_python", {"code": "print(33)"})
    be = Schemas([call, call, final("33")])
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=8).run("t")
    assert res.success and res.final_answer == "33" and res.steps == 3
    assert res.tools_used == ["run_python"] and res.forced_finals == 1 and res.error is None


def test_repeat_of_a_failure_keeps_the_old_guard(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    call = act("run_python", {"code": "1/0"})
    be = Schemas([call])
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=10).run("t")
    assert not res.success and res.error.startswith("stuck") and res.steps == 3
    assert all(s is AGENT_SCHEMA for s in be.schemas) and res.forced_finals == 0
    assert "will not change" in be.seen[2][-1]["content"]


def test_last_step_requires_the_final_answer(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "subprocess", "timeout_s": 20})
    be = Schemas([act("run_python", {"code": "print(1)"}), act("run_python", {"code": "print(2)"}), final("2")])
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=3).run("t")
    assert res.success and res.final_answer == "2" and res.steps == 3 and res.forced_finals == 1
    assert be.schemas == [AGENT_SCHEMA, AGENT_SCHEMA, FINAL_SCHEMA]
    assert "last step" in be.seen[2][-1]["content"]
    assert any("final answer required (last step)" in t for t in res.trace)


def test_single_step_run_is_not_constrained(tmp_path):
    reg = ToolRegistry(tmp_path, {"python": "off"})
    be = Schemas([final("x")])
    res = Agent(be, reg, {"system_prompt": "x"}, max_steps=1).run("t")
    assert res.success and res.forced_finals == 0 and be.schemas == [AGENT_SCHEMA]


def test_final_schema_shape():
    assert FINAL_SCHEMA["properties"]["action"]["enum"] == [""]
    assert FINAL_SCHEMA["properties"]["final_answer"]["minLength"] == 1
    assert FINAL_SCHEMA["required"] == AGENT_SCHEMA["required"]
    json.dumps(FINAL_SCHEMA)


def test_history_key_changes_with_agent(tmp_path):
    from isa_core.loop import BEHAVIOR_FILES
    assert "agent.py" in BEHAVIOR_FILES
