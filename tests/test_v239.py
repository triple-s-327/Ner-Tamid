"""v2.3.9: hygiene never removes the active prompt's own lines from a candidate."""
from __future__ import annotations

import json

from isa_core.loop import clean_prompt_text, duplicate_of, line_keys, propose
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v234 import V27_TG


class _Refiner:
    """Returns the current prompt plus one new rule."""
    def __init__(self, extra="- Read the printed output before answering."):
        self.extra = extra

    def chat(self, messages, **kw):
        user = messages[-1]["content"]
        sp = user.split("## Current system_prompt\n")[1].split("\n\n## Current tool_guidance")[0]
        tg = user.split("## Current tool_guidance\n")[1].split("\n\n## ")[0]
        return json.dumps({"analysis": "a", "changes": [], "system_prompt": sp + "\n" + self.extra,
                           "tool_guidance": tg})


def test_candidate_keeps_active_unknown_tool_line(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    cur = {"system_prompt": "You are an agent.\n- Define functions and use them correctly.", "tool_guidance": V27_TG}
    train = rt.evaluator.evaluate(cur, "train")
    cand, why = propose(_Refiner(), rt.meta_store.load(), cur, train)
    assert why == "ok"
    assert "define_function:" in cand["tool_guidance"]           # kept: it is the active prompt's own line
    assert cand["system_prompt"].endswith("- Read the printed output before answering.")


def test_new_unknown_tool_line_still_removed(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    cur = {"system_prompt": "You are an agent.", "tool_guidance": "run_python: print() values."}
    train = rt.evaluator.evaluate(cur, "train")
    stripped = []
    cand, why = propose(_Refiner("magic_tool: call it for answers."), rt.meta_store.load(), cur, train,
                        stripped=stripped)
    assert cand is None and why.startswith("refiner returned the prompt unchanged")
    assert stripped == ["magic_tool: call it for answers."]


def test_keep_only_protects_listed_lines():
    txt = "define_function: x.\nother_tool: y."
    out, n, _ = clean_prompt_text(txt, keep=line_keys("define_function: x."))
    assert out == "define_function: x." and n == 1


def test_duplicate_check_does_not_apply_hygiene(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    st = rt.task_store
    base = st.load()
    v30x = st.save_candidate({"system_prompt": base["system_prompt"] + "\nX.", "tool_guidance": "run_python: p."},
                             parent=1)
    st.reject(v30x, "regression")
    v27x = {"system_prompt": base["system_prompt"] + "\nX.",
            "tool_guidance": "run_python: p.\ndefine_function: d."}
    assert duplicate_of(st, v27x) is None                        # was "identical to v30x" in 2.3.4–2.3.8
    assert duplicate_of(st, {"system_prompt": base["system_prompt"] + "\n X. ",
                             "tool_guidance": "run_python:  p."})[0] == v30x
