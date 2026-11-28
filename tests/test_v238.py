"""v2.3.8: refiner retries inside a cycle (escalating temperature, already-tried rules)."""
from __future__ import annotations

import json

from isa_core.loop import load_status, retry_feedback, tried_lines
from isa_core.runtime import build_runtime

from conftest import SimModel


def _cur(user):
    sp = user.split("## Current system_prompt\n")[1].split("\n\n## Current tool_guidance")[0]
    tg = user.split("## Current tool_guidance\n")[1].split("\n\n## ")[0]   # v2.6.0: a tools section may follow
    return sp, tg


class Cold(SimModel):
    """Refiner repeats the current prompt at the default temperature; proposes SKILL when warmer."""
    def __init__(self):
        super().__init__(always_skill=False)
        self.temps, self.users = [], []

    def chat(self, messages, **kw):
        if "You improve the system prompt" in messages[0]["content"]:
            t = kw.get("temperature")
            self.temps.append(t)
            self.users.append(messages[-1]["content"])
            sp, tg = _cur(messages[-1]["content"])
            if t is not None and t >= 0.7:
                sp += "\nSKILL: check each printed value before answering."
            return json.dumps({"analysis": "a", "changes": [], "system_prompt": sp, "tool_guidance": tg})
        return super().chat(messages, **kw)


def test_retry_with_warmer_refiner_finds_candidate(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["phase2"]["enabled"] = False
    be = Cold()
    rt = build_runtime(cfg, backend=be)
    out = rt.engine(echo=lambda *_: None).run(1)
    ev = load_status(rt.paths["root"])["refiner_events"]
    assert be.temps == [None, 0.7]
    assert ev[-1]["attempts"] == 2 and ev[-1]["outcome"] == "promoted"
    assert out["active_version"] == 2
    assert "Propose a different change" in be.users[1]


def test_retries_are_capped_and_reported(cfg, no_manifest):
    class Frozen(Cold):
        def chat(self, messages, **kw):
            if "You improve the system prompt" in messages[0]["content"]:
                kw = {**kw, "temperature": None}   # never warms up
            return super().chat(messages, **kw)
    cfg["loop"]["patience"] = 1
    cfg["phase2"]["enabled"] = False
    be = Frozen()
    rt = build_runtime(cfg, backend=be)
    rt.engine(echo=lambda *_: None).run(1)
    ev = load_status(rt.paths["root"])["refiner_events"]
    assert len(be.temps) == 3 and ev[-1]["attempts"] == 3
    assert ev[-1]["outcome"] == "no_candidate" and "[3 refiner attempts]" in ev[-1]["reason"]


def test_no_retry_when_disabled(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["loop"]["refine_retries"] = 0
    cfg["phase2"]["enabled"] = False
    be = Cold()
    rt = build_runtime(cfg, backend=be)
    rt.engine(echo=lambda *_: None).run(1)
    assert be.temps == [None]


def test_tried_lines_lists_rejected_additions_only(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    st = rt.task_store
    cur = st.load()
    a = st.save_candidate({"system_prompt": cur["system_prompt"] + "\nRule A: verify outputs.",
                           "tool_guidance": cur.get("tool_guidance", "")}, parent=1)
    st.reject(a, "task regression: gcd 0/2 vs 4/4")
    b = st.save_candidate({"system_prompt": cur["system_prompt"] + "\nRule B: be brief.",
                           "tool_guidance": cur.get("tool_guidance", "")}, parent=1)
    st.reject(b, "adopt-clean refused: task regression")      # human override, not a refiner idea
    c = st.save_candidate({"system_prompt": cur["system_prompt"] + "\nRule A: verify outputs.\nRule C: x.",
                           "tool_guidance": cur.get("tool_guidance", "")}, parent=1)
    st.reject(c, "insufficient gain")
    got = tried_lines(st, cur)
    assert got == ["Rule A: verify outputs.", "Rule C: x."]
    fb = retry_feedback("candidate identical to v3 (rejected); not re-evaluated", got)
    assert fb.count("Propose a different change") == 1 and "- Rule C: x." in fb
