"""v2.3.16: refiner focus on the lowest-pass-rate tasks (loop.refine_focus; the owner chose option B)."""
from __future__ import annotations

import json

from isa_core.config import load_config
from isa_core.loop import (focus_note, focus_tasks, history_key, propose, summarize_for_refiner)
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v234 import V27_TG

HIST = {"runs": 120, "passes": {"collatz27": 0, "count_txt": 86, "palindromes": 87,
                                 "fib20": 102, "gcd": 114, "hello_file": 120}}
CUR = {"system_prompt": "You are an agent.\n- Report values exactly as printed.", "tool_guidance": V27_TG}


def test_focus_tasks_picks_low_base_only():
    assert focus_tasks(HIST, 1) == [("collatz27", 0, 120)]
    assert focus_tasks(HIST, 3) == [("collatz27", 0, 120)]            # others are >= 0.5
    assert [t for t, *_ in focus_tasks(HIST, 3, max_rate=0.8)] == ["collatz27", "count_txt", "palindromes"]
    assert focus_tasks(HIST, 0) == []
    assert focus_tasks({"runs": 0, "passes": {}}, 1) == []
    assert focus_tasks({}, 1) == []


def test_focus_note_has_counts_not_answers():
    note = focus_note([("collatz27", 0, 120)])
    assert "collatz27 (0/120 runs passed)" in note and "collatz27 failure" in note
    assert focus_note([]) == ""


def _train(cfg):
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))
    return rt, rt.evaluator.evaluate(CUR, "train")


def test_summary_shows_only_focus_failures(cfg, no_manifest):
    _rt, res = _train(cfg)
    failed = [t.id for t in res.tasks if not t.passed]
    assert len(failed) >= 2, failed            # the sim agent fails several tasks without SKILL
    target = failed[-1]
    s = summarize_for_refiner(res, focus=[target])
    assert f"### Failure: {target}" in s
    assert all(f"### Failure: {t}" not in s for t in failed if t != target)
    # focus task passed this run -> fall back to the usual failures
    passed = [t.id for t in res.tasks if t.passed]
    if passed:
        s2 = summarize_for_refiner(res, focus=[passed[0]])
        assert f"### Failure: {failed[0]}" in s2
    assert summarize_for_refiner(res) == summarize_for_refiner(res, focus=[])


class _Rec:
    def __init__(self, sp):
        self.sp, self.user = sp, ""

    def chat(self, messages, **kw):
        self.user = messages[-1]["content"]
        return json.dumps({"analysis": "a", "changes": [], "system_prompt": self.sp, "tool_guidance": V27_TG})


def test_propose_adds_focus_section(cfg, no_manifest):
    _rt, res = _train(cfg)
    be = _Rec(CUR["system_prompt"] + "\n- Check the loop stops at the right step.")
    cand, why = propose(be, {"instructions": "You improve the system prompt."}, CUR, res,
                        add_only=1, focus=[("collatz27", 0, 120)])
    assert why == "ok" and cand["system_prompt"].endswith("- Check the loop stops at the right step.")
    assert "## Focus" in be.user and "collatz27 (0/120 runs passed)" in be.user
    be2 = _Rec(CUR["system_prompt"])
    propose(be2, {"instructions": "You improve the system prompt."}, CUR, res, add_only=1)
    assert "## Focus" not in be2.user                                  # off by default


def test_copied_focus_note_is_not_a_rule(cfg, no_manifest):
    _rt, res = _train(cfg)
    focus = [("collatz27", 0, 120)]
    be = _Rec(CUR["system_prompt"] + "\n" + focus_note(focus))
    cand, why = propose(be, {"instructions": "You improve the system prompt."}, CUR, res,
                        add_only=1, focus=focus)
    assert cand is None and why.startswith("refiner returned the prompt unchanged")


def test_config_defaults():
    assert load_config("android")["loop"]["refine_focus"] == 1             # 3B regime (phone)
    assert load_config("android")["loop"]["refine_add_only"] == 1          # deep merge kept 2.3.10 key
    assert load_config("windows-testbed")["loop"]["refine_focus"] == 0     # v2.6.0: 7B rewrite regime
    assert load_config("linux")["loop"]["refine_focus"] == 0
    assert load_config("linux")["loop"]["refine_focus_max_rate"] == 0.5


class _Recorder(SimModel):
    def __init__(self):
        super().__init__(always_skill=False)
        self.users = []

    def chat(self, messages, **kw):
        if "You improve the system prompt" in messages[0]["content"]:
            self.users.append(messages[-1]["content"])
        return super().chat(messages, **kw)


def test_loop_passes_focus_from_pooled_history(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["loop"]["refine_focus"] = 1
    cfg["phase2"]["enabled"] = False
    be = _Recorder()
    rt = build_runtime(cfg, backend=be)
    active = rt.task_store.active_version
    res = rt.evaluator.evaluate(rt.task_store.load(), "train")
    ids = [t.id for t in res.tasks]
    passes = {t: 40 for t in ids}
    passes[ids[0]] = 0                                              # one task never passes
    rt.task_store.add_runs(active, "train", passes, 40, history_key(cfg))
    rt.engine(echo=lambda *_: None).run(1)
    assert be.users and "## Focus" in be.users[0]
    import re
    m = re.search(rf"{ids[0]} \((\d+)/(\d+) runs passed\)", be.users[0])
    assert m and int(m.group(2)) >= 40 and int(m.group(1)) / int(m.group(2)) < 0.5   # pooled incl. baseline runs


def test_loop_no_focus_when_off(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["phase2"]["enabled"] = False
    be = _Recorder()
    rt = build_runtime(cfg, backend=be)
    rt.engine(echo=lambda *_: None).run(1)
    assert be.users and "## Focus" not in be.users[0]


def test_meta_produced_uses_focus(cfg, no_manifest, monkeypatch):
    import isa_core.meta as meta
    seen = {}

    def fake_propose(*a, **kw):
        seen.update(kw)
        return None, "x"
    monkeypatch.setattr(meta, "propose", fake_propose)
    cfg["loop"]["refine_focus"] = 1
    rt = build_runtime(cfg, backend=SimModel())
    mo = meta.MetaOptimizer(cfg, rt.backend if hasattr(rt, "backend") else SimModel(), rt.evaluator,
                            rt.task_store, rt.meta_store)
    _res = rt.evaluator.evaluate(rt.task_store.load(), "train")
    mo._produced(rt.meta_store.load(), _res, HIST)
    assert seen.get("focus") == [("collatz27", 0, 120)]
    mo._produced(rt.meta_store.load(), _res)
    assert seen.get("focus") == []
