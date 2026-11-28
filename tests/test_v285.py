"""v2.8.5: target_score on the pooled history, key-scoped duplicates, truncated refiner replies retried,
token counts in refiner_call."""
from __future__ import annotations

import json

from isa_core.evaluator import load_suite
from isa_core.loop import (TRUNCATED, TRUNCATED_NOTE, duplicate_of, load_status, pooled_pass_rate, propose,
                           refiner_feedback, retry_feedback, target_reached)
from isa_core.runtime import build_runtime

from conftest import SimModel

IDS = [t["id"] for t in load_suite("train")]


def _hist(runs, fails=0):
    passes = {i: runs for i in IDS}
    passes[IDS[0]] = runs - fails
    return {"code": "k", "runs": runs, "passes": passes}


def test_pooled_pass_rate_counts_every_suite_task():
    assert pooled_pass_rate(None) == (0.0, 0) and pooled_pass_rate({"runs": 0, "passes": {}}) == (0.0, 0)
    rate, runs = pooled_pass_rate(_hist(20, fails=6))
    assert runs == 20 and abs(rate - (20 * len(IDS) - 6) / (20 * len(IDS))) < 1e-12
    h = _hist(10)
    del h["passes"][IDS[1]]                      # a task with no recorded pass counts as 0 passes, not as absent
    assert abs(pooled_pass_rate(h)[0] - (len(IDS) - 1) / len(IDS)) < 1e-12


def test_target_needs_min_history_and_the_pooled_rate():
    assert target_reached(_hist(16), 1.0, 16)
    assert not target_reached(_hist(15), 1.0, 16)            # too few runs: a lucky short history cannot stop the loop
    assert not target_reached(_hist(16, fails=1), 1.0, 16)   # 239/240 is not 1.0
    assert target_reached(_hist(16, fails=1), 0.97, 16)
    assert not target_reached(_hist(16, fails=14), 0.97, 16)  # suite v5 (29 tasks): 450/464 = 0.9698 (v4: 341/352; v3: 232/240)
    assert not target_reached({"runs": 0, "passes": {}}, 0.0, 0)


def test_loop_stops_on_pooled_target_not_on_one_rescore(cfg, no_manifest):
    cfg["phase2"]["enabled"] = False
    cfg["loop"]["target_score"] = 1.0
    lines = []
    rt = build_runtime(cfg, backend=SimModel(always_skill=True))
    out = rt.engine(echo=lines.append).run(10)
    assert any("target 1.0 reached (pooled pass rate 1.000 over" in x for x in lines)
    assert out["cycles"] < 1 + cfg["loop"]["patience"]


def test_loop_does_not_stop_on_target_below_the_pooled_rate(cfg, no_manifest):
    cfg["phase2"]["enabled"] = False
    cfg["loop"]["target_score"] = 1.0
    lines = []
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))   # the refiner never lifts the pass rate
    out = rt.engine(echo=lines.append).run(10)
    assert not any("target" in x and "reached" in x for x in lines)
    assert out["cycles"] == cfg["loop"]["patience"] and any("no promotion in" in x for x in lines)


def test_duplicate_is_scoped_to_the_history_key(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    st = rt.task_store
    f = {"system_prompt": "rule A\nrule B", "tool_guidance": "x"}
    v = st.save_candidate(dict(f), parent=st.active_version)
    st.add_runs(v, "train", {i: 2 for i in IDS}, 2, "key-old")
    st.reject(v, "insufficient gain")
    assert duplicate_of(st, f) == (v, "rejected")                    # no key given: as before
    assert duplicate_of(st, f, code="key-old") == (v, "rejected")
    assert duplicate_of(st, f, code="key-new") is None               # judged under another key: evaluate it here
    cur = st.load()
    act = {"system_prompt": cur["system_prompt"], "tool_guidance": cur["tool_guidance"]}
    assert duplicate_of(st, act, code="key-new")[1] == "active"      # the active prompt is a duplicate under any key
    v2 = st.save_candidate({"system_prompt": "rule C", "tool_guidance": "x"}, parent=st.active_version)
    assert duplicate_of(st, {"system_prompt": "rule C", "tool_guidance": "x"}, code="key-new") == (v2, "candidate")


class CutOff(SimModel):
    """First refiner reply is cut off at the length limit; the retry is complete."""
    def __init__(self, always_cut=False):
        super().__init__(always_skill=True)
        self.always_cut, self.users, self.last_finish, self.last_usage = always_cut, [], None, None

    def chat(self, messages, **kw):
        if "You improve the system prompt" in messages[0]["content"]:
            self.users.append(messages[-1]["content"])
            if self.always_cut or len(self.users) == 1:
                self.last_finish, self.last_usage = "length", {"prompt_tokens": 5000, "completion_tokens": 2048}
                return '{ "analysis": "The agent is failing because ' + "x" * 300
            self.last_finish, self.last_usage = "stop", {"prompt_tokens": 5100, "completion_tokens": 900}
        return super().chat(messages, **kw)


def test_truncated_reply_is_named_and_gets_its_own_feedback(cfg, no_manifest):
    be = CutOff(always_cut=True)
    rt = build_runtime(cfg, backend=be)
    base = rt.evaluator.evaluate(rt.task_store.load(), "train")
    cand, why = propose(be, rt.meta_store.load(), rt.task_store.load(), base)
    assert cand is None and why.startswith(TRUNCATED) and "finish=length" in why
    assert refiner_feedback({"outcome": "no_candidate", "reason": why}) == TRUNCATED_NOTE
    fb = retry_feedback(why, ["- some tried rule"])
    assert fb == TRUNCATED_NOTE and "tried rule" not in fb     # no banned-rule list: the proposal is unknown
    be.last_finish = "stop"                                     # garbage that was not cut off keeps the old reason
    class Garbage(SimModel):
        last_finish = "stop"
    _c, why2 = propose(Garbage(refine_mode="garbage"), rt.meta_store.load(), rt.task_store.load(), base)
    assert why2.startswith("refiner reply was not JSON")


def test_truncated_reply_is_retried_in_the_same_cycle(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["phase2"]["enabled"] = False
    be = CutOff()
    rt = build_runtime(cfg, backend=be)
    rt.engine(echo=lambda *_: None).run(1)
    ev = load_status(rt.paths["root"])["refiner_events"]
    assert len(be.users) == 2 and ev[-1]["attempts"] == 2 and ev[-1]["outcome"] in ("promoted", "rejected")
    assert "cut off at the length limit" in be.users[1]
    calls = [json.loads(x) for x in open(rt.logger.path, encoding="utf-8") if '"refiner_call"' in x]
    assert [c["finish"] for c in calls] == ["length", "stop"]
    assert [(c["prompt_tokens"], c["completion_tokens"]) for c in calls] == [(5000, 2048), (5100, 900)]


def test_truncation_retries_are_capped(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["phase2"]["enabled"] = False
    be = CutOff(always_cut=True)
    rt = build_runtime(cfg, backend=be)
    rt.engine(echo=lambda *_: None).run(1)
    ev = load_status(rt.paths["root"])["refiner_events"]
    assert len(be.users) == 3 and ev[-1]["outcome"] == "no_candidate" and TRUNCATED in ev[-1]["reason"]


def test_refiner_call_without_usage_logs_minus_one(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["phase2"]["enabled"] = False
    rt = build_runtime(cfg, backend=SimModel(always_skill=True))
    rt.engine(echo=lambda *_: None).run(1)
    calls = [json.loads(x) for x in open(rt.logger.path, encoding="utf-8") if '"refiner_call"' in x]
    assert calls and all(c["prompt_tokens"] == -1 and c["completion_tokens"] == -1 for c in calls)
