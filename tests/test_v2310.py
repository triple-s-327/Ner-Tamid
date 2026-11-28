"""v2.3.10: refiner add-only mode (loop.refine_add_only)."""
from __future__ import annotations

import json

from isa_core.config import load_config
from isa_core.loop import ADD_ONLY_NOTE, propose
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v234 import V27_TG

CUR = {"system_prompt": "You are an agent.\n- Report values exactly as printed.\n- Fix the cause of repeated tool calls.",
       "tool_guidance": V27_TG}


class _Reply:
    """Returns a fixed system_prompt / tool_guidance; records the user message."""
    def __init__(self, sp, tg=None):
        self.sp, self.tg, self.user = sp, tg, ""

    def chat(self, messages, **kw):
        self.user = messages[-1]["content"]
        return json.dumps({"analysis": "a", "changes": [], "system_prompt": self.sp,
                           "tool_guidance": self.tg if self.tg is not None else V27_TG})


def _train(cfg):
    rt = build_runtime(cfg, backend=SimModel())
    return rt, rt.evaluator.evaluate(CUR, "train")


def test_deletion_only_reply_is_unchanged_and_retryable(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply("You are an agent.")                       # deletes two rules, adds nothing
    cand, why = propose(be, rt.meta_store.load(), CUR, train, add_only=1)
    assert cand is None and why.startswith("refiner returned the prompt unchanged")
    assert "## Edit mode" in be.user and ADD_ONLY_NOTE in be.user


def test_deletions_ignored_new_line_appended(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply("You are an agent.\n- Copy the printed number digit by digit into the answer.")
    cand, why = propose(be, rt.meta_store.load(), CUR, train, add_only=1)
    assert why == "ok"
    assert cand["system_prompt"] == CUR["system_prompt"] + "\n- Copy the printed number digit by digit into the answer."
    assert cand["tool_guidance"] == CUR["tool_guidance"]
    assert json.loads(cand["_notes"])["added"] == ["- Copy the printed number digit by digit into the answer."]


def test_at_most_n_lines_added(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply(CUR["system_prompt"] + "\n- Rule A for the agent.\n- Rule B for the agent.",
                V27_TG + "\nrun_python: print the final value.")
    cand, _ = propose(be, rt.meta_store.load(), CUR, train, add_only=1)
    assert cand["system_prompt"].endswith("- Rule A for the agent.")
    assert "Rule B" not in cand["system_prompt"] and cand["tool_guidance"] == V27_TG
    cand2, _ = propose(be, rt.meta_store.load(), CUR, train, add_only=3)
    assert "Rule B" in cand2["system_prompt"] and cand2["tool_guidance"].endswith("run_python: print the final value.")


def test_copied_note_line_is_not_a_new_rule(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply(CUR["system_prompt"] + "\nWrite ONE new rule - a single short line, phrased as a direct instruction")
    cand, why = propose(be, rt.meta_store.load(), CUR, train, add_only=1)
    assert cand is None and why.startswith("refiner returned the prompt unchanged")


def test_tool_guidance_line_used_when_no_sp_line(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply(CUR["system_prompt"], V27_TG + "\nread_file: read a file before answering about it.")
    cand, why = propose(be, rt.meta_store.load(), CUR, train, add_only=1)
    assert why == "ok" and cand["system_prompt"] == CUR["system_prompt"]
    assert cand["tool_guidance"] == V27_TG + "\nread_file: read a file before answering about it."


def test_free_mode_unchanged(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply("You are an agent.\n- New rule here for the agent.")
    cand, why = propose(be, rt.meta_store.load(), CUR, train)
    assert why == "ok" and "Report values exactly" not in cand["system_prompt"]   # deletions allowed (default)
    assert "rewrite the prompt freely" in be.user and "ONE new rule" not in be.user   # v2.6.0: rewrite note


def test_config_defaults():
    assert load_config("android")["loop"]["refine_add_only"] == 1          # 3B refiner stays add-only
    assert load_config("windows-testbed")["loop"]["refine_add_only"] == 0  # v2.6.0: rewrite mode (7B refiner)
    assert load_config("windows-testbed")["loop"]["patience"] == 4          # deep merge kept base keys
    assert load_config("linux")["loop"]["refine_add_only"] == 0


class _Deleter(SimModel):
    """Refiner drops every existing rule and adds SKILL (the v36–v41 pattern plus one addition)."""
    def __init__(self):
        super().__init__(always_skill=False)
        self.users = []

    def chat(self, messages, **kw):
        if "You improve the system prompt" in messages[0]["content"]:
            self.users.append(messages[-1]["content"])
            return json.dumps({"analysis": "a", "changes": [], "tool_guidance": "",
                               "system_prompt": "SKILL: check each printed value before answering."})
        return super().chat(messages, **kw)


def test_loop_add_only_keeps_active_rules(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    cfg["loop"]["refine_add_only"] = 1
    cfg["phase2"]["enabled"] = False
    be = _Deleter()
    rt = build_runtime(cfg, backend=be)
    active = rt.task_store.load()
    rej = rt.task_store.save_candidate({"system_prompt": active["system_prompt"] + "\n- Old rejected rule here.",
                                        "tool_guidance": active["tool_guidance"]}, parent=1)
    from isa_core.loop import history_key
    rt.task_store.add_runs(rej, "train", {"gcd": 0}, 2, history_key(rt.cfg if hasattr(rt, "cfg") else cfg))
    rt.task_store.reject(rej, "task regression: gcd 0/2 vs 4/4")
    rt.engine(echo=lambda *_: None).run(1)
    cand = rt.task_store.load(rej + 1)
    assert cand["system_prompt"] == active["system_prompt"].rstrip() + "\nSKILL: check each printed value before answering."
    assert cand["tool_guidance"] == active["tool_guidance"].rstrip()
    assert "## Edit mode" in be.users[0]
    assert "already tried and rejected" in be.users[0] and "Old rejected rule here." in be.users[0]
