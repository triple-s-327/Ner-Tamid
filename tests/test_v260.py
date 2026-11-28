"""v2.6.0: separate reflection model (refiner.backend), rewrite-mode diff, tool list and candidate-pool
feedback for the refiner (Windows refiner ceiling, Fable 2026-10-25)."""
from __future__ import annotations

import json

from isa_core.config import load_config
from isa_core.loop import (ADD_ONLY_NOTE, REWRITE_NOTE, diff_lines, history_key, pool_summary,
                           propose)
from isa_core.meta import MetaOptimizer
from isa_core.runtime import build_runtime, refiner_config

from conftest import SimModel
from test_v2310 import CUR, _Reply, _train
from test_v234 import V27_TG


class _Counting(SimModel):
    """SimModel that counts calls by role (agent / judge / refiner / meta)."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.roles: dict = {}

    def chat(self, messages, **kw):
        system = messages[0]["content"]
        role = ("meta" if system.startswith("You improve the instructions given to a prompt-refiner")
                else "refiner" if "You improve the system prompt" in system or "SKILLFUL" in system
                else "judge" if system.startswith("You are a strict evaluation judge") else "agent")
        self.roles[role] = self.roles.get(role, 0) + 1
        return super().chat(messages, **kw)


# -- config ------------------------------------------------------------------------------------------
def test_refiner_config_overlay_and_defaults():
    w = load_config("windows-testbed")
    rc = refiner_config(w)
    assert rc["model"] == "qwen2.5-coder:14b-instruct-q4_K_M" and rc["timeout_s"] == 3600   # v2.6.3
    assert rc["base_url"] == w["backend"]["base_url"] and rc["type"] == "openai_compat"   # overlay keeps the rest
    assert w["loop"]["refine_add_only"] == 0 and w["loop"]["refine_pool"] == 4 and w["loop"]["refine_focus"] == 0
    for plat in ("android", "linux", "odroid-m1s", "odroid-m2", "windows-p4200"):
        assert refiner_config(load_config(plat)) is None          # same model as the agent
    assert load_config("android")["loop"]["refine_add_only"] == 1  # the phone's 3B stays add-only


def test_history_key_ignores_the_refiner_overlay():
    a = load_config("windows-testbed")
    b = load_config("windows-testbed")
    b["refiner"]["backend"]["model"] = "some-other:14b"
    assert history_key(a) == history_key(b)


# -- the reflection model proposes, the task model evaluates --------------------------------------------
def test_proposals_and_meta_use_the_refiner_backend(cfg, no_manifest):
    cfg["phase2"].update(enabled=True, every=1, unlock_after_clean_cycles=1)
    cfg["loop"]["patience"] = 3
    task, refl = _Counting(always_skill=False), _Counting(always_skill=False)
    rt = build_runtime(cfg, backend=task, refiner=refl)
    assert rt.refiner is refl and rt.engine(echo=None).refiner is refl
    assert rt.engine(echo=None).rollback_drill()
    rt.engine(echo=None).run(2)
    assert refl.roles.get("refiner", 0) >= 2 and refl.roles.get("meta", 0) >= 1
    assert refl.roles.get("agent", 0) <= 1                      # never evaluates (1 = the start-up probe)
    assert task.roles.get("agent", 0) > 0 and "refiner" not in task.roles and "meta" not in task.roles


def test_no_overlay_means_task_model_refines(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    assert rt.refiner is None and rt.engine(echo=None).refiner is rt.backend


def test_cycle_line_reports_refiner_time(cfg, no_manifest):
    cfg["loop"]["patience"] = 1
    lines = []
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))
    rt.engine(echo=lines.append).run(1)
    cyc = [ln for ln in lines if ln.startswith("[cycle 1]")]
    assert cyc and "| refiner 1x" in cyc[0]


# -- rewrite mode: diff recorded, notes and notes feed the pool ----------------------------------------
def test_diff_lines():
    added, removed = diff_lines(CUR, "You are an agent.\n- Report values exactly as printed.\n- New rule.", V27_TG)
    assert added == ["- New rule."] and removed == ["- Fix the cause of repeated tool calls."]


def test_rewrite_mode_records_diff_and_shows_tools_and_pool(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply("You are an agent.\n- Report values exactly as printed.\n- Print before you answer.")
    cand, why = propose(be, rt.meta_store.load(), CUR, train,
                        tools_text=rt.tools.describe(), pool="- candidate v9 (2 runs): compute 2/4 (+0.30)")
    assert why == "ok"
    notes = json.loads(cand["_notes"])
    assert notes["mode"] == "rewrite"
    assert notes["added"] == ["- Print before you answer."]
    assert notes["removed"] == ["- Fix the cause of repeated tool calls."]
    assert "## Tools the agent has" in be.user and "run_python" in be.user
    assert "## Recent candidates and how they did" in be.user and "candidate v9" in be.user
    assert REWRITE_NOTE in be.user and ADD_ONLY_NOTE not in be.user


def test_add_only_mode_has_no_pool_note_by_default(cfg, no_manifest):
    rt, train = _train(cfg)
    be = _Reply(CUR["system_prompt"] + "\n- Print before you answer.")
    cand, why = propose(be, rt.meta_store.load(), CUR, train, add_only=1)
    assert why == "ok" and json.loads(cand["_notes"])["mode"] == "add_only"
    assert ADD_ONLY_NOTE in be.user and "## Recent candidates" not in be.user


def test_pool_summary_from_store(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    code = eng.hkey
    active = rt.task_store.load()
    hist = {"runs": 10, "passes": {t: 5 for t in ("fib20", "gcd")}}
    # a rejected candidate judged under this key, better on one task and worse on the other
    v = rt.task_store.save_candidate({"system_prompt": active["system_prompt"] + "\n- Print the value first.",
                                      "tool_guidance": active.get("tool_guidance", "")}, parent=1)
    rt.task_store.add_runs(v, "train", {"fib20": 4, "gcd": 0}, 4, code)
    rt.task_store.reject(v, "insufficient gain")
    # one judged under another key (ignored) and one without runs (ignored)
    v2 = rt.task_store.save_candidate({"system_prompt": "x", "tool_guidance": ""}, parent=1)
    rt.task_store.add_runs(v2, "train", {"fib20": 2}, 2, "b-other")
    rt.task_store.reject(v2, "insufficient gain")
    v3 = rt.task_store.save_candidate({"system_prompt": "y", "tool_guidance": ""}, parent=1)
    rt.task_store.reject(v3, "refiner garbage")
    text = pool_summary(rt.task_store, active, hist, code, n=4)
    assert f"candidate v{v} (4 runs" in text and f"v{v2}" not in text and f"v{v3}" not in text
    assert "fib20 4/4 (+0.50)" in text and "gcd 0/4 (-0.50)" in text
    assert "added: - Print the value first." in text and "removed:" not in text
    assert pool_summary(rt.task_store, active, {"runs": 0, "passes": {}}, code) == ""


def test_engine_pool_text_respects_config(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    assert eng.pool_text() == ""                       # refine_pool 0 (base default)
    cfg["loop"]["refine_pool"] = 4
    assert eng.pool_text() == ""                       # nothing rejected yet -> still empty
    assert "run_python" in eng.tools_text()


def test_meta_produced_prompt_uses_refiner_and_extra(cfg, no_manifest):
    task, refl = _Counting(), _Counting()
    rt = build_runtime(cfg, backend=task, refiner=refl)
    seen = {}

    def extra():
        seen["called"] = True
        return {"tools_text": "TOOLS-X", "pool": ""}
    mo = MetaOptimizer(cfg, task, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None,
                       refiner_backend=refl, propose_extra=extra)
    train = rt.evaluator.evaluate(rt.task_store.load(), "train")
    prompt, produced = mo._produced(rt.meta_store.load(), train, {"runs": 0, "passes": {}})
    assert produced and seen.get("called") and refl.roles.get("refiner") == 1 and "refiner" not in task.roles


# -- meta: over-long (repetitive) reply is de-duplicated before the length check -------------------------
def test_meta_overlong_repetitive_reply_is_deduplicated(cfg, no_manifest):
    from isa_core.loop import MAX_PROMPT_CHARS
    from isa_core.meta import dedupe_sentences
    rules = "Diagnose first. Keep rules passing tasks rely on. Write only rules for the agent."
    long = "\n".join([rules] * 200)                      # 3B loop: the same lines over and over
    assert len(long) > MAX_PROMPT_CHARS and dedupe_sentences(long).count("Diagnose first.") == 1

    class _Meta:
        last_finish = "stop"

        def chat(self, messages, **kw):
            return json.dumps({"analysis": "x", "instructions": long})
    rt = build_runtime(cfg, backend=SimModel())
    mo = MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None,
                       refiner_backend=_Meta())
    text = mo._propose_meta(rt.meta_store.load()["instructions"])
    assert text is not None and len(text) <= MAX_PROMPT_CHARS and text.count("Diagnose first.") == 1


# -- phone: stale OS exit record / NoneMB ------------------------------------------------------------
def test_exit_summary_marks_older_record_as_stale(tmp_path):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "platforms" / "android"))
    import droid
    rec = [{"process": "org.isa.isa_agent:service_Isaworker", "reason": "PACKAGE_UPDATED", "status": 0,
            "rss_mb": 107, "at": "2026-10-22T13:38:00Z", "description": "stop"}]
    assert droid.exit_summary(rec).startswith("last exit PACKAGE_UPDATED")
    assert droid.exit_summary(rec, after="2026-10-23T12:29:00Z").startswith("no OS exit record for the last death")
    assert droid.exit_summary(rec, after="2026-10-22T13:00:00Z").startswith("last exit PACKAGE_UPDATED")
    p = tmp_path / "mem-log.json"
    assert droid.last_mem_at(p) == ""
    p.write_text(json.dumps({"samples": [{"at": "2026-10-23T12:29:00Z", "system": {"MemAvailable": 635},
                                          "llama": {}, "procs": []}]}))
    assert droid.last_mem_at(p) == "2026-10-23T12:29:00Z"
    note = droid.last_mem_note(p)
    assert "NoneMB" not in note and "llama ?MB" in note
    src = (__import__("pathlib").Path(__file__).resolve().parents[1] / "platforms" / "android" / "service.py").read_text()
    assert "droid.exit_summary(reasons, after=droid.last_mem_at(memlog_path), boot=boot)" in src


def test_unavailable_reflection_model_halts_before_the_baseline(cfg, no_manifest):
    from isa_core.backends import BackendError
    import pytest

    class _Down(_Counting):
        def chat(self, messages, **kw):
            raise BackendError("HTTP 404: model not found")
    task = _Counting()
    rt = build_runtime(cfg, backend=task, refiner=_Down())
    with pytest.raises(BackendError, match="reflection model unavailable"):
        rt.engine(echo=None).run(1)
    assert "agent" not in task.roles                        # no baseline run was spent
    from isa_core.loop import load_status
    assert load_status(rt.paths["root"]).get("backend_halts", 0) == 1


def test_copied_tool_list_lines_are_stripped(cfg, no_manifest):
    rt, train = _train(cfg)
    tools = rt.tools.describe()
    be = _Reply(CUR["system_prompt"], V27_TG + "\n" + tools.splitlines()[1])   # pastes "- run_python: ..." verbatim
    cand, why = propose(be, rt.meta_store.load(), CUR, train, tools_text=tools)
    assert cand is None and why.startswith("refiner returned the prompt unchanged")
