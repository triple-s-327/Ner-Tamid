"""v2.6.1: loop.refine_notes -- tool facts + worked examples from non-suite tasks for the reflection model
only (option c, Opus 2026-10-25)."""
from __future__ import annotations

import json

from isa_core.config import load_config
from isa_core.loop import _has_literal, answer_literals, history_key, propose, refiner_notes
from isa_core.evaluator import load_suite
from isa_core.meta import MetaOptimizer
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v2310 import CUR, _Reply, _train
from test_v260 import _Counting

NOTE_LINE = "- Each run_python call runs in a new Python process; list or read files inside that same call."


def test_config_on_for_windows_testbed_only():
    assert load_config("windows-testbed")["loop"]["refine_notes"] == 1
    for plat in ("android", "linux", "odroid-m1s", "odroid-m2", "windows-p4200"):
        assert int(load_config(plat)["loop"].get("refine_notes", 0) or 0) == 0, plat


def test_history_key_ignores_refine_notes():
    a, b = load_config("windows-testbed"), load_config("windows-testbed")
    b["loop"]["refine_notes"] = 0
    assert history_key(a) == history_key(b)


def test_notes_text_and_no_answer_leak():
    on = refiner_notes(load_config("windows-testbed"))
    assert "os.listdir" in on and "new Python process" in on.replace("NEW", "new")
    assert refiner_notes(load_config("linux")) == ""
    for suite in ("train", "holdout"):
        leaked = [v for v in answer_literals(suite) if _has_literal(on, v)]
        assert not leaked, (suite, leaked)
        # the examples use files/words of no suite task
        for t in load_suite(suite):
            for name in ("one.log", "two.log", "sky.txt"):
                assert name not in t.get("prompt", ""), (t["id"], name)


def test_propose_shows_notes_and_a_copied_fact_survives_hygiene(cfg, no_manifest):
    rt, train = _train(cfg)
    notes = refiner_notes(load_config("windows-testbed"))
    be = _Reply(CUR["system_prompt"] + "\n" + NOTE_LINE)
    cand, why = propose(be, rt.meta_store.load(), CUR, train, notes=notes)
    assert why == "ok"
    assert "## How the tools behave (worked examples from other tasks)" in be.user and "os.listdir" in be.user
    assert NOTE_LINE in json.loads(cand["_notes"])["added"]      # not stripped as a copied meta line
    be2 = _Reply(CUR["system_prompt"] + "\n" + NOTE_LINE)
    propose(be2, rt.meta_store.load(), CUR, train)
    assert "## How the tools behave" not in be2.user


def test_engine_and_meta_pass_notes(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    assert eng.notes_text() == ""
    cfg["loop"]["refine_notes"] = 1
    assert "os.listdir" in eng.notes_text()
    task, refl = _Counting(), _Counting()
    rt2 = build_runtime(cfg, backend=task, refiner=refl)
    seen = {}

    class _Spy(_Counting):
        def chat(self, messages, **kw):
            if "You improve the system prompt" in messages[0]["content"] or "SKILLFUL" in messages[0]["content"]:
                seen["user"] = messages[-1]["content"]
            return super().chat(messages, **kw)
    spy = _Spy()
    mo = MetaOptimizer(cfg, task, rt2.evaluator, rt2.task_store, rt2.meta_store, echo=lambda *_: None,
                       refiner_backend=spy, propose_extra=lambda: {"tools_text": "", "pool": "",
                                                                   "notes": refiner_notes(cfg)})
    train = rt2.evaluator.evaluate(rt2.task_store.load(), "train")
    mo._produced(rt2.meta_store.load(), train, {"runs": 0, "passes": {}})
    assert "os.listdir" in seen.get("user", "")


def test_agent_never_sees_the_notes(cfg, no_manifest):
    cfg["loop"]["refine_notes"] = 1
    cfg["loop"]["patience"] = 1

    class _Agent(SimModel):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.agent_text = []

        def chat(self, messages, **kw):
            sysm = messages[0]["content"]
            if not ("You improve the system prompt" in sysm or "SKILLFUL" in sysm
                    or sysm.startswith(("You are a strict evaluation judge", "You improve the instructions"))):
                self.agent_text.append("\n".join(str(m.get("content", "")) for m in messages))
            return super().chat(messages, **kw)
    task = _Agent(always_skill=False)
    rt = build_runtime(cfg, backend=task, refiner=_Counting(always_skill=False))
    rt.engine(echo=None).run(1)
    assert task.agent_text and not any("Worked example" in t or "new Python process" in t.replace("NEW", "new")
                                       for t in task.agent_text)
