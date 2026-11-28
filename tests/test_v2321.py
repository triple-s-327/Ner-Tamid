"""v2.3.21: pooled (suite-wide) gate route, refiner diversity (rotating groups + error signatures),
persisted holdout reference for the meta gate, Ollama context note in health."""
from __future__ import annotations

import json

from conftest import SimModel
from isa_core.config import load_config
from isa_core.evaluator import SuiteResult, TaskScore
from isa_core.loop import (decide, error_signatures, history_key, propose, spread_failures, stat_gate,
                           summarize_for_refiner)
from isa_core.runtime import build_runtime

G = {"a1": "a", "a2": "a", "a3": "a", "a4": "a", "b1": "b", "b2": "b", "b3": "b", "b4": "b", "c": "c", "d": "d"}


def _suite(passes: dict, runs: int, traces: dict | None = None) -> SuiteResult:
    tasks = []
    for t, k in passes.items():
        tr = (traces or {}).get(t, "")
        tasks.append(TaskScore(t, 1.0, None, 1.0, k == runs, 1, n_checks=2, pass_rate=k / runs,
                               trace="" if k == runs else tr))
    return SuiteResult("train", 0.5, tasks, runs=runs)


# -- gate -----------------------------------------------------------------------------------------
def test_pooled_route_promotes_a_broad_gain_the_per_group_route_misses():
    # every group at 0.80 (runs 001-009: 0.66-0.96): 6 runs of a candidate that passes everything.
    # Per group the best case is 24/24 at p = 0.793^24 = 0.0038 > 0.01/4; pooled it is 60/60.
    hist = {"runs": 80, "passes": {t: 64 for t in G}}
    cand = _suite({t: 6 for t in G}, 6)
    pro, reason, reg, _ = stat_gate(cand, hist, groups=G)                       # per-group only
    assert not pro and "insufficient gain" in reason and not reg
    pro, reason, reg, _ = stat_gate(cand, hist, groups=G, pooled_alpha=0.005)
    assert pro and reason.startswith("improved (suite-wide): suite 60/60 vs 640/800") and not reg
    # off by default / pooled_alpha 0: unchanged behaviour
    assert stat_gate(cand, hist, groups=G, pooled_alpha=0)[0] is False
    assert decide(cand, cand, hist, {"alpha": 0.01})[0] is False
    assert decide(cand, cand, hist, {"alpha": 0.01, "pooled_alpha": 0.005})[0] is True


def test_pooled_route_needs_no_harm_and_a_positive_net():
    hist = {"runs": 80, "passes": {**{t: 62 for t in G}, "c": 78}}
    # one group collapses while the rest is perfect: harm wins
    cand = _suite({**{t: 8 for t in G}, "c": 1}, 8)
    pro, reason, reg, _ = stat_gate(cand, hist, groups=G, pooled_alpha=0.005)
    assert not pro and reg and reason.startswith("task regression: c 1/8")
    # same rates as history: not promoted, and the reason now reports both routes
    same = _suite({t: 6 for t in G}, 8)
    pro, reason, reg, promising = stat_gate(same, {"runs": 80, "passes": {t: 62 for t in G}}, groups=G,
                                            pooled_alpha=0.005)
    assert not pro and not reg and "suite 60/80 vs" in reason and "(need < 0.0050)" in reason
    # one item per group and a single task: the pooled route is skipped (len(tasks) == 1)
    one = _suite({"x": 2}, 2)
    assert stat_gate(one, {"runs": 8, "passes": {"x": 0}}, groups={"x": "x"}, pooled_alpha=0.5)[1] \
        .startswith("insufficient gain: x 2/2 vs 0/8") or stat_gate(one, {"runs": 8, "passes": {"x": 0}},
                                                                 groups={"x": "x"}, pooled_alpha=0.5)[0]


def test_pooled_route_extends_runs_while_promising():
    hist = {"runs": 80, "passes": {t: 64 for t in G}}
    cand = _suite({t: 2 for t in G}, 2)                                         # 20/20 after 2 runs
    pro, _, _, promising = stat_gate(cand, hist, groups=G, pooled_alpha=0.005)
    assert not pro and promising                                               # p ~ 0.007: extend


def test_config_values():
    c = load_config("windows-testbed")
    assert c["promotion"]["pooled_alpha"] == 0.005 and c["promotion"]["max_repeats"] == 8
    assert c["promotion"]["min_history"] == 16 and c["loop"]["refine_focus_max_rate"] == 0.25   # 2.5.0: 12 -> 16
    assert c["promotion"]["harm_min_runs"] == 4
    assert load_config("linux")["promotion"]["pooled_alpha"] == 0.005


# -- refiner diversity ------------------------------------------------------------------------------
def _failed(passes, runs=2):
    return [t for t in _suite(passes, runs).tasks if not t.passed]


def test_spread_failures_takes_distinct_groups_worst_first_and_rotates():
    failed = _failed({"a1": 1, "a2": 0, "a3": 1, "b1": 1, "b2": 1, "c": 0, "d": 2})
    ids = [t.id for t in spread_failures(failed, G, 3)]
    assert ids == ["a2", "c", "b1"]                      # a (0.0) and c (0.0) tie -> name order; b next
    assert [t.id for t in spread_failures(failed, G, 3, rotate=1)] == ["c", "b1", "a2"]
    assert [t.id for t in spread_failures(failed, G, 3, rotate=2)] == ["b1", "a2", "c"]
    assert [t.id for t in spread_failures(failed, G, 3, rotate=3)] == ["a2", "c", "b1"]
    # fewer groups than slots: the remaining failures fill up in suite order
    few = _failed({"a1": 1, "a2": 0, "b1": 2})
    assert [t.id for t in spread_failures(few, G, 3)] == ["a2", "a1"]
    assert spread_failures([], G, 3) == []


def test_summary_rotates_without_focus_and_focus_still_wins():
    res = _suite({"a1": 1, "a2": 0, "b1": 1, "c": 0, "d": 2}, 2, traces={t: f"trace-{t}" for t in G})
    res.suite = "synthetic"                                                    # no groups: each task its own
    s0 = summarize_for_refiner(res, max_failures=2, rotate=0)
    s1 = summarize_for_refiner(res, max_failures=2, rotate=1)
    assert "### Failure: a2" in s0 and "### Failure: c" in s0 and "### Failure: b1" not in s0
    assert "### Failure: a2" not in s1 and "### Failure: c" in s1
    sf = summarize_for_refiner(res, max_failures=2, focus=["b1"], rotate=1)
    assert "### Failure: b1" in sf and "### Failure: c" not in sf


def test_error_signatures_aggregate_generic_causes():
    tr_ne = ("[1] run_python({...}) -> ok: (no output)\n[2] run_python({...}) -> FAIL: [exit 1]\nTraceback "
             "(most recent call last):\n  File \"x.py\", line 1, in <module>\nNameError: name 'is_pal' is not defined\n")
    tr_tool = "[1] define_function({...}) -> FAIL: Unknown tool 'define_function'. Available: run_python\n"
    tr_rep = "[1] run_python({...}) -> ok: 377\n[2] run_python({...}) -> REPEAT (not re-run)\n"
    res = _suite({"a1": 0, "a2": 0, "b1": 0, "c": 0, "d": 2}, 2,
                 traces={"a1": tr_ne, "a2": tr_ne.replace("is_pal", "other"), "b1": tr_tool, "c": tr_rep})
    sig = error_signatures(res)
    lines = sig.splitlines()
    assert lines[0] == "- NameError: name '<name>' is not defined -- 2 of 4 failed tasks (a1, a2)"
    assert "- a run_python call printed nothing -- 2 of 4 failed tasks (a1, a2)" in lines
    assert "- called an unknown tool 'define_function' -- 1 of 4 failed tasks (b1)" in lines
    assert "- repeated an identical tool call instead of changing it -- 1 of 4 failed tasks (c)" in lines
    assert error_signatures(_suite({"a1": 2}, 2)) == ""


class _Capture(SimModel):
    def __init__(self):
        super().__init__(always_skill=False)
        self.users = []

    def chat(self, messages, **kw):
        if "You improve the system prompt" in messages[0]["content"]:
            self.users.append(messages[-1]["content"])
        return super().chat(messages, **kw)


def test_propose_shows_error_patterns_and_strips_a_pasted_signature(cfg, no_manifest):
    be = _Capture()
    rt = build_runtime(cfg, backend=be)
    res = rt.evaluator.evaluate(rt.task_store.load(), "train")
    sig = error_signatures(res)
    propose(be, rt.meta_store.load(), rt.task_store.load(), res, rotate=2)
    assert be.users
    assert ("## Error patterns in this run's failed tasks" in be.users[0]) == bool(sig)
    if sig:
        line = sig.splitlines()[0][2:]
        assert line in be.users[0]
        # a signature line pasted into the prompt is removed by hygiene (it is a diagnosis, not a rule)
        from isa_core.loop import clean_prompt_text
        cleaned, n, _ = clean_prompt_text("- Be careful.\n" + line, sig)
        assert n == 1 and line not in cleaned


def test_loop_rotates_failures_across_cycles(cfg, no_manifest, monkeypatch):
    import isa_core.loop as loop
    seen = []
    real = loop.propose

    def spy(*a, **kw):
        seen.append(kw.get("rotate"))
        return real(*a, **kw)
    monkeypatch.setattr(loop, "propose", spy)
    cfg["loop"]["patience"] = 3
    cfg["phase2"]["enabled"] = False
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))
    rt.engine(echo=None).run(3)
    assert len(seen) >= 3 and len(set(seen)) >= 3                   # a different rotation every cycle
    rt.engine(echo=None).run(1)
    assert seen[-1] not in seen[:3]                                 # ... and it keeps moving across runs


# -- meta: persisted holdout reference ----------------------------------------------------------------
def test_meta_holdout_reference_pools_across_steps(cfg, no_manifest, monkeypatch):
    import isa_core.meta as meta
    cfg["promotion"].update(repeats=2, min_history=4, max_repeats=4)
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))
    mo = meta.MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, logger=rt.logger)
    monkeypatch.setattr(mo, "_propose_meta", lambda current, events=None: current + "\nnew line")
    base = rt.evaluator.evaluate(rt.task_store.load(), "train")
    hist = {"runs": 4, "passes": {t.id: 4 for t in base.tasks}}
    calls = []
    real = rt.evaluator.evaluate_runs

    def spy(prompt, suite, repeats=1):
        calls.append((suite, repeats))
        return real(prompt, suite, repeats=repeats)
    monkeypatch.setattr(rt.evaluator, "evaluate_runs", spy)
    key = f"{history_key(cfg)}-t{rt.task_store.active_version}"
    mo.step(base, hist)
    assert calls[:5] == [("holdout", 1)] * 5                          # topped up to min_history, one run per call (v2.8.8)
    assert rt.meta_store.run_history(1, "holdout", key)["runs"] == 4
    calls.clear()
    mo.step(base, hist)
    assert calls[:3] == [("holdout", 1)] * 3                          # then `repeats` fresh runs per step (2 reference + the candidate's)
    assert rt.meta_store.run_history(1, "holdout", key)["runs"] == 6
    assert rt.meta_store.run_history(1, "holdout", "other-key")["runs"] == 0
    # the pool is tied to the active task prompt
    assert rt.meta_store.run_history(1, "holdout", f"{history_key(cfg)}-t999")["runs"] == 0
    # the candidate was judged against the pooled reference (size in the metric detail)
    rt.logger.close()
    log = rt.paths["logs"]
    rows = [json.loads(l) for f in log.glob("*.jsonl") for l in f.read_text(encoding="utf-8").splitlines()
            if '"meta_step"' in l]
    assert rows and json.loads(rows[-1]["detail"])["h_ref_runs"] == 6


# -- health: Ollama context note ----------------------------------------------------------------------
def test_context_note_only_for_ollama_and_never_raises(monkeypatch):
    from isa_core.backends.openai_compat import OpenAICompatBackend
    be = OpenAICompatBackend("http://127.0.0.1:1/v1", "m", retries=0, timeout_s=0.2)
    assert be.context_note() == ""                                   # unreachable -> silent
    assert OpenAICompatBackend("http://127.0.0.1:1/api", "m").context_note() == ""   # not an Ollama /v1 root

    class _Resp:
        def __init__(self, body): self._b = json.dumps(body).encode("utf-8")
        def read(self): return self._b
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout=None):
        if req.full_url.endswith("/api/show"):
            return _Resp({"parameters": "num_ctx                        8192\nstop  x"})
        return _Resp({"models": [{"name": "m", "context_length": 8192}]})
    monkeypatch.setattr(be._opener, "open", fake_open)
    assert be.context_note() == "; num_ctx=8192 (pinned); loaded context_length=8192"
    monkeypatch.setattr(be._opener, "open", lambda req, timeout=None: _Resp({"parameters": ""}))
    assert be.context_note().startswith("; num_ctx not pinned")
    # v2.3.22: a base model's /api/show has no "parameters" key -> still reported (not silent)
    def base_open(req, timeout=None):
        if req.full_url.endswith("/api/show"):
            return _Resp({"details": {"family": "qwen2"}, "modelfile": "FROM x"})
        return _Resp({"models": [{"name": "m:latest", "context_length": 4096}]})
    monkeypatch.setattr(be._opener, "open", base_open)
    assert be.context_note() == ("; num_ctx not pinned (Ollama default/OLLAMA_CONTEXT_LENGTH); "
                                 "loaded context_length=4096")
    monkeypatch.setattr(be._opener, "open", lambda req, timeout=None: _Resp({"error": "x"}))
    assert be.context_note() == ""                                   # not an /api/show reply
