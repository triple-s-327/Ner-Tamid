"""v2.3: per-task binomial gate with pooled history, sequential extension, canned-failure drill."""

from __future__ import annotations

import pytest

from isa_core.evaluator import SuiteResult, pass_counts
from isa_core.loop import (CannedFailureBackend, _synthetic, decide, evaluate_until_decided, load_status,
                           stat_gate)
from isa_core.prompts import PromptStore
from isa_core.runtime import build_runtime

from conftest import SimModel

IDS = ["fib", "gcd", "pal", "hello", "count", "collatz"]
HIST = {"runs": 29, "passes": {"fib": 26, "gcd": 14, "pal": 29, "hello": 29, "count": 20, "collatz": 1}}


def _cand(passes: dict, runs: int) -> SuiteResult:
    return _synthetic({t: passes[t] / runs for t in IDS}, runs)


def test_pass_counts_roundtrip():
    r = _cand({"fib": 2, "gcd": 1, "pal": 2, "hello": 2, "count": 0, "collatz": 0}, 2)
    assert pass_counts(r) == {"fib": 2, "gcd": 1, "pal": 2, "hello": 2, "count": 0, "collatz": 0}


def test_noop_lucky_gcd_is_not_promoted():
    # gcd 2/2 on a coin-flip task is noise; v2.1 would have promoted the +1 check
    c = _cand({"fib": 2, "gcd": 2, "pal": 2, "hello": 2, "count": 2, "collatz": 0}, 2)
    ok, reason, reg, promising = stat_gate(c, HIST)
    assert not ok and not reg and "insufficient gain" in reason


def test_real_collatz_fix_is_promoted_after_extension():
    c2 = _cand({"fib": 2, "gcd": 1, "pal": 2, "hello": 2, "count": 1, "collatz": 2}, 2)
    ok, _, _, promising = stat_gate(c2, HIST)
    assert not ok and promising                        # 2/2 vs 1/29: suggestive, not yet conclusive
    c4 = _cand({"fib": 4, "gcd": 2, "pal": 4, "hello": 4, "count": 3, "collatz": 4}, 4)
    ok, reason, reg, _ = stat_gate(c4, HIST)
    assert ok and not reg and "collatz" in reason


def test_broken_reliable_task_is_regression():
    c = _cand({"fib": 2, "gcd": 1, "pal": 0, "hello": 2, "count": 1, "collatz": 2}, 2)
    ok, reason, reg, _ = stat_gate(c, HIST)
    assert not ok and reg and "pal 0/2" in reason


def test_gain_with_net_loss_is_not_promoted():
    # collatz fixed but three other tasks drop (each within harm tolerance): net pass rate falls
    c = _cand({"fib": 4, "gcd": 0, "pal": 4, "hello": 4, "count": 0, "collatz": 4}, 4)
    ok, reason, reg, _ = stat_gate(c, {"runs": 4, "passes": {"fib": 4, "gcd": 2, "pal": 4, "hello": 4,
                                                              "count": 3, "collatz": 0}})
    assert not ok


def test_no_history_never_promotes():
    c = _cand({t: 2 for t in IDS}, 2)
    assert stat_gate(c, {"runs": 0, "passes": {}})[0] is False


@pytest.mark.parametrize("method", ["binomial", "delta"])
def test_mechanism_check_passes_for_both_methods(cfg, no_manifest, method):
    cfg["promotion"]["method"] = method
    rt = build_runtime(cfg, backend=SimModel())
    ok, notes = rt.engine(echo=None)._mechanism_check()
    assert ok, notes


def test_history_pools_and_resets_on_code_change(tmp_path):
    st = PromptStore(tmp_path, "task")
    st.add_runs(1, "train", {"a": 1}, 2, "2.3.0")
    h = st.add_runs(1, "train", {"a": 2, "b": 1}, 2, "2.3.0")
    assert h == {"code": "2.3.0", "runs": 4, "passes": {"a": 3, "b": 1}}
    assert st.run_history(1, "train", "2.3.1")["runs"] == 0      # other code version: not reused
    h = st.add_runs(1, "train", {"a": 1}, 1, "2.3.1")
    assert h["runs"] == 1 and h["passes"] == {"a": 1}


def test_baseline_tops_up_history(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    eng.baseline()
    assert eng.history["runs"] == cfg["promotion"]["min_history"]
    eng.baseline()
    assert eng.history["runs"] == cfg["promotion"]["min_history"] + cfg["promotion"]["repeats"]


def test_extension_stops_at_max_repeats(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine(echo=None)
    base = eng.baseline()
    # identical prompt: never promising -> exactly `repeats` runs
    cand, verdict = evaluate_until_decided(rt.evaluator, rt.task_store.load(), "train", base,
                                           eng.history, cfg["promotion"])
    assert cand.runs == cfg["promotion"]["repeats"] and verdict[0] is False
    # skilled prompt: promoted at or before max_repeats (v2.3.20: the grouped gate pools the 4 count
    # variants, 8/8 vs 0/4n, so the sim is significant at `repeats` already; it used to need an extension)
    cand, verdict = evaluate_until_decided(rt.evaluator, {"system_prompt": "SKILL"}, "train", base,
                                           eng.history, cfg["promotion"])
    assert verdict[0] is True and cfg["promotion"]["repeats"] <= cand.runs <= cfg["promotion"]["max_repeats"]


def test_drill_candidate_uses_no_model_calls(cfg, no_manifest):
    model = SimModel()
    rt = build_runtime(cfg, backend=model)
    eng = rt.engine(echo=None)
    eng.baseline()
    calls = model.calls
    assert eng.rollback_drill() is True
    st = load_status(rt.paths["root"])["rollback_drill"]
    assert st["sabotage_degraded_score"] and st["live_not_promoted"] and st["code_version"]
    # drill re-scores the baseline (model calls) but the failing candidate itself makes none
    assert model.calls > calls
    assert '"final_answer": "n/a"' in CannedFailureBackend().chat([])


def test_decide_dispatch(cfg):
    p = dict(cfg["promotion"], method="delta")
    good, weak = _synthetic({"a": 1.0, "b": 1.0}, 2), _synthetic({"a": 1.0, "b": 0.0}, 2)
    assert decide(good, weak, {}, p)[0] is True
    p["method"] = "binomial"
    assert decide(good, weak, {"runs": 2, "passes": {"a": 2, "b": 0}}, p)[0] is False  # too little evidence


# -- v2.3.1: history key ----------------------------------------------------------------
def test_history_key_tracks_model_not_version(cfg, monkeypatch):
    import copy
    import isa_core.loop as loop
    k1 = loop.history_key(cfg)
    monkeypatch.setattr(loop, "__version__", "9.9.9")
    assert loop.history_key(cfg) == k1                  # a release that changes no behaviour keeps history
    other = copy.deepcopy(cfg)
    other["backend"]["model"] = "qwen2.5-coder:7b-instruct-q4_K_M"
    assert loop.history_key(other) != k1                # a different model starts a new history


# -- v2.3.2: refiner copying its own instructions; duplicate candidates -------------------
def test_clean_drops_lines_copied_from_meta_prompt():
    from isa_core.loop import clean_prompt_text
    meta = ("Diagnose first:\n- If the final answer differs from the value the last tool output shows, the agent\n"
            "  copied the result wrongly: add a rule about reporting values exactly as printed.")
    cand = ("- Report values exactly as printed.\n"
            "- If the final answer differs from the value the last tool output shows, the agent\n"
            "  copied the result wrongly: add a rule about reporting values exactly as printed.\n"
            "- Add a print() call before answering.")
    out, notes, _ = clean_prompt_text(cand, meta)
    assert out == "- Report values exactly as printed.\n- Add a print() call before answering."
    assert notes == 2


def test_duplicate_candidate_is_not_reevaluated(cfg, no_manifest):
    from isa_core.loop import duplicate_of

    class Repeat(SimModel):
        def chat(self, messages, **kw):
            if "You improve the system prompt" in messages[0]["content"]:
                import json as _j
                return _j.dumps({"analysis": "a", "changes": [], "system_prompt": "same idea",
                                 "tool_guidance": "x"})
            return super().chat(messages, **kw)
    cfg["loop"]["patience"] = 3
    rt = build_runtime(cfg, backend=Repeat(always_skill=False))
    msgs = []
    rt.engine(echo=msgs.append).run(3)
    hist = rt.task_store.history()
    assert len(hist) == 2                      # seed + ONE evaluated candidate
    assert sum("identical to v2" in m for m in msgs) == 2, msgs
    assert duplicate_of(rt.task_store, {"system_prompt": "same idea", "tool_guidance": "x"})[0] == 2
