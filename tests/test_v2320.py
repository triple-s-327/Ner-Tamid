"""v2.3.20: train suite v2 (grouped variants, labelled collatz27) and the grouped promotion gate."""
from __future__ import annotations

from isa_core.evaluator import SuiteResult, TaskScore
from isa_core.loop import stat_gate


def _suite(passes: dict, runs: int) -> SuiteResult:
    return SuiteResult("train", 0.5, [TaskScore(t, 1.0, None, 1.0, k == runs, 1, n_checks=2, pass_rate=k / runs)
                                      for t, k in passes.items()], runs=runs)


# (the suite-v2 shape/regex tests moved to tests/test_v25.py as suite-v3 tests, 2026-10-19)


def test_grouped_gate_pools_variants_and_matches_per_task_when_ungrouped():
    hist = {"runs": 20, "passes": {"a1": 14, "a2": 14, "a3": 14, "a4": 14, "b": 20}}
    g = {"a1": "a", "a2": "a", "a3": "a", "a4": "a", "b": "b"}
    cand = _suite({"a1": 6, "a2": 6, "a3": 6, "a4": 6, "b": 6}, 6)
    pro, reason, reg, _ = stat_gate(cand, hist, groups=g)
    assert pro and reason.startswith("improved: a 24/24 vs 56/80") and not reg
    pro, reason, _, _ = stat_gate(cand, hist, groups={t: t for t in g})     # per task: 6/6 vs 14/20 is not enough
    assert not pro and "insufficient gain" in reason
    # a family that collapses is a regression on the group
    bad = _suite({"a1": 1, "a2": 2, "a3": 1, "a4": 2, "b": 6}, 6)
    pro, reason, reg, _ = stat_gate(bad, hist, groups=g)
    assert not pro and reg and reason.startswith("task regression: a 6/24 vs 56/80")
    # identity grouping gives the v2.3.0 numbers exactly
    one = _suite({"x": 6, "y": 3}, 6)
    h = {"runs": 10, "passes": {"x": 3, "y": 5}}
    assert stat_gate(one, h, groups={"x": "x", "y": "y"}) == stat_gate(one, h, groups={})
