"""v2.8.9: per-task harm veto at promotion (train suite; promotion.task_harm_alpha)."""
from __future__ import annotations

from isa_core.config import load_config
from isa_core.evaluator import SuiteResult, TaskScore
from isa_core.loop import evaluate_until_decided, runs_from_counts, task_harm_veto


def _suite(passes: dict, runs: int, suite: str = "train") -> SuiteResult:
    tasks = [TaskScore(t, 1.0, None, 1.0, k == runs, 1, n_checks=2, pass_rate=k / runs) for t, k in passes.items()]
    return SuiteResult(suite, 0.5, tasks, runs=runs)


class _Ev:
    """Returns fixed per-run pass counts (1 run per call)."""
    def __init__(self, passes: dict, suite: str = "train"):
        self.passes, self.suite, self.n = passes, suite, 0

    def evaluate_runs(self, prompt, suite, repeats=1):
        self.n += 1
        p = self.passes
        if callable(p):
            p = p(self.n)
        return runs_from_counts(suite, p, 1)


def test_veto_names_a_collapsed_task_and_ignores_noise():
    hist = {"runs": 60, "passes": {"a": 45, "b": 31, "c": 60}}
    assert task_harm_veto(_suite({"a": 3, "b": 10, "c": 10}, 10), hist, 0.05) == ["a 3/10 vs 45/60"]
    assert task_harm_veto(_suite({"a": 7, "b": 5, "c": 10}, 10), hist, 0.05) == []      # 7/10 vs 0.75: noise
    assert task_harm_veto(_suite({"a": 3, "b": 10, "c": 10}, 10), hist, 0) == []         # off
    assert task_harm_veto(_suite({"a": 3}, 10), None, 0.05) == []                        # no history
    assert task_harm_veto(_suite({"a": 0}, 10), {"runs": 60, "passes": {}}, 0.05) == []  # nothing to lose


def _pc(**kw):
    pc = dict(load_config("windows-testbed")["promotion"])
    pc.update(kw)
    return pc


A = dict(fc_sum=60, fc_top3=59, fc_avg=58, count3=60, count4=60, count_mixed=50, tr_total=59, tr_max=60, tr_count=60,
         rb_letters=50, rb_lines5=60, st_lengths=57, st_vowels3=60, ar_digits2=60, ar_collatz2=60, tr_unique=40,
         tr_filter=45, ls_ext=45, ar_fact=37, he_lines=49, he_verse=31, he_find=25)   # v547 pooled, 60 runs (11-15)


def test_promotion_with_a_collapsed_task_is_vetoed_as_regression():
    # real suite-v4 groups: every task passes except tr_filter (3 of 10 runs), diluted in the transform group (43/50 vs
    # 264/300, not harmed). The gate promotes on the other groups; the per-task veto rejects it as a task regression.
    hist = {"runs": 60, "passes": dict(A)}
    cand = {t: 10 for t in A}
    cand["tr_filter"] = 3
    prior = runs_from_counts("train", cand, 10)

    def run(i):
        r = {t: 1 for t in A}
        r["tr_filter"] = int(i % 10 in (1, 4, 7))
        return r
    _, (pro, reason, reg, _) = evaluate_until_decided(_Ev(run), {}, "train", None, hist, _pc(task_harm_alpha=0),
                                                      prior=prior)
    assert pro and not reg, reason
    _, (pro2, reason2, reg2, _) = evaluate_until_decided(_Ev(run), {}, "train", None, hist,
                                                         _pc(task_harm_alpha=0.05), prior=prior)
    assert not pro2 and reg2
    assert reason2.startswith("task regression (per-task veto, p_down < 0.05): tr_filter 4/12 vs 45/60; gate said: improved")


def test_clean_promotion_and_holdout_are_not_vetoed():
    hist = {"runs": 60, "passes": {f"t{i}": 0 for i in range(8)}}
    prior = runs_from_counts("train", {f"t{i}": 10 for i in range(8)}, 10)
    _, (pro, _, reg, _) = evaluate_until_decided(_Ev({f"t{i}": 1 for i in range(8)}), {}, "train", None, hist,
                                                 _pc(task_harm_alpha=0.05), prior=prior)
    assert pro and not reg
    hist_h = {"runs": 60, "passes": {**{f"t{i}": 0 for i in range(8)}, "x": 60}}
    prior_h = runs_from_counts("holdout", {**{f"t{i}": 10 for i in range(8)}, "x": 0}, 10)
    _, (pro_h, reason_h, _, _) = evaluate_until_decided(_Ev({**{f"t{i}": 1 for i in range(8)}, "x": 0}, "holdout"), {},
                                                        "holdout", None, hist_h, _pc(task_harm_alpha=0.05), prior=prior_h)
    assert "per-task veto" not in reason_h
