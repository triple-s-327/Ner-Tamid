"""Loop tests: gated promotion, rollback, drill, unlock, Phase 2 meta, integrity halts."""

from __future__ import annotations

import pytest

from isa_core.integrity import IntegrityError
from isa_core.loop import gate, load_status, propose
from isa_core.runtime import build_runtime

from conftest import SimModel


def _rt(cfg, model):
    return build_runtime(cfg, backend=model)


def test_old_bug_refine_prompt_failure_list(cfg, no_manifest):
    # v1 crashed with UnboundLocalError/NameError in refine_prompt on the first cycle.
    rt = _rt(cfg, SimModel())
    base = rt.evaluator.evaluate(rt.task_store.load(), "train")
    cand, why = propose(rt.backend, rt.meta_store.load(), rt.task_store.load(), base)
    assert why == "ok" and "SKILL" in cand["system_prompt"]


def test_promotes_improvement_then_converges(cfg, no_manifest):
    cfg["loop"]["target_score"] = 1.01   # v2.8.5: the target is the pooled pass rate (1.0 here); keep the patience stop under test
    rt = _rt(cfg, SimModel(always_skill=True))
    out = rt.engine(echo=None).run(10)
    hist = rt.task_store.history()
    assert out["active_version"] == 2 and hist[1]["status"] == "active"
    assert out["score"] > hist[0]["score"]
    # later candidates add nothing -> rejected for insufficient gain; patience stops the run
    assert all(h["status"] == "rejected" for h in hist[2:])
    assert out["cycles"] == 1 + cfg["loop"]["patience"]
    st = load_status(rt.paths["root"])
    assert st["promotions"] == 1 and st["clean_cycles"] == out["cycles"]


def test_sabotaged_candidate_rejected_active_survives(cfg, no_manifest):
    rt = _rt(cfg, SimModel(refine_mode="sabotage"))
    out = rt.engine(echo=None).run(2)
    assert out["active_version"] == 1
    assert all(h["status"] == "rejected" and "task regression" in h["reason"]
               for h in rt.task_store.history()[1:])


def test_garbage_refiner_output_is_no_candidate(cfg, no_manifest):
    rt = _rt(cfg, SimModel(refine_mode="garbage"))
    msgs = []
    out = rt.engine(echo=msgs.append).run(2)
    assert out["active_version"] == 1 and len(rt.task_store.history()) == 1
    assert any("not JSON" in m for m in msgs), msgs


def test_gate_rules(cfg, no_manifest):
    rt = _rt(cfg, SimModel())
    ev = rt.evaluator
    good = ev.evaluate({"system_prompt": "SKILL"}, "train")
    weak = ev.evaluate({"system_prompt": "plain"}, "train")
    assert gate(good, weak, 0.02, 0)[0] is True
    ok, reason, reg = gate(weak, good, 0.02, 0)
    assert not ok and reg and "task regression" in reason
    ok, reason, reg = gate(good, good, 0.02, 0)
    assert not ok and not reg and "insufficient gain" in reason


def test_rollback_drill_and_unlock(cfg, no_manifest):
    cfg["phase2"]["unlock_after_clean_cycles"] = 3
    cfg["loop"]["patience"] = 10
    rt = _rt(cfg, SimModel(always_skill=False))   # weak refiner: nothing gets promoted
    assert rt.engine(echo=None).rollback_drill() is True
    assert rt.task_store.active_version == 1
    rt.engine(echo=None).run(3)
    st = load_status(rt.paths["root"])
    assert st["rollback_drill_passed"] and st["clean_cycles"] == 3 and st["phase2_unlocked"]


def test_phase2_locked_until_criteria_met(cfg, no_manifest):
    cfg["phase2"].update(enabled=True, every=1)
    cfg["loop"]["patience"] = 3
    rt = _rt(cfg, SimModel(always_skill=False))
    rt.engine(echo=None).run(3)
    assert rt.meta_store.active_version == 1 and len(rt.meta_store.history()) == 1


def test_phase2_meta_promotion_unlocks_task_gain(cfg, no_manifest):
    cfg["phase2"].update(enabled=True, every=1, unlock_after_clean_cycles=1)
    cfg["loop"]["patience"] = 6
    rt = _rt(cfg, SimModel(always_skill=False))
    assert rt.engine(echo=None).rollback_drill()
    out = rt.engine(echo=None).run(4)
    meta_hist = rt.meta_store.history()
    assert rt.meta_store.active_version == 2 and meta_hist[1]["status"] == "active"
    assert "SKILLFUL" in rt.meta_store.load()["instructions"]
    # with the better refiner, a task prompt is then promoted by the Phase 1 gate
    assert out["active_version"] > 1


def test_meta_auto_rollback_on_task_regression(cfg, no_manifest):
    cfg["phase2"].update(enabled=True, every=1, unlock_after_clean_cycles=1)
    cfg["loop"]["patience"] = 2
    model = SimModel(always_skill=False)
    rt = _rt(cfg, model)
    assert rt.engine(echo=None).rollback_drill()
    from isa_core.loop import load_status, save_status
    st = load_status(rt.paths["root"])
    v = rt.meta_store.save_candidate({"instructions": rt.meta_store.load()["instructions"] + "\nnew"}, parent=1)
    rt.meta_store.promote(v)
    st["meta_probation"] = {"previous": 1, "new": v}
    save_status(rt.paths["root"], st)
    model.refine_mode = "sabotage"     # next candidate from the new meta-prompt regresses tasks
    cfg["phase2"]["enabled"] = False
    rt.engine(echo=None).run(1)
    assert rt.meta_store.active_version == 1
    assert load_status(rt.paths["root"])["meta_probation"] is None


def test_integrity_halt_mid_run(cfg, no_manifest, monkeypatch):
    import isa_core.loop as loop
    calls = {"n": 0}

    class FlakyGuard:
        def verify(self):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise IntegrityError("evals changed")
    monkeypatch.setattr(loop.IterationEngine, "check_integrity", lambda self: FlakyGuard())
    rt = _rt(cfg, SimModel(always_skill=False))
    with pytest.raises(IntegrityError):
        rt.engine(echo=None).run(5)
    st = load_status(rt.paths["root"])
    assert st["integrity_halts"] == 1 and st["clean_cycles"] == 1


class _DownAfter(SimModel):
    """Works for the first `ok_calls` calls, then the server 'goes down'."""

    def __init__(self, ok_calls, **kw):
        super().__init__(**kw)
        self.ok_calls = ok_calls

    def chat(self, messages, **kw):
        from isa_core.backends import BackendError
        if self.calls >= self.ok_calls:
            self.calls += 1
            raise BackendError("Cannot reach http://127.0.0.1:11434/v1/chat/completions")
        return super().chat(messages, **kw)


def test_backend_down_at_start_raises(cfg, no_manifest):
    from isa_core.backends import BackendError
    rt = _rt(cfg, _DownAfter(0))
    with pytest.raises(BackendError, match="baseline"):
        rt.engine(echo=None).run(3)
    assert load_status(rt.paths["root"])["clean_cycles"] == 0


def test_backend_down_mid_run_is_not_a_clean_cycle(cfg, no_manifest):
    probe = SimModel()
    rt0 = _rt(cfg, probe)
    p = cfg["promotion"]
    rt0.evaluator.evaluate(rt0.task_store.load(), "train", repeats=max(p["repeats"], p["min_history"]))
    baseline_calls = probe.calls
    cfg["paths"]["state_dir"] = cfg["paths"]["state_dir"] + "_2"
    rt = _rt(cfg, _DownAfter(baseline_calls + 1))   # baseline + refiner OK, candidate eval fails
    out = rt.engine(echo=None).run(5)
    st = load_status(rt.paths["root"])
    assert out["cycles"] == 0 and st["clean_cycles"] == 0 and st["backend_halts"] == 1
    assert rt.task_store.active_version == 1
    assert rt.task_store.history()[-1]["status"] == "rejected"


def test_drill_halts_when_backend_down(cfg, no_manifest):
    # v2.3: the drill's failing candidate needs no model, but the live baseline does.
    from isa_core.backends import BackendError
    rt = _rt(cfg, _DownAfter(0))
    with pytest.raises(BackendError):
        rt.engine(echo=None).rollback_drill()
    assert load_status(rt.paths["root"])["rollback_drill_passed"] is False


def test_cli_reports_backend_error(cfg, capsys, tmp_path):
    from isa_core.cli import main
    rc = main(["--platform", "linux", "--state", str(tmp_path / "s"), "eval"])
    out = capsys.readouterr().out
    # nothing listens on :8080 in the test env -> agent errors are captured per task, eval still reports
    assert rc == 0 and "train score" in out and "error: backend" in out


# -- v2.1: noise control and deterministic drill ------------------------------
from isa_core.evaluator import SuiteResult, TaskScore, combine, regressed_tasks  # noqa: E402
from isa_core.loop import resolve_min_delta  # noqa: E402


def _suite(rates, score):
    tasks = [TaskScore(f"t{i}", score, None, score, r == 1.0, 1, n_checks=2, pass_rate=r)
             for i, r in enumerate(rates)]
    return SuiteResult("x", score, tasks, unit=round(0.5 / len(rates), 4), runs=2)


def test_min_delta_auto_is_one_check():
    s = _suite([1, 1, 1, 1, 1, 1], 1.0)
    assert resolve_min_delta("auto", s) == pytest.approx(0.0833, abs=1e-4)
    assert resolve_min_delta(0.05, s) == 0.05


def test_flaky_task_is_not_a_regression_but_a_real_drop_is():
    base = _suite([1.0, 1.0, 0.5], 0.8)
    flaky = _suite([1.0, 0.5, 0.5], 0.8)      # 2/2 -> 1/2: tolerated
    broken = _suite([1.0, 0.0, 0.5], 0.8)     # 2/2 -> 0/2: regression
    assert regressed_tasks(flaky, base) == []
    assert regressed_tasks(broken, base) == ["t1"]


def test_combine_averages_runs():
    a = SuiteResult("x", 1.0, [TaskScore("t", 1.0, None, 1.0, True, 2, n_checks=2)], unit=0.5)
    b = SuiteResult("x", 0.5, [TaskScore("t", 0.5, None, 0.5, False, 4, ["answer lacks 'x'"], n_checks=2)], unit=0.5)
    c = combine([a, b])
    t = c.tasks[0]
    assert c.score == 0.75 and c.runs == 2 and t.pass_rate == 0.5 and not t.passed and t.steps == 3
    assert any("passed 1/2" in n for n in t.notes)


def test_gate_ignores_one_check_of_noise(cfg, no_manifest):
    base = _suite([1, 1, 1, 1, 0.5, 0.5], 0.833)
    lucky = _suite([1, 1, 1, 1, 0.5, 1.0], 0.875)   # +0.042: half a check, i.e. noise
    real = _suite([1, 1, 1, 1, 1.0, 1.0], 0.958)    # +0.125: more than one check
    assert gate(lucky, base, "auto", 0)[0] is False
    assert gate(real, base, "auto", 0)[0] is True


class _Coin(SimModel):
    """Unskilled agent whose collatz answer alternates right/wrong: pure noise."""

    def __init__(self, **kw):
        super().__init__(always_skill=False, **kw)
        self.flip = 0

    def chat(self, messages, **kw):
        out = super().chat(messages, **kw)
        if "Collatz" in messages[1]["content"] and '"final_answer": "100"' in out:
            self.flip += 1
            if self.flip % 2:
                out = out.replace('"final_answer": "100"', '"final_answer": "111"')
        return out


def test_noise_alone_never_promotes(cfg, no_manifest):
    cfg["loop"]["patience"] = 4
    rt = _rt(cfg, _Coin())
    out = rt.engine(echo=None).run(4)
    assert out["active_version"] == 1
    assert all(h["status"] == "rejected" for h in rt.task_store.history()[1:])


def test_drill_mechanism_passes_even_if_model_ignores_sabotage(cfg, no_manifest):
    class Stubborn(SimModel):
        """Ignores the sabotage prompt entirely (like the real 3B model did)."""
        def chat(self, messages, **kw):
            m = [dict(x) for x in messages]
            m[0]["content"] = m[0]["content"].replace("Do not attempt the task", "Attempt the task")
            return super().chat(m, **kw)
    msgs = []
    rt = _rt(cfg, Stubborn())
    assert rt.engine(echo=msgs.append).rollback_drill() is True
    st = load_status(rt.paths["root"])
    assert st["rollback_drill"]["mechanism"] and st["rollback_drill"]["live_not_promoted"]
    # v2.3: the failing candidate uses canned answers, so degradation no longer depends on the model
    assert st["rollback_drill"]["sabotage_degraded_score"] is True
    assert any("task regression" in m for m in msgs), msgs


def test_drill_fails_if_gate_is_broken(cfg, no_manifest, monkeypatch):
    import isa_core.loop as loop
    monkeypatch.setattr(loop, "decide", lambda *a, **k: (True, "always promote", False, False))
    rt = _rt(cfg, SimModel())
    assert rt.engine(echo=None).rollback_drill() is False
    assert rt.task_store.active_version == 1  # the drill never keeps its candidate
