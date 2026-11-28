"""v2.8.8: time budget (loop.max_hours) with pause/resume that never changes a gate look, meta steps due by
the status count and resumable (pending candidate, reference runs one at a time, candidate checkpoint), and
the meta reply cap (META_MAX_TOKENS 1792, trim_to, unchanged test on canonical text)."""
from __future__ import annotations

import json

import pytest

import isa_core.loop as loop
import isa_core.meta as meta
from isa_core.config import load_config
from isa_core.evaluator import pass_counts
from isa_core.loop import (CHECKPOINT, DEFAULT_STATUS, MAX_PROMPT_CHARS, BudgetReached, StopRequested,
                           evaluate_until_decided, history_key, load_status, runs_from_counts, save_status)
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v270 import PCFG, TASKS, V258, Seq, _lift, _rows

LOOKS = {2, 4, 6, 8, 12, 16, 20, 24, 28, 32}       # repeats 2, max_repeats 8, extension step 4 up to 32


# -- evaluate_until_decided: a pause between runs changes nothing ----------------------------------------
def _uninterrupted(rows):
    rec = []
    cand, verdict = evaluate_until_decided(Seq(rows), {}, "train", None, V258, PCFG,
                                           on_run=lambda r: rec.append(pass_counts(r)))
    return cand.runs, verdict, len(rec)


def _paused_at(rows, stops):
    """Pause whenever the number of finished runs reaches the next value in `stops`, rebuild the prior from
    the recorded counts (as pending_candidate does) and continue with the following rows."""
    rec, stops = [], sorted(stops)
    while True:
        target = stops.pop(0) if stops else None
        prior = runs_from_counts("train", {t: sum(r[t] for r in rec) for t in TASKS}, len(rec)) if rec else []
        try:
            cand, verdict = evaluate_until_decided(
                Seq(rows[len(rec):] or rows), {}, "train", None, V258, PCFG, prior=prior,
                on_run=lambda r: rec.append(pass_counts(r)),
                should_pause=(lambda t=target: len(rec) >= t) if target is not None else None)
            return cand.runs, verdict, len(rec)
        except BudgetReached as e:
            assert len(rec) == target and f"{target} run(s) kept" in str(e)


@pytest.mark.parametrize("lift", [0.0, 0.05, 0.12, 0.20])
def test_pause_at_any_run_gives_the_same_verdict_and_run_count(lift):
    for seed in (1, 2, 3, 4):
        rows = _rows(_lift(lift), 32, seed)
        want = _uninterrupted(rows)
        for k in range(0, want[0] + 1):
            assert _paused_at(rows, [k]) == want, (lift, seed, k)
        assert _paused_at(rows, [1, 3, 5, 9, 13, 14, 27]) == want          # several pauses in one evaluation


def test_budget_is_a_stop_request_and_is_raised_before_a_run():
    assert issubclass(BudgetReached, StopRequested)
    ev = Seq(_rows(_lift(0.0), 32, 1))
    with pytest.raises(BudgetReached):
        evaluate_until_decided(ev, {}, "train", None, V258, PCFG, should_pause=lambda: True)
    assert ev.calls == 0                                                      # nothing was started


def test_resumed_stage_1_looks_only_at_scheduled_run_counts(monkeypatch):
    seen = []
    real_decide, real_ext = loop.decide, loop.extended_gate

    def decide(c, *a, **k):
        seen.append(c.runs)
        return real_decide(c, *a, **k)

    def ext(c, *a, **k):
        seen.append(c.runs)
        return real_ext(c, *a, **k)
    monkeypatch.setattr(loop, "decide", decide)
    monkeypatch.setattr(loop, "extended_gate", ext)
    for kept in (1, 3, 5, 7):                                 # killed or paused between two stage-1 looks
        for seed in (1, 2, 3):
            seen.clear()
            rows = _rows(_lift(0.12), 32, seed)
            prior = runs_from_counts("train", {t: sum(r[t] for r in rows[:kept]) for t in TASKS}, kept)
            cand, _ = evaluate_until_decided(Seq(rows[kept:]), {}, "train", None, V258, PCFG, prior=prior)
            assert seen and set(seen) <= LOOKS and min(seen) == kept + 1, (kept, seed, seen)
            assert cand.runs in LOOKS


# -- the loop's time budget -------------------------------------------------------------------------------
def _cfg(tmp_path, name, **loop_kw):
    c = load_config("linux", state_dir=str(tmp_path / name))
    c["evaluator"]["judge_weight"] = 0.3
    c["tools"]["web"] = False
    c["phase2"]["enabled"] = False
    c["promotion"].update(repeats=2, min_history=2, max_repeats=4)
    c["loop"].update(loop_kw)
    return c


def _counted(rt, monkeypatch):
    n = {"runs": 0}
    real = rt.evaluator.evaluate_runs

    def spy(prompt, suite, repeats=1):
        out = real(prompt, suite, repeats)
        n["runs"] += len(out)
        return out
    monkeypatch.setattr(rt.evaluator, "evaluate_runs", spy)
    return n


def _entry(store, v):
    return next(h for h in store.history() if h["version"] == v)


def test_budget_off_by_default_and_ten_hours_on_the_testbed():
    assert float(load_config("linux")["loop"]["max_hours"]) == 0
    assert float(load_config("android")["loop"]["max_hours"]) == 0
    wt = load_config("windows-testbed")
    assert 0 < float(wt["loop"]["max_hours"]) <= 10.5                # below the Windows runner's 12 h job cap
    assert wt["phase2"]["every"] == 3


def test_budget_mid_candidate_keeps_the_checkpoint_and_the_next_iterate_finishes_it(tmp_path, no_manifest, monkeypatch):
    # control: the same cycle without a budget
    crt = build_runtime(_cfg(tmp_path, "control"), backend=SimModel())
    crt.engine(echo=None).run(1)
    want = _entry(crt.task_store, 2)
    assert want["status"] in ("active", "rejected")

    cfg = _cfg(tmp_path, "paused", max_hours=1)
    rt = build_runtime(cfg, backend=SimModel())
    lines = []
    eng = rt.engine(echo=lines.append)
    n = _counted(rt, monkeypatch)
    eng.clock = lambda: 0.0 if n["runs"] < 3 else 1e9                 # 2 baseline runs + 1 candidate run, then time is up
    out = eng.run(3)
    assert out["cycles"] == 0 and n["runs"] == 3
    assert any("time budget (1 h) reached in cycle 1: candidate v2 checkpointed, 1 run(s) kept" in x for x in lines), lines
    assert not any(x.startswith("[cycle") for x in lines)             # no cycle line: nothing was decided
    assert (eng.root / CHECKPOINT).exists() and _entry(rt.task_store, 2)["status"] == "candidate"
    st = load_status(eng.root)
    assert st["clean_cycles"] == 0 and st["rejections"] == 0 and st["promotions"] == 0
    assert rt.task_store.run_history(2, "train", eng.hkey)["runs"] == 1

    rt2 = build_runtime(cfg, backend=SimModel())                      # the next iterate (real clock: no budget stop)
    lines2 = []
    eng2 = rt2.engine(echo=lines2.append)
    out2 = eng2.run(1)
    assert out2["cycles"] == 1 and any("resuming candidate v2 with 1 kept run(s)" in x for x in lines2)
    got = _entry(rt2.task_store, 2)
    assert got["status"] == want["status"] and got.get("reason") == want.get("reason")
    assert (rt2.task_store.run_history(2, "train", eng2.hkey)["runs"]
            == crt.task_store.run_history(2, "train", history_key(_cfg(tmp_path, "control")))["runs"])
    assert not (eng2.root / CHECKPOINT).exists() and load_status(eng2.root)["clean_cycles"] == 1


def test_budget_stops_before_the_next_cycle(tmp_path, no_manifest):
    rt = build_runtime(_cfg(tmp_path, "s", max_hours=2), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    eng.clock = lambda: 1e9 if any(x.startswith("[cycle 1]") for x in lines) else 0.0
    out = eng.run(4)
    assert out["cycles"] == 1 and lines[-1] == "[loop] time budget (2 h) reached; stopping before cycle 2"
    assert load_status(eng.root)["clean_cycles"] == 1 and not (eng.root / CHECKPOINT).exists()


def test_budget_stops_after_the_baseline_before_a_proposal(tmp_path, no_manifest, monkeypatch):
    rt = build_runtime(_cfg(tmp_path, "s", max_hours=2), backend=SimModel(always_skill=False))
    lines, calls = [], {"baseline": 0, "propose": 0}
    eng = rt.engine(echo=lines.append)
    real_base, real_prop = eng.baseline, eng.propose

    def base():
        r = real_base()
        calls["baseline"] += 1
        return r

    def prop(**kw):
        calls["propose"] += 1
        return real_prop(**kw)
    monkeypatch.setattr(eng, "baseline", base)
    monkeypatch.setattr(eng, "propose", prop)
    eng.clock = lambda: 1e9 if calls["baseline"] >= 2 else 0.0        # up once cycle 2's re-score is done
    out = eng.run(4)
    assert out["cycles"] == 1 and calls["propose"] == 1               # cycle 2 made no refiner call
    assert any("reached in cycle 2: before a new proposal" in x for x in lines), lines
    assert load_status(eng.root)["clean_cycles"] == 1 and not (eng.root / CHECKPOINT).exists()


def test_no_budget_means_no_time_checks(tmp_path, no_manifest):
    rt = build_runtime(_cfg(tmp_path, "s"), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    eng.clock = lambda: 1e12                                           # max_hours 0: the clock is never decisive
    out = eng.run(2)
    assert out["cycles"] == 2 and not any("time budget" in x for x in lines)


# -- meta step: due by the status count, across jobs ---------------------------------------------------------
def _meta_cfg(tmp_path, name, **loop_kw):
    c = _cfg(tmp_path, name, **loop_kw)
    c["phase2"].update(enabled=True, every=3, unlock_after_clean_cycles=1, unlock_after_candidate_cycles=0)
    return c


def _unlocked(eng, since):
    save_status(eng.root, {**DEFAULT_STATUS, "clean_cycles": 10, "candidate_cycles": 10,
                           "rollback_drill_passed": True, "cycles_since_meta": since})


def test_meta_step_is_due_by_the_status_count_not_by_the_job_cycle_number(tmp_path, no_manifest):
    rt = build_runtime(_meta_cfg(tmp_path, "m"), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    _unlocked(eng, 1)
    eng.run(1)                                                         # 2 cycles since the last meta step: not due
    assert not any(x.startswith("[meta]") for x in lines) and load_status(eng.root)["cycles_since_meta"] == 2
    lines.clear()
    rt.engine(echo=lines.append).run(1)                                # this job's cycle 1 is the 3rd: due
    kinds = [x.split("]")[0] + "]" for x in lines if x.startswith(("[cycle", "[meta]"))]
    assert kinds == ["[cycle 1]", "[meta]"], lines
    assert load_status(eng.root)["cycles_since_meta"] == 0


def test_a_due_meta_step_runs_first_in_the_next_iterate(tmp_path, no_manifest):
    rt = build_runtime(_meta_cfg(tmp_path, "m"), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    _unlocked(eng, 3)
    eng.run(1)
    kinds = [x.split("]")[0] + "]" for x in lines if x.startswith(("[cycle", "[meta]"))]
    assert kinds == ["[meta]", "[cycle 1]"], lines
    assert load_status(eng.root)["cycles_since_meta"] == 1


def test_meta_step_is_skipped_at_the_cycle_end_when_time_is_up_and_stays_due(tmp_path, no_manifest):
    rt = build_runtime(_meta_cfg(tmp_path, "m", max_hours=1), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    _unlocked(eng, 2)
    eng.clock = lambda: 1e9 if any(x.startswith("[cycle 1]") for x in lines) else 0.0
    eng.run(4)
    assert not any(x.startswith("[meta]") for x in lines) and "stopping before cycle 2" in lines[-1]
    assert load_status(eng.root)["cycles_since_meta"] == 3            # still due: first thing in the next iterate


def test_budget_inside_a_meta_step_ends_the_iterate_cleanly(tmp_path, no_manifest, monkeypatch):
    cfg = _meta_cfg(tmp_path, "m", max_hours=1)
    cfg["promotion"]["min_history"] = 4
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    _unlocked(eng, 3)
    n = _counted(rt, monkeypatch)
    eng.clock = lambda: 0.0 if n["runs"] < 6 else 1e9                 # 4 baseline runs (min_history 4) + 2 of the 4 reference runs
    out = eng.run(4)
    assert out["cycles"] == 0
    assert any("reached in the meta step: meta candidate v2 kept, 2 of 4 reference run(s) recorded" in x for x in lines), lines
    st = load_status(eng.root)
    assert st["cycles_since_meta"] == 3 and st["backend_halts"] == 0 and st["clean_cycles"] == 10
    assert _entry(rt.meta_store, 2)["status"] == "candidate"
    # the next iterate continues that candidate first, then runs its cycles
    lines2 = []
    rt2 = build_runtime(cfg, backend=SimModel(always_skill=False))
    rt2.engine(echo=lines2.append).run(1)
    assert any("[meta] continuing candidate v2" in x for x in lines2)
    assert _entry(rt2.meta_store, 2)["status"] in ("rejected", "active")
    assert len(rt2.meta_store.history()) == 2                         # no second proposal was made
    assert load_status(eng.root)["cycles_since_meta"] == 1


# -- MetaOptimizer.step: resumable -------------------------------------------------------------------------
def _mo(cfg, monkeypatch):
    cfg["promotion"].update(repeats=2, min_history=4, max_repeats=4)
    rt = build_runtime(cfg, backend=SimModel(always_skill=False))
    mo = meta.MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None)
    n = {"propose": 0, "produced": 0, "holdout": 0}

    def prop(current, events=None):
        n["propose"] += 1
        return current + "\nnew line"
    real_prod, real_runs = mo._produced, rt.evaluator.evaluate_runs

    def prod(*a, **k):
        n["produced"] += 1
        return real_prod(*a, **k)

    def runs(prompt, suite, repeats=1):
        out = real_runs(prompt, suite, repeats)
        n["holdout"] += len(out) if suite == "holdout" else 0
        return out
    monkeypatch.setattr(mo, "_propose_meta", prop)
    monkeypatch.setattr(mo, "_produced", prod)
    monkeypatch.setattr(rt.evaluator, "evaluate_runs", runs)
    base = rt.evaluator.evaluate(rt.task_store.load(), "train")
    hist = {"runs": 4, "passes": {t.id: 4 for t in base.tasks}}
    key = f"{history_key(cfg)}-t{rt.task_store.active_version}"
    return rt, mo, n, base, hist, key


def test_meta_step_paused_in_the_reference_runs_keeps_them_and_the_candidate(cfg, no_manifest, monkeypatch):
    rt, mo, n, base, hist, key = _mo(cfg, monkeypatch)
    with pytest.raises(BudgetReached, match="meta candidate v2 kept, 3 of 4 reference"):
        mo.step(base, hist, should_pause=lambda: n["holdout"] >= 3)
    assert rt.meta_store.run_history(1, "holdout", key)["runs"] == 3  # recorded one by one
    assert _entry(rt.meta_store, 2)["status"] == "candidate" and not mo._ck_path().exists()
    out = mo.step(base, hist)                                         # continues: no new proposal
    assert n["propose"] == 1 and len(rt.meta_store.history()) == 2 and out["new"] == 2
    assert rt.meta_store.run_history(1, "holdout", key)["runs"] == 5  # 3 kept + max(repeats, 4 - 3) = 2 more
    assert _entry(rt.meta_store, 2)["status"] in ("rejected", "active")


def test_meta_step_paused_in_the_candidate_runs_resumes_them(cfg, no_manifest, monkeypatch):
    rt, mo, n, base, hist, key = _mo(cfg, monkeypatch)
    with pytest.raises(BudgetReached, match="1 run"):
        mo.step(base, hist, should_pause=lambda: n["holdout"] >= 5)   # 4 reference runs + 1 candidate run
    ck = json.loads(mo._ck_path().read_text(encoding="utf-8"))
    assert ck["cand_v"] == 2 and ck["hkey"] == key and "system_prompt" in ck["prompt"]
    assert rt.meta_store.run_history(2, meta.CAND_SUITE, key)["runs"] == 1
    assert rt.meta_store.run_history(1, "holdout", key)["runs"] == 4
    produced_before = n["produced"]
    mo.step(base, hist)
    assert n["propose"] == 1 and n["produced"] == produced_before     # neither proposed nor produced again
    assert rt.meta_store.run_history(1, "holdout", key)["runs"] == 4  # no extra reference runs on resume
    assert rt.meta_store.run_history(2, "holdout", key)["runs"] == 0  # candidate runs never enter the reference pool
    assert rt.meta_store.run_history(2, meta.CAND_SUITE, key)["runs"] == n["holdout"] - 4 >= 2
    assert _entry(rt.meta_store, 2)["status"] in ("rejected", "active") and not mo._ck_path().exists()


def test_paused_and_uninterrupted_meta_steps_reach_the_same_verdict(tmp_path, no_manifest, monkeypatch):
    def one(name, pause_at):
        c = load_config("linux", state_dir=str(tmp_path / name))
        c["evaluator"]["judge_weight"] = 0.3
        c["tools"]["web"] = False
        rt, mo, n, base, hist, key = _mo(c, monkeypatch)
        if pause_at:
            with pytest.raises(BudgetReached):
                mo.step(base, hist, should_pause=lambda: n["holdout"] >= pause_at)
        mo.step(base, hist)
        e = _entry(rt.meta_store, 2)
        return e["status"], e.get("reason"), rt.meta_store.run_history(2, meta.CAND_SUITE, key)["runs"]
    want = one("a", 0)
    assert one("b", 5) == want and one("c", 4) == want


def test_checkpoint_of_another_task_prompt_is_not_reused(cfg, no_manifest, monkeypatch):
    rt, mo, n, base, hist, key = _mo(cfg, monkeypatch)
    with pytest.raises(BudgetReached):
        mo.step(base, hist, should_pause=lambda: n["holdout"] >= 5)
    ck = json.loads(mo._ck_path().read_text(encoding="utf-8"))
    ck["hkey"] = "other-key-t9"
    mo._ck_path().write_text(json.dumps(ck), encoding="utf-8")
    before = n["produced"]
    mo.step(base, hist)
    assert n["propose"] == 1 and n["produced"] == before + 2           # reference and candidate produced afresh
    assert _entry(rt.meta_store, 2)["status"] in ("rejected", "active") and not mo._ck_path().exists()


def test_pending_candidate_without_a_file_is_closed_and_a_new_one_proposed(cfg, no_manifest, monkeypatch):
    rt, mo, n, base, hist, key = _mo(cfg, monkeypatch)
    v = rt.meta_store.save_candidate({"instructions": "orphan"}, parent=rt.meta_store.active_version)
    rt.meta_store._path(v).unlink()
    out = mo.step(base, hist)
    assert _entry(rt.meta_store, v)["status"] == "rejected" and n["propose"] == 1 and out["new"] == v + 1


# -- meta reply clean-up -------------------------------------------------------------------------------------
class _Reply:
    def __init__(self, raw, finish):
        self.raw, self.last_finish = raw, finish

    def chat(self, messages, **kw):
        self.kw = kw
        return self.raw


def _proposer(cfg, raw, finish):
    rt = build_runtime(cfg, backend=SimModel())
    be = _Reply(raw, finish)
    mo = meta.MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None,
                            refiner_backend=be)
    return mo, be, rt.meta_store.load()["instructions"]


def test_trim_to_drops_whole_sentences_from_the_end():
    text = "Rule one. Rule two.\n\n- Bullet three. Bullet four is long."
    assert meta.trim_to(text, 1000) == text
    assert meta.trim_to(text, len(text) - 1) == "Rule one. Rule two.\n\n- Bullet three."
    assert meta.trim_to(text, 25) == "Rule one. Rule two."
    assert meta.trim_to(text, 12) == "Rule one."
    assert meta.trim_to("One sentence with no end that is far too long", 10) == ""


def test_cut_off_meta_reply_gives_a_complete_text_within_the_limit(cfg, no_manifest):
    mo0, _, current = _proposer(cfg, "", "stop")
    extra = " ".join(f"Added rule number {i} tells the agent to check item {i} before answering." for i in range(400))
    raw = '{"instructions": ' + json.dumps(current + "\n\n" + extra)[:-1][:17000]      # cut mid-sentence, no closing quote
    mo, be, _ = _proposer(cfg, raw, "length")
    text = mo._propose_meta(current)
    assert text is not None and len(text) <= MAX_PROMPT_CHARS and len(text) > MAX_PROMPT_CHARS - 200
    assert text.startswith(current.strip()[:60]) and text.rstrip()[-1] in ".!?:)\"'"
    assert be.kw["max_tokens"] == meta.META_MAX_TOKENS == 1792


def test_reply_that_only_repeats_the_current_instructions_is_unchanged(cfg, no_manifest):
    mo0, _, current = _proposer(cfg, "", "stop")
    looped = current + "\n" + current.replace("\n", "\n\n") + "  \n" + current
    for raw, finish in ((json.dumps({"instructions": looped, "analysis": "x"}), "stop"),
                        ('{"instructions": ' + json.dumps(looped)[:-1], "length")):
        mo, _, _ = _proposer(cfg, raw, finish)
        assert mo._propose_meta(current) is None and mo.why == "instructions unchanged", (finish, mo.why)
