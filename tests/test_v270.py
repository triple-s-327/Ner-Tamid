"""v2.7.0: sequential extension of the promotion gate (stage 2: Fisher + O'Brien-Fleming spending up to
extend_max_runs) and `regate:` in a probe (seed-candidate re-gates a rejected version with its runs kept)."""
import json
from math import comb
from pathlib import Path

import pytest
import yaml

from isa_core import cli
from isa_core.config import load_config
from isa_core.evaluator import combine, pass_counts
from isa_core.loop import (CHECKPOINT, decide, evaluate_until_decided, extended_gate, extension_cfg,
                           fisher_ge, history_key, obf_alpha, runs_from_counts, stat_gate)
from isa_core.runtime import build_runtime

from conftest import SimModel

PCFG = {"repeats": 2, "max_repeats": 8, "alpha": 0.01, "harm_alpha": 0.05, "pooled_alpha": 0.005,
        "promising_p": 0.25, "harm_min_runs": 4, "extend_max_runs": 32, "extend_step": 4,
        "extend_continue_p": 0.10, "extend_futility_p": 0.30, "extend_alpha": 0.004}
TASKS = ["fc_sum", "fc_top3", "fc_avg", "count3", "count4", "count_mixed", "tr_total", "tr_max", "tr_count",
         "rb_letters", "rb_lines5", "st_lengths", "st_vowels3", "ar_digits2", "ar_collatz2"]
V258 = {"runs": 106, "passes": dict(zip(TASKS, [65, 74, 48, 20, 64, 4, 41, 89, 91, 20, 63, 50, 51, 35, 93]))}
V337 = dict(zip(TASKS, [1, 7, 2, 2, 7, 1, 6, 8, 6, 1, 7, 5, 5, 4, 8]))         # 8 runs, 70/120


def _cand(passes: dict, runs: int):
    return combine(runs_from_counts("train", passes, runs))


# -- statistics -------------------------------------------------------------------------------------
def test_fisher_ge_matches_hypergeometric_by_hand():
    # candidate 3/4 vs history 1/4: P(X >= 3 | 4 of 8 successes drawn into the candidate's 4 trials)
    want = (comb(4, 3) * comb(4, 1) + comb(4, 4) * comb(4, 0)) / comb(8, 4)
    assert fisher_ge(3, 4, 1, 4) == pytest.approx(want)
    assert fisher_ge(0, 5, 2, 9) == 1.0 and fisher_ge(5, 5, 0, 5) == pytest.approx(1 / comb(10, 5))
    assert fisher_ge(1, 0, 1, 4) == 1.0                                 # no trials: no evidence
    # the measured case: cause1 pooled 243/420 vs v258 808/1590 -> p just above 0.005 (handoff: 0.0065)
    assert 0.005 < fisher_ge(243, 420, 808, 1590) < 0.008


def test_obf_alpha_spends_almost_nothing_early_and_all_at_the_end():
    a = [obf_alpha(0.004, t) for t in (12 / 32, 16 / 32, 20 / 32, 24 / 32, 28 / 32, 1.0)]
    assert a == sorted(a) and a[-1] == pytest.approx(0.004)
    assert a[0] < 1e-4 and 0.0005 < a[3] < 0.002                       # ~1e-5 at 12 runs, ~0.0011 at 24
    assert obf_alpha(0.004, 5.0) == pytest.approx(0.004)               # t clipped to 1


def test_extension_cfg_off_by_default_and_on_for_the_testbed():
    assert not extension_cfg({"repeats": 2, "max_repeats": 8})["on"]
    assert not extension_cfg({"repeats": 2, "max_repeats": 8, "extend_max_runs": 8})["on"]
    base = load_config("linux")["promotion"]
    assert int(base.get("extend_max_runs", 0)) == 0
    win = load_config("windows-testbed")["promotion"]
    e = extension_cfg(win)
    assert e["on"] and e["max_runs"] == 32 and e["step"] == 4 and e["alpha"] == 0.004
    assert e["continue_p"] == 0.10 and e["futility_p"] == 0.30


# -- extended_gate ----------------------------------------------------------------------------------
def test_stage1_end_continue_decision_on_the_measured_seed():
    c = _cand(V337, 8)
    p, reason, reg, _ = stat_gate(c, V258, pooled_alpha=0.005, harm_min_runs=4)
    assert not p and not reg and "insufficient gain" in reason          # the old gate's verdict (p=0.061)
    p2, reason2, reg2, cont = extended_gate(c, V258, PCFG)
    assert not p2 and not reg2 and cont and "< 0.10" in reason2        # Fisher p ~0.07: continues


def test_extended_gate_promotes_only_below_the_spent_alpha():
    strong = {t: 28 for t in TASKS}                                    # 28/28 everywhere
    p, reason, reg, cont = extended_gate(_cand(strong, 28), V258, PCFG)
    assert p and not reg and not cont and "improved (extended)" in reason
    # a true 0.58 (vs 0.51) is NOT yet significant at 12 runs (alpha ~1e-5) and continues
    mid = {t: round(0.58 * 12) for t in TASKS}
    p, reason, reg, cont = extended_gate(_cand(mid, 12), V258, PCFG)
    assert not p and not reg and cont and reason.startswith("extended:")


def test_extended_gate_regression_futility_and_final_look():
    harmed = dict(V337, fc_sum=0, fc_avg=0, fc_top3=0)                 # filecalc 0/24 vs 0.59
    p, reason, reg, cont = extended_gate(_cand(harmed, 8), V258, PCFG)
    assert reg and not p and not cont and "task regression (extended)" in reason
    same = {t: round(V258["passes"][t] / 106 * 16) for t in TASKS}    # at the history's rate: futility
    p, reason, reg, cont = extended_gate(_cand(same, 16), V258, PCFG)
    assert not p and not reg and not cont and "futility" in reason
    slight = {t: min(32, round((V258["passes"][t] / 106 + 0.03) * 32)) for t in TASKS}
    p, reason, reg, cont = extended_gate(_cand(slight, 32), V258, PCFG)
    assert not p and not reg and not cont and "final look" in reason
    assert extended_gate(_cand(V337, 8), {"runs": 0, "passes": {}}, PCFG)[1] == "no baseline history"


# -- evaluate_until_decided ---------------------------------------------------------------------------
class Seq:
    """Evaluator that yields the given per-run pass vectors (dict task -> 0/1) one run at a time."""
    def __init__(self, rows):
        self.rows, self.calls = list(rows), 0

    def evaluate_runs(self, prompt, suite, repeats=1):
        out = []
        for _ in range(repeats):
            row = self.rows[self.calls % len(self.rows)]
            self.calls += 1
            out.append(runs_from_counts("train", row, 1)[0])
        return out


def _rows(rate_by_task: dict, n: int, seed: int = 1):
    """n runs drawn independently at the given per-task rates (a fixed seed only makes the TEST repeatable)."""
    import random
    rng = random.Random(seed)
    return [{t: int(rng.random() < r) for t, r in rate_by_task.items()} for _ in range(n)]


def _lift(d: float):
    return {t: min(1.0, V258["passes"][t] / 106 + d) for t in TASKS}


def test_extension_off_keeps_todays_behaviour():
    pcfg = dict(PCFG, extend_max_runs=0)
    for seed in range(1, 6):
        ev = Seq(_rows(_lift(0.07), 8, seed))
        cand, verdict = evaluate_until_decided(ev, {}, "train", None, V258, pcfg)
        assert cand.runs == ev.calls <= 8 and verdict == decide(cand, None, V258, pcfg)   # today's decision


def test_extension_continues_past_max_repeats_and_promotes_a_real_lift():
    recorded = []
    ev = Seq(_rows(_lift(0.20), 32, 3))
    cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V258, PCFG,
                                                          on_run=lambda r: recorded.append(pass_counts(r)))
    assert p and not prom and len(recorded) == cand.runs == ev.calls       # every run recorded once
    if cand.runs > 8:
        assert "improved (extended)" in reason and (cand.runs - 8) % 4 == 0 and cand.runs <= 32


def test_extension_promotes_a_real_lift_after_a_promising_stage_1():
    for seed in (1, 2, 7):
        prior = runs_from_counts("train", V337, 8)                         # stage 1 as measured: continues
        recorded = []
        ev = Seq(_rows(_lift(0.12), 32, seed))
        cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V258, PCFG, prior=prior,
                                                              on_run=lambda r: recorded.append(pass_counts(r)))
        assert p and not prom and "improved (extended)" in reason and "Fisher p=" in reason
        assert 12 <= cand.runs <= 32 and (cand.runs - 8) % 4 == 0 and len(recorded) == ev.calls == cand.runs - 8


def test_extension_stops_for_futility_after_a_promising_stage_1():
    prior = runs_from_counts("train", V337, 8)                             # the measured seed: continues at 8
    ev = Seq(_rows(_lift(0.0), 32, 2))                                     # then at the history's own rate
    cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V258, PCFG, prior=prior)
    assert not p and not prom and cand.runs in (12, 16, 20, 24, 28, 32) and ev.calls == cand.runs - 8
    assert "insufficient gain (extended" in reason or "task regression (extended)" in reason


def test_resume_mid_extension_goes_to_the_next_look():
    good = _lift(0.20)
    prior = runs_from_counts("train", {t: round(r * 14) for t, r in good.items()}, 14)   # killed at 14 runs
    ev = Seq(_rows(good, 32, 4))
    cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V258, PCFG, prior=prior)
    assert cand.runs >= 16 and ev.calls == cand.runs - 14 and (cand.runs - 8) % 4 == 0
    assert "(extended" in reason or "extended:" in reason


def test_resume_at_a_look_point_repeats_that_look_once():
    good = _lift(0.20)
    prior = runs_from_counts("train", {t: round(r * 12) for t, r in good.items()}, 12)   # killed right at 12
    ev = Seq(_rows(good, 32, 5))
    cand, verdict = evaluate_until_decided(ev, {}, "train", None, V258, PCFG, prior=prior)
    assert cand.runs == 12 or (cand.runs > 12 and (cand.runs - 8) % 4 == 0)


def test_stage1_regression_is_not_extended():
    bad = dict(V337, fc_sum=0, fc_avg=0, fc_top3=0)
    ev = Seq(_rows({t: v / 8 for t, v in bad.items()}, 8, 6))
    cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V258, PCFG)
    assert cand.runs <= 8 and ev.calls <= 8 and not p


# -- seed-candidate `regate:` ---------------------------------------------------------------------------
@pytest.fixture
def seeded_env(cfg, no_manifest, monkeypatch):
    cfg["promotion"]["min_history"] = 2
    rt = build_runtime(cfg, backend=SimModel())
    monkeypatch.setattr(cli, "_rt", lambda args: rt)
    probes = Path(rt.paths["root"]) / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    return rt, probes


def _seed(rt, name):
    return cli.main(["--platform", "linux", "--state", str(rt.paths["root"]), "seed-candidate", "--probe", name])


def _probe(probes, name, sp, **extra):
    (probes / f"{name}.yaml").write_text(yaml.safe_dump({"system_prompt": sp, **extra}), encoding="utf-8")


def test_regate_copies_the_rejected_versions_runs(seeded_env, capsys):
    rt, probes = seeded_env
    store, hkey = rt.task_store, history_key(rt.cfg)
    active = store.active_version
    old = store.save_candidate(dict(store.load(active), system_prompt="SKILL regate me"), parent=active, notes="{}")
    store.add_runs(old, "train", {"a": 3, "b": 5}, 8, hkey)
    store.reject(old, "insufficient gain: suite 8/16 vs 60/160, p=0.0610 (need < 0.0050)")
    _probe(probes, "again", "SKILL regate me")
    assert _seed(rt, "again") == 2 and "identical to v" in capsys.readouterr().err       # plain seed: refused
    _probe(probes, "again", "SKILL regate me", regate=old)
    assert _seed(rt, "again") == 0
    out = capsys.readouterr().out
    v = max(h["version"] for h in store.history())
    assert v != old and f"re-gate of v{old} with its 8 run(s) kept" in out
    assert store.run_history(v, "train", hkey) == {"code": hkey, "runs": 8, "passes": {"a": 3, "b": 5}}
    notes = json.loads(store.load(v)["notes"])
    assert notes["regate_of"] == old and notes["prior_runs"] == 8 and notes["mode"] == "seed"
    ck = json.loads((Path(rt.paths["root"]) / CHECKPOINT).read_text())
    assert ck["cand_v"] == v and ck["hkey"] == hkey
    assert next(h for h in store.history() if h["version"] == old)["status"] == "rejected"   # the record stays


def test_regate_refusals(seeded_env, capsys):
    rt, probes = seeded_env
    store, hkey = rt.task_store, history_key(rt.cfg)
    active = store.active_version
    _probe(probes, "nodup", "SKILL something new", regate=12345)
    assert _seed(rt, "nodup") == 2 and "must be a rejected version identical" in capsys.readouterr().err
    old = store.save_candidate(dict(store.load(active), system_prompt="SKILL harmed"), parent=active, notes="{}")
    store.reject(old, "task regression: fc 1/24 vs 60/100")
    _probe(probes, "harm", "SKILL harmed", regate=old)
    assert _seed(rt, "harm") == 2 and "rejected as a regression" in capsys.readouterr().err
    _probe(probes, "bad", "SKILL harmed", regate="x")
    assert _seed(rt, "bad") == 2 and "version number" in capsys.readouterr().err
    assert not (Path(rt.paths["root"]) / CHECKPOINT).exists()
