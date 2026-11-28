"""v2.8.0: group route of the gate extension (extend_group). The best group's own two-sample Fisher p can
continue a candidate past stage 1 and promote it below the OBF-spent alpha / G; the pooled route is unchanged."""
from isa_core.config import load_config
from isa_core.evaluator import combine, pass_counts
from isa_core.loop import (evaluate_until_decided, extended_gate, extension_cfg, fisher_ge, obf_alpha,
                           runs_from_counts, stat_gate)

from test_v270 import PCFG as P270, Seq, TASKS, V258, _rows

PCFG = dict(P270, extend_group=1, extend_group_continue_p=0.10, extend_group_alpha=0, extend_group_futility_p=0.30)
# measured v380 history (82 runs, key b-236a77b06737, 2026-11-01)
V380 = {"runs": 82, "passes": dict(zip(TASKS, [82, 79, 73, 53, 49, 47, 78, 82, 81, 20, 48, 55, 37, 43, 78]))}
# the readback family (v381, v396, v398, v402, v406 pooled, 40 runs): readback 52/80 vs 68/164, the rest ~v380
RBFAM = dict(zip(TASKS, [40, 39, 35, 29, 24, 16, 40, 40, 36, 17, 35, 30, 20, 18, 31]))


def _cand(passes: dict, runs: int):
    return combine(runs_from_counts("train", passes, runs))


def _scaled(passes: dict, src_runs: int, runs: int) -> dict:
    return {t: min(runs, round(k / src_runs * runs)) for t, k in passes.items()}


def test_extension_cfg_group_keys():
    e = extension_cfg(PCFG)
    assert e["group"] and e["g_continue_p"] == 0.10 and e["g_alpha"] == 0 and e["g_futility_p"] == 0.30
    assert not extension_cfg(P270)["group"]                                # off unless asked
    assert extension_cfg(dict(P270, extend_group=1, extend_futility_p=0.4))["g_futility_p"] == 0.4   # default = pooled
    assert int(load_config("linux")["promotion"].get("extend_group", 0)) == 0
    assert int(load_config("windows-testbed")["promotion"]["extend_group"]) == 1


def test_group_route_continues_the_measured_readback_family_where_the_pooled_route_stops():
    c = _cand(_scaled(RBFAM, 40, 8), 8)                                   # v406-like: readback 10/16, rest ~v380
    p, reason, reg, _ = stat_gate(c, V380, pooled_alpha=0.005, harm_min_runs=4)
    assert not p and not reg                                               # stage 1: insufficient gain
    p, reason, reg, cont = extended_gate(c, V380, P270)
    assert not cont and ">= 0.10" in reason                                # 2.7.0: suite p ~0.4 -> rejected
    p, reason, reg, cont = extended_gate(c, V380, PCFG)
    assert cont and "readback 10/16 vs 68/164" in reason and "< 0.10" in reason
    # a candidate whose best group is only at its own rate does not continue on the group route either
    same = _cand(_scaled(V380["passes"], 82, 8), 8)
    assert not extended_gate(same, V380, PCFG)[3]


def test_group_route_promotes_below_alpha_over_groups_with_obf_spending():
    # readback 0.80 (the v407 measure: 34/44) with the other groups at v380's rate, at 24 and 32 runs
    strong = {**_scaled(V380["passes"], 82, 32), "rb_letters": 22, "rb_lines5": 29}
    c = _cand(strong, 32)
    pg = fisher_ge(51, 64, 68, 164)
    assert pg < obf_alpha(0.01 / 5, 1.0) == obf_alpha(0.002, 1.0)
    p, reason, reg, cont = extended_gate(c, V380, PCFG)
    assert p and not cont and "improved (extended, group): readback 51/64 vs 68/164" in reason
    assert extended_gate(c, V380, P270)[0] is False                        # pooled route alone: suite p too high
    # at 12 of 32 runs the spent group alpha is ~1e-5: the same rate is not yet enough -> continues
    early = {**_scaled(V380["passes"], 82, 12), "rb_letters": 8, "rb_lines5": 11}
    p, reason, reg, cont = extended_gate(_cand(early, 12), V380, PCFG)
    assert not p and cont and "readback 19/24" in reason and "or readback <" in reason
    # explicit extend_group_alpha is used as given
    p2, reason2, _, _ = extended_gate(c, V380, dict(PCFG, extend_group_alpha=pg / 2))
    assert not p2 and "final look" in reason2 and "or readback <" in reason2


def test_group_route_futility_needs_both_routes_and_harm_still_wins():
    same = _cand(_scaled(V380["passes"], 82, 16), 16)                     # everything at the history's rate
    p, reason, reg, cont = extended_gate(same, V380, PCFG)
    assert not p and not cont and "futility" in reason
    # pooled p high but a group still promising (readback 0.70 at 16 runs): not futile under the group route
    rb = {**_scaled(V380["passes"], 82, 16), "rb_letters": 10, "rb_lines5": 13, "count_mixed": 6, "ar_digits2": 6}
    p, reason, reg, cont = extended_gate(_cand(rb, 16), V380, PCFG)
    assert not p and cont and "readback 23/32 vs 68/164" in reason
    assert "futility" in extended_gate(_cand(rb, 16), V380, P270)[1]       # the 2.7.0 gate stops here (suite p 0.36)
    harmed = {**rb, "fc_sum": 4, "fc_avg": 4, "fc_top3": 4}
    p, reason, reg, cont = extended_gate(_cand(harmed, 16), V380, PCFG)
    assert reg and not p and not cont


def test_evaluate_until_decided_group_route_end_to_end():
    rates = {t: V380["passes"][t] / 82 for t in TASKS}
    rates.update(rb_letters=0.72, rb_lines5=0.88)                          # readback 0.80 (v407's measure), rest v380
    promoted, group_reasons = 0, 0
    for seed in range(1, 13):
        ev = Seq(_rows(rates, 32, seed))
        cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V380, PCFG)
        assert ev.calls == cand.runs <= 32 and not prom
        promoted += bool(p)
        group_reasons += "group)" in reason
    assert promoted >= 6 and group_reasons >= 2                            # seeds 2, 4, 9 promote via the group route
    # with the group route off, this profile only promotes by stage-1 luck (suite lift ~+0.05: pooled p ~0.02 at 32)
    off = sum(bool(evaluate_until_decided(Seq(_rows(rates, 32, s)), {}, "train", None, V380, P270)[1][0])
              for s in range(1, 13))
    assert off < promoted


def test_group_route_does_not_change_stage1_or_the_pooled_promotion():
    strong = {t: 28 for t in TASKS}
    p, reason, reg, cont = extended_gate(_cand(strong, 28), V258, PCFG)
    assert p and reason.startswith("improved (extended): suite")           # pooled route wins first, same text
    for seed in range(1, 4):
        rows = _rows({t: V380["passes"][t] / 82 for t in TASKS}, 8, seed)
        a = evaluate_until_decided(Seq(rows), {}, "train", None, V380, dict(PCFG, extend_max_runs=0))
        b = evaluate_until_decided(Seq(rows), {}, "train", None, V380, dict(P270, extend_max_runs=0))
        assert pass_counts(a[0]) == pass_counts(b[0]) and a[1] == b[1]    # extension off: identical
