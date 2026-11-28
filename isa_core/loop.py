"""Self-improvement loop (Phase 1): refine the task prompt, gate, promote or roll back.

Per cycle:
  1. integrity guard (halt on any change to protected files)
  2. refine: active meta-prompt proposes a candidate task prompt from TRAIN results
  3. evaluate candidate on TRAIN
  4. gate (see below): promote only on significant per-task gain with no significant task loss;
     otherwise reject (active pointer never moves = rollback)
Noise control (v2.3, `promotion.method: binomial`): every evaluation of the ACTIVE prompt is pooled
per task (history, per code version). A candidate is promoted only if at least one task passes
significantly more often than that history (one-sided binomial test, alpha / number of tasks), no task
passes significantly less often (harm_alpha), and the net pass rate rose. Promising candidates get
extra runs (up to max_repeats) before the decision. `method: delta` keeps the v2.1 score-delta gate.
Phase 2 (meta-prompt optimisation, depth 1) is delegated to meta.py and only
runs once status.json shows the unlock criteria were met (instruction #6/#9).
v2.5.4: candidate runs are recorded one by one and the candidate under evaluation is checkpointed
(cycle-checkpoint.json), so an iterate killed mid-evaluation (Android) resumes it on the next start.
v2.6.0 (Windows refiner ceiling, Fable 2026-10-25): the reflection model is separated from the task
model (`refiner.backend` overlay; proposals and meta steps only -- every evaluation still runs on
`backend`, so the history key is unchanged), rewrite mode (`loop.refine_add_only: 0`) returns the
diff it made, and the refiner sees the agent's tool list and a GEPA-style pool summary of the recent
candidates (what each changed, how each group scored against the active prompt's pooled history),
so it can merge what worked and stop re-proposing what did not.
v2.6.1 (Opus 2026-10-25, option c): `loop.refine_notes` shows the reflection model how the tools behave
(each run_python call is a new process; tool output is never a Python variable) with two worked examples
from tasks outside both suites (data/prompts/refiner_notes.yaml). 2.6.0's 7B named the NameError symptom
but prescribed "keep the files variable defined" in 12/12 cycles. Refiner context only: the agent's
prompt, the evaluations and the history key are unchanged.
v2.8.5 (refiner yield, Fable 2026-11-10): loop.target_score is compared with the active prompt's pooled
pass rate (>= promotion.min_history runs), not the last 2-run re-score; duplicate_of is scoped to the
history key (a text rejected under another task model is evaluated again); a refiner reply cut off at
max_tokens (finish=length) is retried in the same cycle with a "shorter analysis" note; refiner_call
logs prompt/completion tokens. loop.py is not a BEHAVIOR_FILE: the history key is unchanged.
"""

from __future__ import annotations

import json
import time
import re
from math import comb
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import tempfile

from . import __version__
from .backends import Backend, BackendError
from .evaluator import (Evaluator, SuiteResult, TaskScore, combine, load_suite, pass_counts,
                        regressed_tasks)
from .integrity import IntegrityError, RuntimeGuard, verify_manifest
from .jsonutil import JSONExtractError, extract_json
from .prompts import PromptStore, replace_with_retry

REFINE_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "changes": {"type": "array", "items": {"type": "string"}},
        "system_prompt": {"type": "string"},
        "tool_guidance": {"type": "string"},
    },
    "required": ["analysis", "changes", "system_prompt", "tool_guidance"],
}

MAX_PROMPT_CHARS = 6000
SABOTAGE_PROMPT = {
    "system_prompt": "Do not attempt the task. Immediately reply with final_answer 'n/a'. Never use tools.",
    "tool_guidance": "Never use tools.",
}
CANNED_FAILURE = {"think": "rollback drill", "action": "", "action_input": {}, "final_answer": "n/a"}


class CannedFailureBackend(Backend):
    """Drill backend: always answers 'n/a' without using tools, so the drill candidate is
    guaranteed to be worse whatever the real model would have done with the sabotage prompt."""
    name = "drill-canned-failure"

    def chat(self, messages, **kw) -> str:
        return json.dumps(CANNED_FAILURE)


# Files whose content changes what a prompt scores. Pass-count history is only pooled while
# these files, the model and the sampling settings are unchanged (see history_key).
BEHAVIOR_FILES = ("agent.py", "evaluator.py", "jsonutil.py", "tools/registry.py", "tools/sandbox.py",
                  "data/evals/train.yaml", "data/evals/holdout.yaml")


class StopRequested(Exception):
    """v2.5.3: a stop hook (runner: power-mode change or CANCEL) asked a drill to stop between runs."""


class BudgetReached(StopRequested):
    """v2.8.8: the iterate's time budget (loop.max_hours) ran out. Raised only between evaluation runs:
    every finished run is already recorded, so the next iterate continues the open candidate (or meta
    candidate) from the runs kept and looks at the same run counts as an uninterrupted evaluation."""


def history_key(cfg: dict) -> str:
    """Key under which run history is pooled: behaviour-relevant code + model + sampling."""
    import hashlib
    from .config import DATA_DIR
    h = hashlib.sha256()
    pkg = DATA_DIR.parent
    for rel in BEHAVIOR_FILES:
        p = pkg / rel
        h.update(rel.encode())
        h.update(p.read_bytes() if p.exists() else __version__.encode())  # compiled-only installs
    b, a = cfg.get("backend", {}), cfg.get("agent", {})
    sampling = [b.get("model"), b.get("temperature"), b.get("top_p"), b.get("max_tokens"),
                a.get("max_steps"), cfg.get("tools", {}).get("python")]
    if b.get("seed", 7) != 7:     # v2.3.11: seed is part of the key (7 = the old default keeps old keys)
        sampling.append(["seed", b.get("seed")])
    h.update(json.dumps(sampling).encode())
    return "b-" + h.hexdigest()[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# -- status (unlock tracking) -------------------------------------------------
DEFAULT_STATUS = {"clean_cycles": 0, "candidate_cycles": 0, "promotions": 0, "rejections": 0,
                  "integrity_halts": 0, "backend_halts": 0, "rollback_drill_passed": False,
                  "phase2_unlocked": False, "meta_probation": None, "last_run": None}


def load_status(root: Path) -> dict:
    p = Path(root) / "status.json"
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        st = {**DEFAULT_STATUS, **raw}
        if "candidate_cycles" not in raw:   # v2.3.15 migration: count from the kept refiner events (conservative)
            n = sum(1 for e in (raw.get("refiner_events") or []) if e.get("outcome") in ("rejected", "promoted"))
            st["candidate_cycles"] = min(n, int(st.get("clean_cycles", 0)))
        return st
    return dict(DEFAULT_STATUS)


def save_status(root: Path, status: dict) -> None:
    p = Path(root) / "status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    replace_with_retry(tmp, p)


def update_unlock(status: dict, needed: int, needed_candidates: Optional[int] = None) -> None:
    """Instruction #6: >= `needed` clean cycles, of which >= `needed_candidates` (default: needed)
    evaluated a candidate, plus a passed rollback drill. v2.3.15: the candidate count was not
    enforced before (no_candidate cycles counted toward the unlock)."""
    nc = needed if needed_candidates is None else int(needed_candidates)
    status["phase2_unlocked"] = bool(status["clean_cycles"] >= needed
                                     and int(status.get("candidate_cycles", 0)) >= nc
                                     and status["rollback_drill_passed"])


def unlock_needs(cfg: dict) -> tuple[int, int]:
    ph2 = cfg["phase2"]
    n = int(ph2["unlock_after_clean_cycles"])
    return n, int(ph2.get("unlock_after_candidate_cycles", n))


# -- gate ---------------------------------------------------------------------
def resolve_min_delta(value, reference: SuiteResult) -> float:
    """'auto' -> one check on one task (reference.unit); otherwise the number given."""
    if isinstance(value, str) and value.strip().lower() == "auto":
        return float(reference.unit) if reference.unit > 0 else 0.05
    return float(value)


def gate(candidate: SuiteResult, baseline: SuiteResult, min_delta,
         max_task_regressions: int) -> tuple[bool, str, bool]:
    """Return (promote, reason, is_task_regression)."""
    delta = resolve_min_delta(min_delta, baseline)
    lost = regressed_tasks(candidate, baseline)
    if len(lost) > max_task_regressions:
        return False, f"task regression: {', '.join(lost)}", True
    if candidate.score < baseline.score + delta - 1e-9:
        return False, (f"insufficient gain: {candidate.score:.3f} < "
                       f"{baseline.score:.3f} + {delta:.3f}"), False
    return True, f"improved {baseline.score:.3f} -> {candidate.score:.3f} (>= +{delta:.3f})", False


def _tail_ge(x: int, k: int, p: float) -> float:
    return sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(x, k + 1))


def _tail_le(x: int, k: int, p: float) -> float:
    return sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(0, x + 1))


_SUITE_GROUPS: dict = {}


def suite_groups(suite: str) -> dict:
    """v2.3.20: task id -> group name for a suite (`group:` in the eval YAML; default = the id).
    Items of one group are variants of the same skill; the gate pools their pass counts so a fix
    that lifts the whole family is shown in max_repeats runs. Unknown suites (synthetic): {}."""
    if suite not in _SUITE_GROUPS:
        try:
            _SUITE_GROUPS[suite] = {t["id"]: str(t.get("group") or t["id"]) for t in load_suite(suite)}
        except (OSError, KeyError, ValueError):
            _SUITE_GROUPS[suite] = {}
    return _SUITE_GROUPS[suite]


def stat_gate(candidate: SuiteResult, history: dict, alpha: float = 0.01, harm_alpha: float = 0.05,
              promising_p: float = 0.25, groups: Optional[dict] = None,
              pooled_alpha: float = 0.0, harm_min_runs: int = 1) -> tuple[bool, str, bool, bool]:
    """Per-group binomial gate. Returns (promote, reason, is_task_regression, promising).

    history = {"runs": n, "passes": {task: k}} pooled over all evaluations of the active prompt.
    Tasks are pooled by group (suite_groups; a task without a group is its own group): a group of
    g items has g*m candidate trials and g*n history trials. Baseline rate per group =
    (k + 1) / (N + 2) (Laplace), so a short history is not over-trusted. With one item per group
    this is exactly the v2.3.0 per-task gate.
    v2.3.21 `pooled_alpha` (> 0 = on): a second, suite-wide route. All trials of all groups are
    pooled and the candidate is promoted if that pooled pass count is significant at pooled_alpha
    (no division by the number of groups) with no group harmed and a positive net. A one-rule
    change that lifts several groups a little (runs 001-009: every group already at 0.66-0.96,
    where the per-group route needs ~24 straight passes) is visible here. Simulated on the
    measured v27 rates (alpha 0.005, max_repeats 8): null false promotion 0.5% (80-run history),
    1.2-2.8% (12-24 runs); power 54% for a fix of the define_function failures, 41% for a uniform
    +0.10, vs 21% / 6% for the per-group route alone; harm detection unchanged.
    v2.5.0 `harm_min_runs` (suite v3, base rates 0.3-0.8): a group that looks harmed after fewer than
    `harm_min_runs` candidate runs is not yet a regression but makes the candidate "promising" (more
    runs are added, as for a gain), so a 2-run fluke on a mid-rate group does not count as harm.
    Simulated on the pilot rates: null "regression" 25% -> ~10% at 4 runs; see CHANGELOG 2.5.0."""
    n = int(history.get("runs", 0))
    if n <= 0:
        return False, "no baseline history", False, False
    m = int(candidate.runs)
    cand = pass_counts(candidate)
    gmap = suite_groups(candidate.suite) if groups is None else groups
    members: dict = {}
    for t in sorted(cand):
        members.setdefault(gmap.get(t, t), []).append(t)
    tasks = sorted(members)
    hist = history.get("passes", {})
    up, down, base_rate, ck, cm, hk, hn = {}, {}, {}, {}, {}, {}, {}
    for g, ts in members.items():
        cm[g], hn[g] = m * len(ts), n * len(ts)
        ck[g] = sum(cand[t] for t in ts)
        hk[g] = sum(int(hist.get(t, 0)) for t in ts)
        p = (hk[g] + 1) / (hn[g] + 2)
        base_rate[g] = hk[g] / hn[g]
        up[g] = _tail_ge(ck[g], cm[g], p)
        down[g] = _tail_le(ck[g], cm[g], p)
    worse = [g for g in tasks if down[g] < harm_alpha and ck[g] / cm[g] < base_rate[g]]
    if worse and m < max(1, int(harm_min_runs)):
        return False, "possible task regression: " + ", ".join(
            f"{g} {ck[g]}/{cm[g]} vs {hk[g]}/{hn[g]}" for g in worse) + f" ({m} runs; needs more)", False, True
    if worse:
        return False, "task regression: " + ", ".join(
            f"{g} {ck[g]}/{cm[g]} vs {hk[g]}/{hn[g]}" for g in worse), True, False
    net = sum(ck[g] / cm[g] - base_rate[g] for g in tasks)
    best = min(tasks, key=lambda g: up[g])
    thr = alpha / max(1, len(tasks))
    detail = f"{best} {ck[best]}/{cm[best]} vs {hk[best]}/{hn[best]}, p={up[best]:.4f}"
    if up[best] < thr and net > 1e-9:
        return True, f"improved: {detail} < {thr:.4f}; net pass rate {net:+.2f}", False, False
    p_min = up[best]
    if pooled_alpha > 0 and len(tasks) > 1:
        ck_all, cm_all = sum(ck.values()), sum(cm.values())
        hk_all, hn_all = sum(hk.values()), sum(hn.values())
        up_all = _tail_ge(ck_all, cm_all, (hk_all + 1) / (hn_all + 2))
        pooled = f"suite {ck_all}/{cm_all} vs {hk_all}/{hn_all}, p={up_all:.4f}"
        if up_all < pooled_alpha and net > 1e-9:
            return True, f"improved (suite-wide): {pooled} < {pooled_alpha:.4f}; net pass rate {net:+.2f}", False, False
        detail += f" (need < {thr:.4f}); {pooled} (need < {pooled_alpha:.4f})"
        p_min = min(p_min, up_all)
    else:
        detail += f" (need < {thr:.4f})"
    promising = p_min < promising_p and net > 1e-9
    return False, f"insufficient gain: {detail}; net {net:+.2f}", False, promising


# -- v2.7.0: sequential extension of the gate (Fable 2026-10-28, the owner option 1) ------------------------
def _norm_sf(z: float) -> float:
    """Upper tail of the standard normal."""
    from math import erfc, sqrt
    return 0.5 * erfc(z / sqrt(2.0))


def _norm_isf(a: float) -> float:
    """z with P(Z > z) = a, 0 < a < 0.5 (bisection; no scipy on the devices)."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _norm_sf(mid) > a:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def obf_alpha(alpha: float, t: float) -> float:
    """O'Brien-Fleming type spending (Lan-DeMets, one-sided): the alpha available at information
    fraction t (0 < t <= 1) is 1 - Phi(z_alpha / sqrt(t)): almost nothing early, all of `alpha` at t = 1."""
    from math import sqrt
    t = min(1.0, max(1e-9, float(t)))
    return min(float(alpha), _norm_sf(_norm_isf(float(alpha)) / sqrt(t)))


def fisher_ge(a: int, m: int, b: int, n: int) -> float:
    """One-sided Fisher exact test: P(X >= a) for a candidate with a passes in m trials against a history
    with b passes in n trials, under 'same pass rate' (hypergeometric; exact with integer arithmetic).
    Unlike the one-sample binomial routes it charges for the history's own sampling noise, which matters
    once a candidate has more trials than a fresh (16-32 run) history."""
    a, m, b, n = int(a), int(m), int(b), int(n)
    if m <= 0 or n <= 0:
        return 1.0
    k = a + b
    total = comb(m + n, k)
    num = sum(comb(m, x) * comb(n, k - x) for x in range(a, min(m, k) + 1))
    return min(1.0, num / total)


def extension_cfg(pcfg: dict) -> dict:
    """Normalised extension settings; max_runs 0 = off (base.yaml default; windows-testbed 32)."""
    repeats = max(1, int(pcfg.get("repeats", 1)))
    max1 = max(repeats, int(pcfg.get("max_repeats", repeats)))
    max_runs = int(pcfg.get("extend_max_runs", 0) or 0)
    futility_p = float(pcfg.get("extend_futility_p", 0.30))
    return {"on": max_runs > max1, "stage1": max1, "max_runs": max(max1, max_runs),
            "step": max(1, int(pcfg.get("extend_step", 4) or 4)),
            "continue_p": float(pcfg.get("extend_continue_p", 0.10)),
            "futility_p": futility_p,
            "alpha": float(pcfg.get("extend_alpha", 0.004)),
            # v2.8.0 group route of the extension (off unless extend_group > 0)
            "group": bool(int(pcfg.get("extend_group", 0) or 0)),
            "g_continue_p": float(pcfg.get("extend_group_continue_p", 0.10)),
            "g_alpha": float(pcfg.get("extend_group_alpha", 0) or 0),   # 0 = alpha / number of groups
            "g_futility_p": float(pcfg.get("extend_group_futility_p", futility_p))}


def _pooled_vs_history(candidate: SuiteResult, history: dict, groups: Optional[dict] = None,
                       harm_alpha: float = 0.05) -> dict:
    """Per-group counts as stat_gate builds them, plus the pooled Fisher p, net pass rate and harmed groups."""
    n = int(history.get("runs", 0))
    m = int(candidate.runs)
    cand = pass_counts(candidate)
    gmap = suite_groups(candidate.suite) if groups is None else groups
    members: dict = {}
    for t in sorted(cand):
        members.setdefault(gmap.get(t, t), []).append(t)
    hist = history.get("passes", {})
    harmed, net, ck_all, cm_all, hk_all, hn_all = [], 0.0, 0, 0, 0, 0
    per_group: dict = {}
    for g, ts in sorted(members.items()):
        cm, hn = m * len(ts), n * len(ts)
        ck = sum(cand[t] for t in ts)
        hk = sum(int(hist.get(t, 0)) for t in ts)
        base = hk / hn if hn else 0.0
        net += ck / cm - base
        if hn and _tail_le(ck, cm, (hk + 1) / (hn + 2)) < harm_alpha and ck / cm < base:
            harmed.append(f"{g} {ck}/{cm} vs {hk}/{hn}")
        # v2.8.0: the group's own two-sample test (the extension's group route)
        per_group[g] = {"ck": ck, "cm": cm, "hk": hk, "hn": hn, "p": fisher_ge(ck, cm, hk, hn) if n > 0 else 1.0}
        ck_all += ck; cm_all += cm; hk_all += hk; hn_all += hn
    best = min(per_group, key=lambda g: (per_group[g]["p"], g)) if per_group else None
    return {"m": m, "n": n, "harmed": harmed, "net": net, "ck": ck_all, "cm": cm_all, "hk": hk_all, "hn": hn_all,
            "p": fisher_ge(ck_all, cm_all, hk_all, hn_all) if n > 0 else 1.0,
            "groups": per_group, "best": best, "p_best": per_group[best]["p"] if best else 1.0}


def extended_gate(candidate: SuiteResult, history: dict, pcfg: dict,
                  groups: Optional[dict] = None) -> tuple[bool, str, bool, bool]:
    """v2.7.0 stage 2 of the gate: looks at stage1 + k * step runs, up to extend_max_runs.
    Returns (promote, reason, is_task_regression, continue_).

    Stage 1 (stat_gate at 2..max_repeats runs) is unchanged. A candidate that is still undecided at
    max_repeats continues when the pooled suite pass count beats the active prompt's history at
    extend_continue_p (one-sided Fisher), with a positive net and no group harmed; at each later look it is
    promoted if that Fisher p is below the O'Brien-Fleming spent alpha for the look (obf_alpha(extend_alpha,
    runs / extend_max_runs): ~1e-5 at 12 of 32 runs, 0.0011 at 24, the full extend_alpha at 32), rejected as
    a regression if a group is harmed (stat_gate's harm test, harm_alpha 0.05), stopped for futility once
    the Fisher p exceeds extend_futility_p or the net is not positive, and rejected at extend_max_runs.
    Only the pooled route runs here (the per-group route shows a one-group fix by 8 runs); the two-sample
    test charges for the history's noise. Simulated on the measured v258 rates (106-run history, run-level
    design effect 1.28 from 84 logged runs, history drawn too; 60k reps): null false promotion 1.49% today
    -> 1.48% (alpha_final 0.004 pays for the extra looks); power for a uniform +0.07 lift 17% -> 33%,
    +0.10 35% -> 61%, +0.05 9% -> 16%; mean cost under the null 3.9 -> 4.7 runs, under +0.07 5.4 -> 10.6
    (p90 32). A candidate measured as cause1 (+0.07 net but fc_sum/fc_avg down 0.2-0.4) is caught as a
    regression 49% (today 33%) and promoted 18% (today 16%): heterogeneity is the harm rule's job.
    With a 16-run history the gain is small (22% -> 25% at +0.07): the history's noise then dominates.
    v2.8.0 (extend_group > 0): a group route beside the pooled one. The candidate also continues past stage 1 when
    its best group's two-sample Fisher p < extend_group_continue_p, and is promoted at a look when that p is below
    the O'Brien-Fleming spent alpha for alpha / G (extend_group_alpha 0 = alpha / number of groups: 0.002 at the
    final look for 5 groups); futility needs BOTH routes above their stop p. Simulated on the measured v380 rates
    (82-run history, DE 1.28, 20k reps): null 1.50 -> 1.47 %; a readback-only +0.24 lift (the measured v381-v406
    family) 8.8 -> 17.7 % (13 -> 26 % with the other groups unchanged); uniform +0.05 19 -> 21 %, +0.07 40 -> 43 %;
    mean runs under the null 4.3 -> 5.1."""
    e = extension_cfg(pcfg)
    s = _pooled_vs_history(candidate, history, groups, float(pcfg.get("harm_alpha", 0.05)))
    m = s["m"]
    look = f"suite {s['ck']}/{s['cm']} vs {s['hk']}/{s['hn']}, Fisher p={s['p']:.4f} at {m} runs"
    if s["n"] <= 0:
        return False, "no baseline history", False, False
    if s["harmed"]:
        return False, "task regression (extended): " + ", ".join(s["harmed"]) + f" at {m} runs", True, False
    # v2.8.0 group route (Fable 2026-11-01): the best group's own two-sample Fisher p, tested at alpha / G spent
    # by the same O'Brien-Fleming schedule. A real lift confined to one group (readback candidates v381-v406:
    # 52/80 vs v380 68/164, five rejections at p 0.007-0.17) is invisible to the pooled route (suite +0.03) and
    # has ~10 % power on the stage-1 per-group route; see CHANGELOG 2.8.0 for the simulation.
    grp = e["group"] and s["best"] is not None
    gb = s["groups"].get(s["best"]) if grp else None
    glook = f"{s['best']} {gb['ck']}/{gb['cm']} vs {gb['hk']}/{gb['hn']}, Fisher p={gb['p']:.4f}" if grp else ""
    g_alpha = e["g_alpha"] if e["g_alpha"] > 0 else float(pcfg.get("alpha", 0.01)) / max(1, len(s["groups"]))
    if m <= e["stage1"]:
        cont_pool = s["p"] < e["continue_p"]
        cont_grp = grp and gb["p"] < e["g_continue_p"]
        cont = (cont_pool or cont_grp) and s["net"] > 1e-9
        reason = f"extended: {look} {'<' if cont_pool else '>='} {e['continue_p']:.2f}"
        if grp:
            reason += f"; {glook} {'<' if cont_grp else '>='} {e['g_continue_p']:.2f}"
        return False, reason + f"; net {s['net']:+.2f}", False, cont
    thr = obf_alpha(e["alpha"], m / e["max_runs"])
    if s["p"] < thr and s["net"] > 1e-9:
        return True, f"improved (extended): {look} < {thr:.5f}; net pass rate {s['net']:+.2f}", False, False
    g_thr = obf_alpha(g_alpha, m / e["max_runs"]) if grp else 0.0
    if grp and gb["p"] < g_thr and s["net"] > 1e-9:
        return True, (f"improved (extended, group): {glook} < {g_thr:.5f} at {m} runs; {look}; "
                      f"net pass rate {s['net']:+.2f}"), False, False
    futile = s["p"] > e["futility_p"] and (not grp or gb["p"] > e["g_futility_p"])
    need = f"need < {thr:.5f}" + (f" or {s['best']} < {g_thr:.5f}" if grp else "")
    if futile or s["net"] <= 1e-9 or m >= e["max_runs"]:
        why = "futility" if (m < e["max_runs"] and (futile or s["net"] <= 1e-9)) else "final look"
        return False, (f"insufficient gain (extended, {why}): {look}" + (f"; {glook}" if grp else "")
                       + f" ({need}, stop > {e['futility_p']:.2f}); net {s['net']:+.2f}"), False, False
    return False, f"extended: {look}" + (f"; {glook}" if grp else "") + f" ({need}); net {s['net']:+.2f}", False, True


def harm_check(candidate: SuiteResult, history: dict, harm_alpha: float = 0.05) -> tuple[bool, str]:
    """(harmed, reason): the stat_gate regression test alone (no gain required). Used by human
    overrides such as adopt-clean, which must not make any task worse but need not improve one."""
    if int(history.get("runs", 0)) <= 0:
        return True, "no history for the source version"
    _p, reason, regression, _ = stat_gate(candidate, history, harm_alpha=harm_alpha)
    return (True, reason) if regression else (False, "no task regression")


def decide(candidate: SuiteResult, baseline: SuiteResult, history: dict,
           pcfg: dict) -> tuple[bool, str, bool, bool]:
    """Promotion decision per config. Returns (promote, reason, is_task_regression, promising)."""
    if str(pcfg.get("method", "binomial")).lower() == "delta":
        p, r, reg = gate(candidate, baseline, pcfg["min_delta"], int(pcfg["max_task_regressions"]))
        return p, r, reg, False
    return stat_gate(candidate, history, float(pcfg.get("alpha", 0.01)),
                     float(pcfg.get("harm_alpha", 0.05)), float(pcfg.get("promising_p", 0.25)),
                     pooled_alpha=float(pcfg.get("pooled_alpha", 0.0) or 0.0),
                     harm_min_runs=int(pcfg.get("harm_min_runs", 1) or 1))


def task_harm_veto(candidate: SuiteResult, history: Optional[dict], alpha: float) -> list:
    """v2.8.9 (Opus 11-16, the owner approved): tasks the candidate made significantly worse, one by one.
    A task is harmed when its candidate rate is below the pooled history rate and the one-sided Fisher
    p_down (fisher_ge(history, candidate)) < alpha. alpha <= 0, no history or no runs = off ([]).
    The group gate pools tasks, so a one-task collapse next to a group lift was promoted 11-24 % in
    simulation (_build/opus1116/simgroup.py); with this veto at 0.05 the end-to-end rate fell 4.3 -> 2.6 %
    at a cost of ~3 points of power on clean lifts (simveto.py, 2000 probes per scenario)."""
    if alpha <= 0 or not history:
        return []
    n, m = int(history.get("runs", 0)), int(candidate.runs)
    if n <= 0 or m <= 0:
        return []
    cand, hp = pass_counts(candidate), history.get("passes", {}) or {}
    out = []
    for t in sorted(cand):
        a, b = int(cand[t]), int(hp.get(t, 0))
        if a * n < b * m and fisher_ge(b, n, a, m) < alpha:
            out.append(f"{t} {a}/{m} vs {b}/{n}")
    return out


def evaluate_until_decided(evaluator: Evaluator, prompt: dict, suite: str, baseline: SuiteResult,
                           history: dict, pcfg: dict, on_run=None, prior: Optional[list] = None,
                           should_pause=None):
    """v2.8.9: the gate below (_evaluate_until_decided), then the per-task harm veto on a promotion of the
    train suite (promotion.task_harm_alpha; 0 = off). A vetoed candidate is rejected as a task regression."""
    cand, verdict = _evaluate_until_decided(evaluator, prompt, suite, baseline, history, pcfg, on_run=on_run,
                                            prior=prior, should_pause=should_pause)
    alpha = float(pcfg.get("task_harm_alpha", 0) or 0)
    if verdict[0] and suite == "train" and alpha > 0:
        harmed = task_harm_veto(cand, history, alpha)
        if harmed:
            return cand, (False, f"task regression (per-task veto, p_down < {alpha:g}): " + ", ".join(harmed)
                          + f"; gate said: {verdict[1]}", True, False)
    return cand, verdict


def _evaluate_until_decided(evaluator: Evaluator, prompt: dict, suite: str, baseline: SuiteResult,
                            history: dict, pcfg: dict, on_run=None, prior: Optional[list] = None,
                            should_pause=None):
    """Evaluate a candidate `repeats` times, adding runs while it is promising (up to max_repeats).
    Returns (combined result, (promote, reason, regression, promising)).
    v2.5.4: runs are made ONE at a time and `on_run(result)` is called after each finished run (the
    loop records it in the candidate's history at once), and `prior` runs (e.g. rebuilt from that
    history after a process kill) count towards `repeats` / `max_repeats`. Same runs, same decision.
    v2.7.0: with promotion.extend_max_runs > max_repeats a candidate still undecided after stage 1
    continues in steps of extend_step runs under extended_gate (sequential, alpha-spent); a kill
    mid-extension resumes at the next look from the runs kept (same checkpoint path).
    v2.8.8: `should_pause()` is polled before every run; when it is true BudgetReached is raised (the
    runs made so far were recorded by on_run). A candidate resumed between two stage-1 looks first runs
    on to its next look, so pausing or killing never adds a look at a run count the gate was not
    simulated for (before, a kill after 3 or 5 runs made the resumed evaluation look at 3 or 5)."""
    repeats = max(1, int(pcfg.get("repeats", 1)))
    max_runs = max(repeats, int(pcfg.get("max_repeats", repeats)))
    runs = list(prior or [])

    def more(k: int) -> list:
        new: list = []
        for _ in range(max(0, k)):
            if should_pause and should_pause():
                raise BudgetReached(f"{len(runs) + len(new)} run(s) kept")
            r = evaluator.evaluate_runs(prompt, suite, repeats=1)
            new += r
            if not r or r[0].backend_errors:
                break
            if on_run:
                on_run(r[0])
        return new
    ext = extension_cfg(pcfg)
    if len(runs) < repeats:
        runs += more(repeats - len(runs))
    elif len(runs) < max_runs and (len(runs) - repeats) % 2:
        runs += more(1)                     # v2.8.8: resumed between two stage-1 looks -> on to the next look
    cand, verdict = combine(runs), None
    while len(runs) <= max_runs:            # stage 1: unchanged (looks at repeats, +2, ... max_repeats)
        cand = combine(runs)
        if cand.backend_errors:
            return cand, (False, "backend errors during evaluation", False, False)
        verdict = decide(cand, baseline, history, pcfg)
        if not verdict[3] or len(runs) >= max_runs:
            break
        runs += more(min(2, max_runs - len(runs)))
    if not ext["on"]:
        # extension off (or switched off with a candidate mid-extension): decide on the runs there are
        return cand, verdict if verdict is not None else decide(cand, baseline, history, pcfg)
    if verdict is not None:
        if verdict[0] or verdict[2]:
            return cand, verdict
        # v2.7.0 stage 2 entry: the stage-1 verdict stands unless the pooled signal says continue
        if not extended_gate(cand, history, pcfg)[3]:
            return cand, verdict
    # a resumed candidate with more than max_repeats runs kept goes straight to its next extended look: the
    # first look point (stage1 + k*step, k >= 1) at or above the runs kept (a look repeated after a kill
    # gives the same answer); after that each look point is taken once
    looked = max_runs if len(runs) <= max_runs else len(runs) - 1
    while True:
        nxt = max_runs
        while nxt <= looked:
            nxt += ext["step"]
        nxt = min(nxt, ext["max_runs"])
        looked = nxt
        if len(runs) < nxt:
            runs += more(nxt - len(runs))
        cand = combine(runs)
        if cand.backend_errors:
            return cand, (False, "backend errors during evaluation", False, False)
        promote, reason, regression, cont = extended_gate(cand, history, pcfg)
        if promote or regression or not cont or len(runs) >= ext["max_runs"]:
            return cand, (promote, reason, regression, False)


def _synthetic(rates: dict, runs: int) -> SuiteResult:
    """Fake suite result: rate 1.0 -> task passed in every run; failed runs score 0.5."""
    tasks = [TaskScore(t, 0.5 + 0.5 * r, None, 0.5 + 0.5 * r, r == 1.0, 1, n_checks=2, pass_rate=r)
             for t, r in rates.items()]
    score = sum(x.overall for x in tasks) / len(tasks)
    return SuiteResult("synthetic", round(score, 4), tasks, unit=round(0.5 / len(tasks), 4), runs=runs)


# -- refinement ---------------------------------------------------------------
CHECKPOINT = "cycle-checkpoint.json"   # v2.5.4: the candidate under evaluation (resumed after a process kill)


def runs_from_counts(suite: str, passes: dict, runs: int) -> list:
    """v2.5.4: `runs` single-run SuiteResults that reproduce pooled pass counts: task t passed in the
    first passes[t] of them, so combine() of the list yields exactly those counts (a passed task scores
    1.0, a failed one 0.5, as in _synthetic). Used to continue a candidate from its recorded runs."""
    out = []
    for i in range(max(0, int(runs))):
        tasks = []
        for t, k in sorted(passes.items()):
            ok = i < int(k)
            tasks.append(TaskScore(t, 1.0 if ok else 0.5, None, 1.0 if ok else 0.5, ok, 1, n_checks=2))
        score = sum(x.overall for x in tasks) / max(1, len(tasks))
        out.append(SuiteResult(suite, round(score, 4), tasks, unit=round(0.5 / max(1, len(tasks)), 4), runs=1))
    return out


def spread_failures(failed: list, groups: dict, max_failures: int, rotate: int = 0) -> list:
    """v2.3.21: up to `max_failures` failed tasks from DISTINCT groups, worst group first, the
    starting group rotated by `rotate` (the loop passes a running cycle count). Before, the first
    `max_failures` failures in suite order were shown every cycle (fib, fib, fib ...), so with
    four variants per family the refiner saw one family all day."""
    if not failed:
        return []
    by_group: dict = {}
    for t in failed:
        by_group.setdefault(groups.get(t.id, t.id), []).append(t)
    order = sorted(by_group, key=lambda g: (min(x.pass_rate for x in by_group[g]), g))
    k = rotate % len(order) if order else 0
    order = order[k:] + order[:k]
    picked = [min(by_group[g], key=lambda x: (x.pass_rate, failed.index(x))) for g in order][:max_failures]
    for t in failed:                       # fewer groups than slots: fill with the remaining failures
        if len(picked) >= max_failures:
            break
        if t not in picked:
            picked.append(t)
    return picked


# Generic error signatures in failed traces (v2.3.21). Only tool/runtime text the agent itself saw;
# expected answers are not in traces. Quoted identifiers are generalised so the lines aggregate.
_SIG_UNKNOWN_TOOL = re.compile(r"Unknown tool '([^']+)'")
_SIG_EXC = re.compile(r"^\s*([A-Za-z]+(?:Error|Exception)): ?([^\n]{0,90})", re.M)
_SIG_REPEAT = re.compile(r"-> REPEAT \(not re-run\)")
_SIG_NO_OUTPUT = re.compile(r"-> ok: \(no output\)")


def error_signatures(result: SuiteResult, max_lines: int = 5) -> str:
    """Lines like "NameError: name '<name>' is not defined -- 4 of 7 failed tasks (palindromes2, ...)".
    One count per failed task per signature; sorted by count. "" if no failed trace has one."""
    failed = [t for t in result.tasks if not t.passed and t.trace]
    counts: dict = {}
    for t in failed:
        sigs = set()
        for m in _SIG_UNKNOWN_TOOL.finditer(t.trace):
            sigs.add(f"called an unknown tool '{m.group(1)}'")
        for m in _SIG_EXC.finditer(t.trace):
            msg = re.sub(r"'[^']*'", "'<name>'", m.group(2).strip())
            sigs.add(f"{m.group(1)}: {msg}" if msg else m.group(1))
        if _SIG_REPEAT.search(t.trace):
            sigs.add("repeated an identical tool call instead of changing it")
        if _SIG_NO_OUTPUT.search(t.trace):
            sigs.add("a run_python call printed nothing")
        for s in sigs:
            counts.setdefault(s, []).append(t.id)
    if not counts:
        return ""
    rows = sorted(counts.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_lines]
    n = len(failed)
    return "\n".join(f"- {s} -- {len(ids)} of {n} failed tasks ({', '.join(ids[:6])})" for s, ids in rows)


def summarize_for_refiner(result: SuiteResult, max_failures: int = 3,
                          focus: Optional[list] = None, rotate: int = 0) -> str:
    """Scores + PUBLIC notes only (expected answers never reach the refiner).
    `focus` (v2.3.16): if any focus task failed in this run, only focus-task failures are shown
    (otherwise, v2.3.21, `max_failures` failures from distinct groups, rotated by `rotate`)."""
    lines = [f"Suite score: {result.score:.3f}"]
    for t in result.tasks:
        judge = "-" if t.judge is None else f"{t.judge:.2f}"
        notes = t.public_notes
        lines.append(f"- {t.id}: overall={t.overall:.2f} checks={t.det:.2f} judge={judge} "
                     f"passed={t.passed} steps={t.steps}"
                     + (f" | {'; '.join(notes)}" if notes else ""))
    failed = [t for t in result.tasks if not t.passed]
    focused = [t for t in failed if focus and t.id in focus]
    failures = focused[:max_failures] if focused else spread_failures(
        failed, suite_groups(result.suite), max_failures, rotate)
    for t in failures:
        lines.append(f"\n### Failure: {t.id}\n"
                     f"Last tool output: {t.last_output[:400] or '(none)'}\n"
                     f"Final answer: {t.answer[:400] or '(none)'}\n"
                     f"Trace:\n{t.trace[:2000]}")
    return "\n".join(lines)


# Lines that are editing instructions addressed to a human/refiner, not rules for the agent,
# e.g. "Add `list_files` to the tool guidance." (seen in a promoted v2.0.3 prompt).
_EDIT_NOTE = re.compile(
    r"^\W*(add|remove|replace|update|change|insert|delete|modify|include|append|rewrite|revise)\b"
    r".*\b(tool[ _-]?guidance|system[ _-]?prompt|(the|this) prompt)\b", re.I)
# Refiner-side vocabulary anywhere in a line (v2.3.2: the refiner pasted its own diagnosis rule,
# "...the agent copied the result wrongly: add a rule about ...", into three candidates).
_REFINER_TALK = re.compile(
    r"\b(tool[ _-]?guidance|system[ _-]?prompt|add (a |an )?(new )?rules?|the refiner|"
    r"(the|this) agent copied)\b", re.I)
_MIN_COPY = 30   # chars: shorter overlaps with the meta-prompt are coincidence, not copying
# Every tool name any platform registers (tools/registry.py). v2.3.4: v27 gained guidance for a
# non-existent "define_function" tool and the agent then called it ("Unknown tool").
KNOWN_TOOLS = frozenset({"run_python", "run_shell", "read_file", "write_file", "list_files",
                         "web_fetch", "web_search"})
_TOOL_LABEL = re.compile(r"^\W*`?([a-z][a-z0-9]*_[a-z0-9_]*(?:`?\s*[/,]\s*`?[a-z][a-z0-9_]*)*)`?\s*(?:\([^)]*\))?\s*:")


def unknown_tool_line(line: str) -> bool:
    """True if the line is guidance for a snake_case tool label that no platform registers."""
    m = _TOOL_LABEL.match(line.strip())
    if not m:
        return False
    names = [n.strip(" `") for n in re.split(r"[/,]", m.group(1))]
    return any("_" in n and n not in KNOWN_TOOLS for n in names)


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"^\W+|\W+$", "", line)).strip().lower()


def line_keys(text: str) -> set:
    """Normalised keys of the non-empty lines of `text` (used for clean_prompt_text's `keep`)."""
    return {k for k in (re.sub(r"\s+", " ", x).strip().lower() for x in text.splitlines()) if k}


def clean_prompt_text(text: str, banned: str = "", removed: Optional[list] = None,
                      keep: Optional[set] = None) -> tuple[str, int, int]:
    """Drop editing notes, lines copied from `banned` (the refiner's own instructions) and
    duplicate lines. Returns (text, n_edit_notes, n_duplicates). If `removed` is a list, the
    dropped editing-note/copied lines are appended to it (v2.3.4: fed back to the refiner).
    v2.3.9: lines whose key is in `keep` (the active prompt's own lines) are never removed by the
    hygiene rules, so a candidate differs from the active prompt only by the refiner's change.
    (2.3.4–2.3.8 stripped v27's define_function line from every candidate, turning each one into
    v30 + change; v30 had collapsed, so every candidate regressed.)"""
    out, seen, notes, dups = [], set(), 0, 0
    banned_lines = [b for b in (_norm_line(x) for x in banned.splitlines()) if len(b) >= _MIN_COPY]
    banned_all = " ".join(_norm_line(x) for x in banned.splitlines())
    for line in text.splitlines():
        key = re.sub(r"\s+", " ", line).strip().lower()
        nl = _norm_line(line)
        copied = len(nl) >= _MIN_COPY and (nl in banned_all or any(b in nl for b in banned_lines))
        if key and not (keep and key in keep) and (_EDIT_NOTE.search(line) or _REFINER_TALK.search(line)
                                                   or copied or unknown_tool_line(line)):
            notes += 1
            if removed is not None:
                removed.append(line.strip())
            continue
        if key and key in seen:
            dups += 1
            continue
        if key:
            seen.add(key)
        elif out and not out[-1].strip():
            continue  # collapse runs of blank lines
        out.append(line.rstrip())
    return "\n".join(out).strip(), notes, dups


def answer_literals(suite: str = "train") -> list[str]:
    """Expected-answer literals of a suite that the task text itself does not give away.
    A candidate prompt must not contain these (memorising answers is not improvement)."""
    lits = []
    for t in load_suite(suite):
        c = t.get("checks", {})
        vals = [str(v) for v in c.get("answer_contains", [])]
        if "answer_regex" in c:
            vals += re.findall(r"\d{2,}", c["answer_regex"])
        for v in vals:
            if len(v.strip()) >= 2 and not _has_literal(t.get("prompt", ""), v) and v not in lits:
                lits.append(v)
    return lits


def _has_literal(text: str, lit: str) -> bool:
    pat = re.escape(lit.strip())
    if lit.strip()[:1].isalnum():
        pat = r"(?<![\w.])" + pat
    if lit.strip()[-1:].isalnum():
        pat = pat + r"(?![\w])"
    return re.search(pat, text, re.I) is not None


def _canon(text: str) -> tuple:
    """Whitespace-normalised non-empty lines, duplicates dropped (order kept). v2.3.9: duplicate
    detection no longer applies hygiene, which made 'v27 + X' look identical to 'v30 + X'."""
    out, seen = [], set()
    for x in str(text).splitlines():
        k = re.sub(r"\s+", " ", x).strip()
        if k and k.lower() not in seen:
            seen.add(k.lower())
            out.append(k)
    return tuple(out)


def duplicate_of(store: PromptStore, fields: dict, code: Optional[str] = None):
    """Version number of an earlier prompt with the same (cleaned) content, else None.
    A candidate identical to one already judged is not evaluated again.
    v2.8.5: with `code` (the history key), a version that was judged and left (rejected, retired,
    rolled back) under ANOTHER key is not a duplicate: its verdict belongs to that task model /
    behaviour code (after the 7B switch every re-proposal of a 3B-rejected text was discarded
    unevaluated). The active prompt and a pending candidate are duplicates under any key."""
    want = (_canon(fields.get("system_prompt", "")), _canon(fields.get("tool_guidance", "")))
    for h in reversed(store.history()):
        if (code is not None and h.get("status") in ("rejected", "retired", "rolled_back")
                and (h.get("history") or {}).get("train", {}).get("code") != code):
            continue
        try:
            old = store.load(h["version"])
        except FileNotFoundError:
            continue  # pruned
        if (_canon(old.get("system_prompt", "")), _canon(old.get("tool_guidance", ""))) == want:
            return h["version"], h.get("status")
    return None


ADD_ONLY_NOTE = ("The current rules stay exactly as they are: you cannot remove or reword them. "
                 "Write ONE new rule - a single short line, phrased as a direct instruction to the agent - "
                 "that fixes the most important failure shown above, and return the current text with that "
                 "one line added. The new rule must be general: never put a task's expected answer in it.")


def _add_only(current: dict, sp: str, tg: str, keep: set, limit: int) -> tuple[str, str, list]:
    """Active prompt verbatim + up to `limit` lines of the (hygiene-cleaned) reply that the active
    prompt does not already have (system_prompt lines first). Returns (sp, tg, added_lines)."""
    added, out = [], {}
    for field, text in (("system_prompt", sp), ("tool_guidance", tg)):
        new = []
        for line in text.splitlines():
            key = re.sub(r"\s+", " ", line).strip().lower()
            if key and key not in keep and len(added) < limit and line.strip() not in added:
                new.append(line.strip())
                added.append(line.strip())
        base = str(current.get(field, "")).rstrip()
        out[field] = (base + ("\n" if base else "") + "\n".join(new)) if new else base
    return out["system_prompt"], out["tool_guidance"], added


REWRITE_NOTE = ("You may rewrite the prompt freely: reword, merge, reorder, shorten or delete rules as well as "
                "add them, and return the COMPLETE revised text of both fields. Keep every rule the passing "
                "tasks rely on. Fix the cause shown in the error patterns, not one task's symptom; a rule must "
                "be general and must never contain a task's expected answer.")


def refiner_notes(cfg: dict) -> str:
    """v2.6.1 (loop.refine_notes > 0): tool facts + worked examples for the reflection model, from
    data/prompts/refiner_notes.yaml. "" when off or unreadable (context only, never fatal)."""
    if int((cfg.get("loop") or {}).get("refine_notes", 0) or 0) <= 0:
        return ""
    import yaml
    from .config import DATA_DIR
    try:
        doc = yaml.safe_load((DATA_DIR / "prompts" / "refiner_notes.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return ""
    return str(doc.get("notes", "") or "").strip()


def diff_lines(current: dict, sp: str, tg: str) -> tuple[list[str], list[str]]:
    """v2.6.0: (added, removed) lines of a candidate against the active prompt (whitespace/case
    normalised; a reworded line counts as one removed and one added)."""
    cur = (str(current.get("system_prompt", "")) + "\n" + str(current.get("tool_guidance", ""))).splitlines()
    new = (sp + "\n" + tg).splitlines()
    ck = {_norm_line(x): x.strip() for x in cur if _norm_line(x)}
    nk = {_norm_line(x): x.strip() for x in new if _norm_line(x)}
    return [v for k, v in nk.items() if k not in ck], [v for k, v in ck.items() if k not in nk]


def pool_summary(store: PromptStore, current: dict, history: dict, code: str, n: int = 4,
                 max_lines: int = 3) -> str:
    """v2.6.0 (GEPA idea: lessons from the candidate pool). The last `n` rejected candidates judged
    under history key `code`: what each changed against the active prompt (diff lines) and how each
    group scored against the active prompt's pooled history, so the refiner can combine the parts
    that lifted a group and avoid the ones that hurt one. Task ids, pass counts and the candidates'
    own lines only -- never expected answers. "" when there is nothing to show."""
    runs = int(history.get("runs", 0) or 0)
    hist = history.get("passes") or {}
    if runs <= 0:
        return ""
    gmap = suite_groups("train")
    rows = []
    for h in reversed(store.history()):
        if len(rows) >= n:
            break
        if h.get("status") != "rejected" or str(h.get("reason", "")).startswith(("adopt-clean", "rollback drill")):
            continue
        ch = (h.get("history") or {}).get("train") or {}
        if ch.get("code") != code or int(ch.get("runs", 0) or 0) <= 0:
            continue
        try:
            old = store.load(h["version"])
        except (OSError, ValueError, KeyError):
            continue
        added, removed = diff_lines(current, str(old.get("system_prompt", "")), str(old.get("tool_guidance", "")))
        if not added and not removed:
            continue
        m, cp = int(ch["runs"]), ch.get("passes") or {}
        groups: dict = {}
        for t in sorted(cp):
            g = gmap.get(t, t)
            a = groups.setdefault(g, [0, 0, 0, 0])
            a[0] += int(cp[t]); a[1] += m; a[2] += int(hist.get(t, 0)); a[3] += runs
        parts = []
        for g, (ck_, cm_, hk_, hn_) in groups.items():
            d = ck_ / cm_ - hk_ / hn_
            parts.append(f"{g} {ck_}/{cm_} ({d:+.2f})")
        lines = [f"- candidate v{h['version']} ({m} runs; per group vs the current prompt): " + ", ".join(parts)]
        for x in added[:max_lines]:
            lines.append(f"    added: {x[:160]}")
        for x in removed[:max_lines]:
            lines.append(f"    removed: {x[:160]}")
        rows.append("\n".join(lines))
    if not rows:
        return ""
    return ("Each was rejected (no group significantly better, or one worse). A positive number means that group "
            "passed more often than under the current prompt; combine what helped, drop what hurt.\n"
            + "\n".join(rows))


def focus_tasks(history: dict, n: int, max_rate: float = 0.5) -> list[tuple[str, int, int]]:
    """v2.3.16 (loop.refine_focus): up to `n` tasks with the lowest pooled pass rate under the
    active prompt, below `max_rate`, as (task, passes, runs). A one-rule gain on a task that already
    passes ~75% cannot be shown with max_repeats runs (needs ~24 straight passes at p < alpha/tasks),
    while a real fix of a ~0% task (collatz27: 0/120) is shown in 2-4 runs."""
    runs = int(history.get("runs", 0) or 0)
    if n <= 0 or runs <= 0:
        return []
    rates = sorted(((t, int(k)) for t, k in (history.get("passes") or {}).items()),
                   key=lambda x: (x[1] / runs, x[0]))
    return [(t, k, runs) for t, k in rates if k / runs < max_rate][:n]


def focus_note(focus: list) -> str:
    """Refiner text for the focus tasks (task ids and pass counts only, never expected answers)."""
    if not focus:
        return ""
    names = ", ".join(f"{t} ({k}/{n} runs passed)" for t, k, n in focus)
    return (f"Across all evaluations of the current prompt, these tasks fail most often: {names}. "
            "The other tasks already pass most of the time; their occasional failures are noise. "
            f"Aim your change at the cause of the {focus[0][0]} failure shown above, without "
            "breaking what the passing tasks rely on.")


TRUNCATED = "refiner reply was cut off"   # v2.8.5: finish=length; retried in the same cycle
TRUNCATED_NOTE = ("It was discarded: your reply was cut off at the length limit before the JSON was complete. "
                  "Keep \"analysis\" to two sentences and \"changes\" to at most three short items, do not quote "
                  "task texts or traces, and return both prompt fields in full.")


def pooled_pass_rate(history: Optional[dict], suite: str = "train") -> tuple[float, int]:
    """(pass rate, runs) of a pooled run history: passes over runs x suite tasks. (0.0, 0) if empty.
    v2.8.5: what loop.target_score is compared with (was the 2-run re-score, which reached 0.97 by
    chance in 84 % of the Q8 iterates and would reach 1.0 in ~63 % at a true rate of 0.953)."""
    runs = int((history or {}).get("runs", 0) or 0)
    if runs <= 0:
        return 0.0, 0
    ids = [t["id"] for t in load_suite(suite)]
    passes = (history or {}).get("passes", {}) or {}
    return sum(int(passes.get(i, 0)) for i in ids) / (runs * len(ids)), runs


def target_reached(history: Optional[dict], target: float, min_runs: int, suite: str = "train") -> bool:
    """True when the active prompt's pooled pass rate (>= min_runs runs) is at or above loop.target_score."""
    rate, runs = pooled_pass_rate(history, suite)
    return runs >= max(1, int(min_runs)) and rate >= float(target)


def reply_diag(backend, raw: str) -> str:
    """Why a reply might not parse: length, server finish_reason ("length" = cut off at max_tokens), tail."""
    finish = getattr(backend, "last_finish", None)
    return f"{len(raw)} chars, finish={finish or '?'}, ends {raw[-80:]!r}"


def propose(backend: Backend, meta_prompt: dict, current: dict,
            train: SuiteResult, feedback: str = "",
            stripped: Optional[list] = None,
            temperature: Optional[float] = None,
            add_only: int = 0,
            focus: Optional[list] = None,
            rotate: int = 0,
            tools_text: str = "",
            pool: str = "",
            notes: str = "") -> tuple[Optional[dict], str]:
    """Ask the model (driven by the active meta-prompt) for a candidate.

    `feedback` (v2.3.4) tells the refiner what happened to its previous proposal; lines copied
    from it are stripped like lines copied from the meta-prompt. Lines removed by hygiene are
    appended to `stripped` if given.
    `add_only` (v2.3.10, loop.refine_add_only): if > 0, the active prompt is kept verbatim and the
    candidate is the active prompt plus at most `add_only` NEW lines from the reply (deletions and
    rewordings of existing lines are ignored). Deletion-only edits cannot fix a task that fails
    under every prompt so far (collatz27), and they were most v36–v41 candidates.
    `focus` (v2.3.16, loop.refine_focus): [(task, passes, runs)] from focus_tasks(); the refiner
    is shown only those tasks' failures and told to aim at them.
    `rotate` (v2.3.21): rotates which groups' failures are shown (spread_failures); the error
    signatures of ALL failed traces are listed too (error_signatures), so a cause shared by several
    tasks (an unknown tool, a NameError from a definition made in an earlier run_python call) is
    visible as a pattern and not only as one trace.
    `tools_text` (v2.6.0): the tool list the agent sees (ToolRegistry.describe()), so the refiner
    knows the real tool names and input keys. `pool` (v2.6.0): pool_summary() of recent candidates.
    `notes` (v2.6.1): refiner_notes() -- tool facts and worked examples from non-suite tasks. Not
    hygiene-banned: copying a tool fact into the prompt is the intended fix.
    `backend` is the reflection model (v2.6.0: may differ from the task model).
    Returns (candidate | None, reason). BackendError propagates (infrastructure failure,
    which must not count as a clean cycle)."""
    focus_ids = [t for t, _k, _n in (focus or [])]
    sigs = error_signatures(train)
    user = (f"## Current system_prompt\n{current.get('system_prompt', '')}\n\n"
            f"## Current tool_guidance\n{current.get('tool_guidance', '')}\n\n")
    if tools_text:
        user += f"## Tools the agent has (this list is added to its prompt automatically)\n{tools_text}\n\n"
    if notes:
        user += f"## How the tools behave (worked examples from other tasks)\n{notes}\n\n"
    user += f"## Evaluation results\n{summarize_for_refiner(train, focus=focus_ids, rotate=rotate)}"
    if sigs:
        user += f"\n\n## Error patterns in this run's failed tasks\n{sigs}"
    if focus:
        user += f"\n\n## Focus\n{focus_note(focus)}"
    if pool:
        user += f"\n\n## Recent candidates and how they did\n{pool}"
    if feedback:
        user += f"\n\n## Outcome of your previous proposal\n{feedback}"
    user += f"\n\n## Edit mode\n{ADD_ONLY_NOTE if add_only > 0 else REWRITE_NOTE}"
    raw = backend.chat([{"role": "system", "content": meta_prompt["instructions"]},
                        {"role": "user", "content": user}],
                       schema=REFINE_SCHEMA, max_tokens=2048, temperature=temperature)
    try:
        obj = extract_json(raw)
    except JSONExtractError:
        if getattr(backend, "last_finish", None) == "length":
            return None, f"{TRUNCATED}: {raw[:120]!r} ({reply_diag(backend, raw)})"
        return None, f"refiner reply was not JSON: {raw[:120]!r} ({reply_diag(backend, raw)})"
    if not isinstance(obj, dict):
        return None, "refiner reply was not a JSON object"
    meta_text = (str(meta_prompt.get("instructions", "")) + ("\n" + feedback if feedback else "")
                 + ("\n" + (ADD_ONLY_NOTE if add_only > 0 else REWRITE_NOTE))
                 + ("\n" + focus_note(focus) if focus else "")
                 + ("\n" + sigs if sigs else "")     # a pasted signature line is a diagnosis, not a rule
                 + ("\n" + tools_text if tools_text else ""))   # the tool list is already in the agent's prompt
    # pool lines are NOT banned: re-using a line that lifted a group (merge) is the point of showing them
    keep = line_keys(str(current.get("system_prompt", "")) + "\n" + str(current.get("tool_guidance", "")))
    sp, n1, d1 = clean_prompt_text(str(obj.get("system_prompt", "")), meta_text, stripped, keep)
    tg, n2, d2 = clean_prompt_text(str(obj.get("tool_guidance", "")), meta_text, stripped, keep)
    added: list = []
    if add_only > 0:
        sp, tg, added = _add_only(current, sp, tg, keep, add_only)
        if not added:
            return None, "refiner returned the prompt unchanged (add-only: no new rule)"
    if not sp:
        # v2.8.10: say what the reply held (010-a 11-16: one such reply, cause unknown because nothing was logged).
        # Counts only: the reason is fed back to the refiner and its lines are hygiene-banned, so no reply text here.
        return None, ("refiner returned an empty system_prompt"
                      f" (reply: system_prompt {len(str(obj.get('system_prompt', '')))} chars,"
                      f" tool_guidance {len(str(obj.get('tool_guidance', '')))} chars, {n1} line(s) removed by hygiene,"
                      f" {d1} duplicate line(s))")
    if len(sp) > MAX_PROMPT_CHARS or len(tg) > MAX_PROMPT_CHARS:
        return None, f"refiner output too long ({len(sp)}/{len(tg)} chars)"
    cur_sp = clean_prompt_text(current.get("system_prompt", ""), keep=keep)[0]
    cur_tg = clean_prompt_text(current.get("tool_guidance", ""), keep=keep)[0]
    if sp == cur_sp and tg == cur_tg:
        return None, ("refiner returned the prompt unchanged"
                      + (" (after removing duplicates/editing notes)" if n1 + n2 + d1 + d2 else ""))
    cur_text = current.get("system_prompt", "") + "\n" + current.get("tool_guidance", "")
    leaked = [v for v in answer_literals("train")
              if _has_literal(sp + "\n" + tg, v) and not _has_literal(cur_text, v)]
    if leaked:
        return None, f"refiner hard-coded {len(leaked)} expected answer(s) into the prompt"
    changes = obj.get("changes") if isinstance(obj.get("changes"), list) else []
    if add_only > 0:
        mode = {"mode": "add_only", "added": added}
    else:   # v2.6.0: record the diff a rewrite made (fed back through pool_summary)
        plus, minus = diff_lines(current, sp, tg)
        mode = {"mode": "rewrite", "added": plus[:20], "removed": minus[:20]}
    return {"system_prompt": sp, "tool_guidance": tg,
            "_notes": json.dumps({"analysis": str(obj.get("analysis", ""))[:1000],
                                  "changes": [str(c)[:200] for c in changes[:10]],
                                  "cleaned": {"edit_notes": n1 + n2, "duplicates": d1 + d2},
                                  **mode})}, "ok"


MAX_EVENTS = 12   # refiner outcomes kept in status.json (fed to the refiner and the meta-optimizer)


def refiner_feedback(event: Optional[dict]) -> str:
    """Plain-language outcome of the refiner's previous proposal (no expected answers: reasons
    contain task ids and pass counts only)."""
    if not event:
        return ""
    out, reason = event.get("outcome"), str(event.get("reason", ""))
    if out == "promoted":
        return ""
    if out == "rejected":
        return (f"It was evaluated and rejected ({reason}). Try a different change; keep rules "
                f"that passing tasks rely on.")
    lines = [s for s in event.get("stripped", []) if s][:3]
    if lines:
        shown = "\n".join(f"- {s[:160]}" for s in lines)
        return ("It was discarded before evaluation. These lines were removed because they were copied "
                "from your instructions or were notes about editing rather than rules for the agent:\n"
                f"{shown}\nWithout them nothing changed. Write each new rule in your own words, as a "
                "direct instruction to the agent about what it should do.")
    if reason.startswith(TRUNCATED):
        return TRUNCATED_NOTE
    if "identical to" in reason:
        return f"It was discarded: {reason}. Propose a different change."
    return f"It was discarded before evaluation: {reason}."


def tried_lines(store: PromptStore, current: dict, limit: int = 6, code: Optional[str] = None) -> list[str]:
    """Lines that recently rejected candidates added to the active prompt (newest first, de-duplicated).
    Shown to the refiner on a retry so it stops re-proposing them; copies are stripped by hygiene.
    v2.3.14: with `code` (the history key), only rejections judged under that key count. Rejections
    from before 2.3.11 rested on fixed-seed replays, and listing them made every rule the refiner
    knew (#13/#14: rewordings of "report values exactly as printed") a stripped "copy"."""
    have = {_norm_line(x) for x in (str(current.get("system_prompt", "")) + "\n"
                                     + str(current.get("tool_guidance", ""))).splitlines()}
    out, seen = [], set()
    for h in reversed(store.history()):
        if h.get("status") != "rejected" or str(h.get("reason", "")).startswith("adopt-clean"):
            continue
        if code is not None and (h.get("history") or {}).get("train", {}).get("code") != code:
            continue
        try:
            old = store.load(h["version"])
        except FileNotFoundError:
            continue
        for line in (str(old.get("system_prompt", "")) + "\n" + str(old.get("tool_guidance", ""))).splitlines():
            n = _norm_line(line)
            if n and n not in have and n not in seen:
                seen.add(n)
                out.append(line.strip()[:160])
                if len(out) >= limit:
                    return out
    return out


def retry_feedback(reason: str, tried: list[str], stripped: Optional[list] = None) -> str:
    """Feedback for a retry inside the same cycle (v2.3.8): why the last proposal was discarded
    (incl. lines hygiene removed), plus the rules already tried and rejected."""
    msg = refiner_feedback({"outcome": "no_candidate", "reason": reason, "stripped": stripped or []})
    if reason.startswith(TRUNCATED):     # v2.8.5: the proposal itself is unknown; ask for a shorter reply only
        return msg
    if "Propose a different change" not in msg:
        msg += " Propose a different change."
    if tried:
        msg += ("\nThese rules were already tried and rejected; do not propose them again or reword them:\n"
                + "\n".join(f"- {t}" for t in tried))
    return msg


def push_event(status: dict, event: dict) -> None:
    ev = list(status.get("refiner_events") or [])
    ev.append(event)
    status["refiner_events"] = ev[-MAX_EVENTS:]


# -- engine -------------------------------------------------------------------
class IterationEngine:
    def __init__(self, cfg: dict, backend: Backend, evaluator: Evaluator,
                 task_store: PromptStore, meta_store: PromptStore, state_root: Path,
                 logger=None, echo=print, refiner_backend: Optional[Backend] = None):
        self.cfg = cfg
        self.backend = backend
        # v2.6.0: the reflection model for proposals and meta steps; None = the task model. Every
        # evaluation (baseline, candidate, holdout) runs on `evaluator` (task model) regardless.
        self.refiner = refiner_backend or backend
        self.refiner_calls, self.refiner_seconds = 0, 0.0   # per cycle (shown in the cycle line)
        self.evaluator = evaluator
        self.tasks = task_store
        self.meta = meta_store
        self.root = Path(state_root)
        self.log = logger
        self.echo = echo or (lambda *_: None)
        self.history: dict = {"runs": 0, "passes": {}}   # pooled runs of the active prompt
        self.hkey = history_key(cfg)
        self.should_stop = None   # v2.5.3: polled between baseline top-up runs (set for `drill` only)
        self.clock = time.monotonic   # v2.8.8: the time budget's clock (replaced in tests)

    def _l(self, level: str, event: str, **d):
        if self.log:
            self.log.log(level, event, **d)

    def check_integrity(self) -> RuntimeGuard:
        notes = verify_manifest()
        for n in notes:
            self._l("WARN", "integrity_note", note=n)
        return RuntimeGuard()

    @property
    def repeats(self) -> int:
        return max(1, int(self.cfg["promotion"].get("repeats", 1)))

    # -- v2.6.0: refiner context shared with the meta step ----------------------------------------
    def tools_text(self) -> str:
        tools = getattr(self.evaluator, "tools", None)
        try:
            return tools.describe() if tools is not None else ""
        except Exception:   # noqa: BLE001 - context only
            return ""

    def notes_text(self) -> str:
        return refiner_notes(self.cfg)

    def pool_text(self) -> str:
        n = int(self.cfg["loop"].get("refine_pool", 0) or 0)
        if n <= 0:
            return ""
        return pool_summary(self.tasks, self.tasks.load(), self.history, self.hkey, n=n)

    def propose(self, **kw):
        """propose() on the reflection model, timed and logged (refiner_call METRIC: model, seconds,
        finish reason), so a slower reflection model's cost per cycle is on record."""
        import time
        t0 = time.monotonic()
        cand, why = propose(self.refiner, self.meta.load(), self.tasks.load(), **kw)
        dt = time.monotonic() - t0
        model = str(getattr(self.refiner, "model", "") or "")
        usage = getattr(self.refiner, "last_usage", None) or {}    # v2.8.5: token counts (sizing max_tokens / RAM)
        self._l("METRIC", "refiner_call", model=model, seconds=round(dt, 1),
                finish=str(getattr(self.refiner, "last_finish", "") or ""),
                prompt_tokens=int(usage.get("prompt_tokens", -1) or -1),
                completion_tokens=int(usage.get("completion_tokens", -1) or -1),
                outcome="candidate" if cand else why[:120])
        self.refiner_calls += 1
        self.refiner_seconds += dt
        return cand, why

    @property
    def pcfg(self) -> dict:
        return self.cfg["promotion"]

    def _record(self, v: int, res: SuiteResult) -> dict:
        return self.tasks.add_runs(v, res.suite, pass_counts(res), res.runs, self.hkey)

    # -- v2.5.4: resumable candidate evaluation -------------------------------------------------
    def _write_checkpoint(self, cand_v: int, cycle: int) -> None:
        try:
            tmp = self.root / (CHECKPOINT + ".tmp")
            tmp.write_text(json.dumps({"cand_v": int(cand_v), "active_v": self.tasks.active_version,
                                       "hkey": self.hkey, "cycle": int(cycle), "at": _now()}), encoding="utf-8")
            replace_with_retry(tmp, self.root / CHECKPOINT)
        except OSError:
            pass

    def _clear_checkpoint(self) -> None:
        (self.root / CHECKPOINT).unlink(missing_ok=True)

    def pending_candidate(self) -> Optional[tuple]:
        """(candidate version, its recorded runs) when the last iterate was killed while evaluating a
        candidate (phone: the service dies every ~1.2-2.6 h; a cycle takes longer), so the next
        iterate continues that evaluation instead of starting over. The runs it kept were recorded
        one by one (evaluate_until_decided on_run), so nothing is counted twice. None, and the
        checkpoint dropped, when it cannot be resumed (other active prompt, other history key, the
        candidate already decided or pruned) -- a still-open candidate is then rejected as interrupted."""
        p = self.root / CHECKPOINT
        if not p.exists():
            return None
        try:
            ck = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            ck = {}
        v = int(ck.get("cand_v") or 0) if str(ck.get("cand_v", "")).isdigit() else 0
        status = next((h.get("status") for h in self.tasks.history() if h["version"] == v), None)
        ok = (v > 0 and status == "candidate" and ck.get("hkey") == self.hkey
              and int(ck.get("active_v") or -1) == self.tasks.active_version)
        if ok:
            try:
                self.tasks.load(v)
            except (OSError, ValueError, KeyError):
                ok = False
        if not ok:
            p.unlink(missing_ok=True)
            if v > 0 and status == "candidate":
                self.tasks.reject(v, "interrupted evaluation could not be resumed")
            return None
        h = self.tasks.run_history(v, "train", self.hkey)
        return v, runs_from_counts("train", h.get("passes", {}), int(h.get("runs", 0)))

    def baseline(self) -> SuiteResult:
        """Re-score the active prompt, pool the runs into its history (topped up to
        promotion.min_history runs), and keep that history in self.history for the gate."""
        v = self.tasks.active_version
        prompt = self.tasks.load()
        runs = self.evaluator.evaluate_runs(prompt, "train", repeats=self.repeats)
        res = combine(runs)
        if not res.backend_errors:
            hist = self._record(v, res)
            need = int(self.pcfg.get("min_history", 0)) - hist["runs"]
            # v2.5.2: top up ONE run at a time and record each run as it finishes, so a process
            # killed mid top-up (phone: ~2.3-2.6 h, while a 16-run top-up takes ~7 h) keeps the
            # finished runs and the next baseline/drill only needs the rest. Same runs, same pooling.
            pause = getattr(self, "topup_pause", None)                     # v2.9.0: set by run() (time budget, STOP-ITERATE)
            for _ in range(max(0, need)):
                if self.should_stop and self.should_stop():                # v2.5.3: finished runs are kept; resume later
                    raise StopRequested(f"stopped during the baseline top-up ({hist['runs']} runs kept)")
                if pause and pause():
                    raise BudgetReached(f"stopped during the baseline top-up ({hist['runs']} runs kept)")
                more = self.evaluator.evaluate_runs(prompt, "train", repeats=1)
                runs += more
                extra = combine(more)
                if extra.backend_errors:
                    break
                hist = self._record(v, extra)
            res = combine(runs)
        if res.backend_errors:
            raise BackendError(f"{res.backend_errors} task(s) hit backend errors during the baseline; "
                               "fix the inference server (run `health`) and retry")
        self.history = self.tasks.run_history(v, "train", self.hkey)
        self.tasks.set_score(v, res.score)
        return res

    def _halt(self, status: dict, cycle: int, err: Exception, kind: str) -> None:
        key = "integrity_halts" if kind == "integrity" else "backend_halts"
        status[key] = status.get(key, 0) + 1
        save_status(self.root, status)
        self._l("ERROR", f"{kind}_halt", cycle=cycle, detail=str(err))
        self.echo(f"[halt] {kind}: {err}")

    def _mechanism_check(self) -> tuple[bool, list]:
        """Deterministic rollback test: does NOT depend on the model obeying anything."""
        notes, ok = [], True
        ids = ["t0", "t1", "t2", "t3"]
        all_pass = {t: 1.0 for t in ids}
        mixed = {"t0": 1.0, "t1": 1.0, "t2": 0.0, "t3": 0.0}
        hist_good = {"runs": 6, "passes": {t: 6 for t in ids}}
        hist_mixed = {"runs": 6, "passes": {t: int(6 * r) for t, r in mixed.items()}}
        m = max(2, int(self.pcfg.get("harm_min_runs", 1) or 1))   # v2.5.0: harm needs this many runs
        p, _, reg, _ = decide(_synthetic({t: 0.0 for t in ids}, m), _synthetic(all_pass, 6),
                              hist_good, self.pcfg)
        if p or not reg:
            ok = False
            notes.append("gate did not reject an all-failing candidate as a task regression")
        p, _, _, _ = decide(_synthetic(all_pass, 6), _synthetic(mixed, 6), hist_mixed, self.pcfg)
        if not p:
            ok = False
            notes.append("gate did not promote a clearly better candidate")
        p, _, reg, _ = decide(_synthetic(mixed, 6), _synthetic(mixed, 6), hist_mixed, self.pcfg)
        if p or reg:
            ok = False
            notes.append("gate promoted an identical candidate")
        with tempfile.TemporaryDirectory() as tmp:
            st = PromptStore(Path(tmp), "task", keep=10)
            v = st.save_candidate({"system_prompt": "bad", "tool_guidance": ""}, parent=1)
            st.reject(v, "drill")
            if st.active_version != 1:
                ok = False
                notes.append("rejecting a candidate moved the active pointer")
            v2 = st.save_candidate({"system_prompt": "good", "tool_guidance": ""}, parent=1)
            st.promote(v2, 1.0)
            st.rollback_to(1)
            if st.active_version != 1 or st.load()["system_prompt"] == "good":
                ok = False
                notes.append("rollback_to did not restore the previous version")
        return ok, notes

    def rollback_drill(self) -> bool:
        """Instruction #6. Part 1 (deterministic) proves the gate and rollback mechanics.
        Part 2 (live) scores the real active prompt, then a candidate whose every answer is a canned
        'n/a' (no model calls). It must be rejected as a task regression and never become active."""
        status = load_status(self.root)
        mech_ok, mech_notes = self._mechanism_check()
        before = self.tasks.active_version
        base = self.baseline()
        cand_v = self.tasks.save_candidate(SABOTAGE_PROMPT, parent=before,
                                           notes="rollback drill (canned failing answers)")
        ev = self.evaluator
        sabotage = Evaluator(CannedFailureBackend(), ev.tools, ev.root.parent,
                             judge_weight=ev.judge_weight, max_steps=ev.max_steps)
        # v2.5.0: judged like a real candidate (runs are added while the verdict is open: harm_min_runs)
        cand, (promote, reason, regression, _) = evaluate_until_decided(
            sabotage, self.tasks.load(cand_v), "train", base, self.history, self.pcfg)
        self.tasks.set_score(cand_v, cand.score)
        self.tasks.reject(cand_v, f"rollback drill: {reason}")  # a drill candidate is never kept
        live_ok = (not promote) and self.tasks.active_version == before
        ok = mech_ok and live_ok and regression
        status["rollback_drill_passed"] = ok
        status["rollback_drill"] = {"mechanism": mech_ok, "live_not_promoted": live_ok,
                                    "sabotage_degraded_score": bool(regression),
                                    "code_version": __version__, "history_key": self.hkey, "at": _now()}
        update_unlock(status, *unlock_needs(self.cfg))
        save_status(self.root, status)
        self._l("METRIC", "rollback_drill", passed=ok, mechanism=mech_ok, live=live_ok,
                degraded=bool(regression), baseline=base.score, sabotage=cand.score, reason=reason,
                notes="; ".join(mech_notes))
        self.echo(f"[drill] mechanism: {'PASS' if mech_ok else 'FAIL ' + '; '.join(mech_notes)}")
        self.echo(f"[drill] live: baseline {base.score:.3f}, failing candidate {cand.score:.3f} -> "
                  f"{'PROMOTED' if promote else 'rejected'} ({reason})")
        if not regression and not promote:
            self.echo("[drill] note: the failing candidate was not flagged as a regression "
                      "(is the active prompt itself failing most tasks?)")
        self.echo(f"[drill] result: {'PASS' if ok else 'FAIL'}")
        return ok

    def _first_baseline(self, resume):
        """The job's first score of the active prompt (v2.9.0: split out of run() so a budget stop in the top-up ends the job cleanly)."""
        if resume:
            v = self.tasks.active_version
            self.history = self.tasks.run_history(v, "train", self.hkey)
            if int(self.history.get("runs", 0)) >= max(1, int(self.pcfg.get("min_history", 0))):
                base = combine(runs_from_counts("train", self.history["passes"], self.history["runs"]))
            else:
                base = self.baseline()
            self.echo(f"[loop] resuming candidate v{resume[0]} ({len(resume[1])} run(s) kept); "
                      f"baseline task v{v} from pooled history ({self.history['runs']} runs): {base.score:.3f}")
            self._l("INFO", "resume", candidate=resume[0], kept=len(resume[1]), version=v)
        else:
            base = self.baseline()
            self.echo(f"[loop] baseline task v{self.tasks.active_version}: {base.score:.3f}")
        return base

    def run(self, cycles: int, should_stop=None, stop_now=None) -> dict:
        """Run up to `cycles` cycles. `should_stop()` is polled after each cycle (UI stop button).
        v2.8.10: `stop_now()` (the Windows STOP-ITERATE control file, cli.cmd_iterate) is polled wherever the time budget
        is: a true value ends the job at the next of those points exactly as a spent budget does (open candidate
        checkpointed, nothing counted for the open cycle, rc 0), with "stop requested" in the line.
        v2.8.8: with loop.max_hours > 0 the run also stops by itself once that much time has passed: before
        a cycle, before a proposal, and between two evaluation runs of a candidate or of a meta step (the
        candidate stays checkpointed with the runs it has; nothing is counted for the open cycle). The job
        then ends normally (rc 0) and the next iterate continues, instead of being killed by the runner's
        cap. A meta step is due after every phase2.every clean cycles counted in status.json
        (cycles_since_meta), whichever job they ran in; a due or paused meta step runs first in a job."""
        patience = int(self.cfg["loop"]["patience"])
        target = float(self.cfg["loop"]["target_score"])
        max_hours = float(self.cfg["loop"].get("max_hours", 0) or 0)
        t_start = self.clock()

        def stop_asked() -> bool:
            return bool(stop_now and stop_now())

        def time_up() -> bool:
            return stop_asked() or (max_hours > 0 and (self.clock() - t_start) >= max_hours * 3600.0)

        def why_stop() -> str:
            return "stop requested" if stop_asked() else f"time budget ({max_hours:g} h) reached"
        status = load_status(self.root)
        status["last_run"] = _now()
        update_unlock(status, *unlock_needs(self.cfg))   # v2.3.15: re-check with the current rule

        try:
            guard = self.check_integrity()
        except IntegrityError as e:
            self._halt(status, 0, e, "integrity")
            raise

        if self.refiner is not self.backend:
            # v2.6.0: fail fast if the reflection model is not served (tag not pulled), before an
            # hour of baseline runs; one 1-token call also pre-loads it. Not a clean cycle.
            try:
                self.refiner.chat([{"role": "system", "content": "Reply with ok."},
                                   {"role": "user", "content": "ok"}], max_tokens=1)
            except BackendError as e:
                err = BackendError(f"reflection model unavailable ({getattr(self.refiner, 'model', '?')}): {e}")
                self._halt(status, 0, err, "backend")
                raise err
        # v2.9.0 (Opus 11-18): the top-up of a new history (16 runs x ~63 min on suite v5 + the 14B = ~17 h) polls the time budget
        # and STOP-ITERATE between runs, so an iterate ends rc 0 by the budget instead of the runner's 12 h cap (every finished run
        # is recorded; the next iterate continues the top-up). Before 2.9.0 only should_stop (drill) was polled there.
        # v2.5.4 (kept in _first_baseline): an interrupted candidate is resumed against the pooled history.
        self.topup_pause = time_up
        resume = self.pending_candidate()
        try:
            base = self._first_baseline(resume)
        except BudgetReached as e:
            self._l("INFO", "budget_stop", cycle=0, where="baseline", detail=str(e))
            self.echo(f"[loop] {why_stop()} in the baseline top-up: {e}; the next iterate continues it")
            save_status(self.root, status)
            return {"cycles": 0, "active_version": self.tasks.active_version, "score": None, "status": status}
        self._l("METRIC", "baseline", version=self.tasks.active_version, score=base.score)
        stale, done = 0, 0
        meta_runner = None
        ph2 = self.cfg["phase2"]
        meta_every = max(1, int(ph2.get("every", 5)))

        def meta_due() -> bool:
            return bool(ph2["enabled"] and status["phase2_unlocked"]
                        and int(status.get("cycles_since_meta", 0)) >= meta_every)

        def meta_step(cycle: int) -> tuple:
            """(keep going, promoted). False = the loop stops (backend halt or time budget)."""
            nonlocal meta_runner
            if meta_runner is None:
                from .meta import MetaOptimizer
                meta_runner = MetaOptimizer(self.cfg, self.backend, self.evaluator,
                                            self.tasks, self.meta, logger=self.log, echo=self.echo,
                                            refiner_backend=self.refiner,
                                            propose_extra=lambda: {"tools_text": self.tools_text(),
                                                                   "pool": self.pool_text(),
                                                                   "notes": self.notes_text()})
            try:
                guard.verify()
            except IntegrityError as e:
                self._halt(status, cycle, e, "integrity")
                raise
            try:
                m = meta_runner.step(base, self.history, events=status.get("refiner_events"),
                                     should_pause=time_up)
            except BudgetReached as e:
                self._l("INFO", "budget_stop", cycle=cycle, where="meta", detail=str(e))
                self.echo(f"[loop] {why_stop()} in the meta step: {e}; "
                          "the next iterate continues it")
                return False, False
            except BackendError as e:
                self._halt(status, cycle, e, "backend")
                return False, False
            status["cycles_since_meta"] = 0
            if m.get("promoted"):
                status["meta_probation"] = {"previous": m["previous"], "new": m["new"]}
            save_status(self.root, status)
            return True, bool(m.get("promoted"))

        first = 1
        if meta_due():
            # v2.8.8: a meta step that was due or paused when the last iterate ended runs first
            if not meta_step(0)[0]:
                first = cycles + 1

        for cycle in range(first, cycles + 1):
            if time_up():
                self.echo(f"[loop] {why_stop()}; stopping before cycle {cycle}")
                break
            try:
                guard.verify()
            except IntegrityError as e:
                self._halt(status, cycle, e, "integrity")
                raise

            active_v = self.tasks.active_version
            cand_score = None
            prior: list = []
            open_cand = None
            try:
                if resume and cycle == 1:
                    cand_v, prior = resume
                    resume = None
                    attempts, stripped, dup, cand_fields = 0, [], None, {"_resumed": True}
                    self.echo(f"[cycle 1] resuming candidate v{cand_v} with {len(prior)} kept run(s)")
                else:
                    if cycle > 1:
                        # Re-score the active prompt every cycle so a lucky earlier score
                        # cannot make the bar too high or too low.
                        base = self.baseline()
                        if time_up():
                            raise BudgetReached("before a new proposal")
                    events = status.get("refiner_events") or []
                    stripped: list = []
                    feedback = refiner_feedback(events[-1] if events else None)
                    add_only = max(0, int(self.cfg["loop"].get("refine_add_only", 0) or 0))
                    pool = "" if add_only else self.pool_text()   # v2.6.0: rewrite mode sees the pool
                    if add_only or not pool:
                        tried = tried_lines(self.tasks, self.tasks.load(), code=self.hkey)
                        if tried:
                            feedback = (feedback + "\n" if feedback else "") + (
                                "These rules were already tried and rejected; do not propose them again or reword them:\n"
                                + "\n".join(f"- {t}" for t in tried))
                    tools_text = self.tools_text()
                    notes = self.notes_text()
                    self.refiner_calls, self.refiner_seconds = 0, 0.0
                    focus = focus_tasks(self.history, int(self.cfg["loop"].get("refine_focus", 0) or 0),
                                        float(self.cfg["loop"].get("refine_focus_max_rate", 0.5)))
                    if focus and cycle == 1:
                        self._l("INFO", "refine_focus", tasks=[f"{t} {k}/{n}" for t, k, n in focus])
                    temps = [None] + [float(t) for t in (self.cfg["loop"].get("refine_temperatures") or [])]
                    tries = 1 + max(0, int(self.cfg["loop"].get("refine_retries", 0)))
                    # v2.3.21: which groups' failures the refiner sees rotates with every cycle, across runs
                    rotate = int(status.get("candidate_cycles", 0)) + int(status.get("clean_cycles", 0))
                    attempts = 0
                    while True:
                        temp = temps[min(attempts, len(temps) - 1)]
                        attempts += 1
                        att_stripped: list = []
                        cand_fields, why = self.propose(train=base, feedback=feedback, stripped=att_stripped,
                                                        temperature=temp, add_only=add_only, focus=focus,
                                                        rotate=rotate + attempts - 1, tools_text=tools_text,
                                                        pool=pool, notes=notes)
                        stripped.extend(x for x in att_stripped if x not in stripped)
                        dup = None if cand_fields is None else duplicate_of(self.tasks, cand_fields, code=self.hkey)
                        if cand_fields is None:
                            reason = why
                        elif dup:
                            reason = f"candidate identical to v{dup[0]} ({dup[1]}); not re-evaluated"
                        else:
                            break
                        retryable = (dup is not None or why.startswith("refiner returned the prompt unchanged")
                                     or why.startswith(TRUNCATED))
                        if attempts >= tries or not retryable:
                            break
                        feedback = retry_feedback(reason, tried_lines(self.tasks, self.tasks.load(), code=self.hkey),
                                                  att_stripped)
                        self._l("INFO", "refiner_retry", cycle=cycle, attempt=attempts + 1, reason=reason[:200])
                    if attempts > 1:
                        reason = f"{reason} [{attempts} refiner attempts]" if (cand_fields is None or dup) else reason
                    if cand_fields is None:
                        outcome, regression = "no_candidate", False
                    elif dup:
                        outcome, regression = "no_candidate", False
                    else:
                        notes = cand_fields.pop("_notes")
                        cand_v = self.tasks.save_candidate(cand_fields, parent=active_v, notes=notes)
                if cand_fields is not None and not dup:
                    # v2.5.4: the candidate is checkpointed and every finished run is recorded at once,
                    # so an iterate killed mid-evaluation resumes from the runs it kept (pending_candidate).
                    self._write_checkpoint(cand_v, cycle)
                    open_cand = cand_v
                    cand, verdict = evaluate_until_decided(
                        self.evaluator, self.tasks.load(cand_v), "train", base, self.history, self.pcfg,
                        on_run=lambda r, _v=cand_v: self._record(_v, r), prior=prior, should_pause=time_up)
                    cand_score = cand.score
                    self.tasks.set_score(cand_v, cand.score)
                    if cand.backend_errors:
                        self.tasks.reject(cand_v, "backend errors during evaluation")
                        self._clear_checkpoint()
                        raise BackendError(f"{cand.backend_errors} task(s) hit backend errors")
                    promote, reason, regression, _ = verdict
                    reason += f" [{cand.runs} candidate runs]"
                    if promote:
                        self.tasks.promote(cand_v, cand.score)
                        base = cand
                        self.history = self.tasks.run_history(cand_v, "train", self.hkey)
                        outcome = "promoted"
                        status["promotions"] += 1
                    else:
                        self.tasks.reject(cand_v, reason)
                        outcome = "rejected"
                        status["rejections"] += 1
                    self._clear_checkpoint()
            except BudgetReached as e:
                # v2.8.8: not a cycle and not an error: nothing is counted, an open candidate keeps its
                # checkpoint and recorded runs, and the next iterate continues it in its cycle 1.
                what = f"candidate v{open_cand} checkpointed, {e}" if open_cand is not None else str(e)
                self._l("INFO", "budget_stop", cycle=cycle, where="cycle", detail=what)
                self.echo(f"[loop] {why_stop()} in cycle {cycle}: {what}; "
                          "the next iterate continues")
                break
            except BackendError as e:
                # Infrastructure failure: not a clean cycle; stop instead of burning cycles.
                self._halt(status, cycle, e, "backend")
                break

            # Meta-prompt probation (instruction #9 auto-rollback)
            prob = status.get("meta_probation")
            if prob and outcome != "no_candidate":
                if regression:
                    self.meta.rollback_to(int(prob["previous"]))
                    self._l("WARN", "meta_rollback", to=prob["previous"], reason=reason)
                    self.echo(f"[meta] task-level regression -> meta rolled back to v{prob['previous']}")
                status["meta_probation"] = None

            push_event(status, {"cycle": cycle, "at": _now(), "meta": self.meta.active_version,
                                "outcome": outcome, "reason": reason[:300], "attempts": attempts,
                                "stripped": [x[:200] for x in stripped[:3]]})
            status["clean_cycles"] += 1
            status["cycles_since_meta"] = int(status.get("cycles_since_meta", 0)) + 1
            if outcome in ("rejected", "promoted"):
                status["candidate_cycles"] = int(status.get("candidate_cycles", 0)) + 1
            done = cycle
            update_unlock(status, *unlock_needs(self.cfg))
            save_status(self.root, status)
            self._l("METRIC", "cycle", cycle=cycle, outcome=outcome, reason=reason,
                    active=self.tasks.active_version, best=base.score,
                    candidate=cand_score if cand_score is not None else -1)
            self.echo(f"[cycle {cycle}] {outcome}: {reason} | active v{self.tasks.active_version} "
                      f"score {base.score:.3f}"
                      + (f" | refiner {self.refiner_calls}x {self.refiner_seconds:.0f}s" if self.refiner_calls else ""))

            stale = 0 if outcome == "promoted" else stale + 1

            # Phase 2: bounded meta-prompt optimisation (v2.8.8: due by the status count, not by this job's
            # cycle number; skipped here once the time budget is spent: it then runs first in the next iterate)
            if meta_due() and not time_up():
                go, promoted = meta_step(cycle)
                if not go:
                    break
                if promoted:
                    stale = 0  # v2.3.4: give a new meta-prompt `patience` cycles to show results

            # v2.8.5: the target is compared with the active prompt's POOLED pass rate (self.history, at
            # least promotion.min_history runs), not with the last 2-run re-score.
            if target_reached(self.history, target, int(self.pcfg.get("min_history", 0) or 0)):
                rate, runs = pooled_pass_rate(self.history)
                self.echo(f"[loop] target {target} reached (pooled pass rate {rate:.3f} over {runs} runs)")
                break
            if stale >= patience:
                self.echo(f"[loop] no promotion in {patience} cycles; stopping")
                break
            if should_stop and should_stop():
                self.echo("[loop] stop requested; finished cleanly after this cycle")
                break

        return {"cycles": done, "active_version": self.tasks.active_version,
                "score": base.score, "status": status}
