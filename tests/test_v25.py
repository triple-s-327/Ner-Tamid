"""v2.5.0 (2026-10-19): eval suite v3 (seeded files, step budgets), `files:` workspace seeding,
`eval -n RUNS`, runner allow-list for eval -n."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from isa_core.agent import RunResult
from isa_core.evaluator import check_details, load_suite, seed_workspace
from isa_core.jobrunner import validate_job
from isa_core.loop import answer_literals, suite_groups

EXPECT = {   # task id -> a final answer that must pass its answer check (values verified with Python)
    "fc_sum": "113", "fc_top3": "212", "fc_avg": "80", "count3": "3", "count4": "4", "count_mixed": "2",
    "tr_total": "110", "tr_max": "87", "tr_count": "4", "rb_letters": "14", "rb_lines5": "5",
    "st_lengths": "33", "st_vowels3": "8, 2, 5", "ar_digits2": "digits=34 sum=142", "ar_collatz2": "steps=120 max=9232",
}
HEXPECT = {"hfc_sum": "84", "hfc_top2": "83", "hfc_fails": "3", "hcount3": "3", "hcount2": "2",
           "hrb_letters": "12", "hrb_lines4": "4", "har_collatz": "steps=170", "har_digits": "digits=145"}


def _answer_ok(task, answer):
    c = task["checks"]
    if "answer_regex" in c:
        return re.search(c["answer_regex"], answer, re.I | re.S) is not None
    return all(n.lower() in answer.lower() for n in c.get("answer_contains", []))


def test_train_suite_v3_shape_and_answers():
    tasks = load_suite("train")
    groups = suite_groups("train")
    tasks = tasks[:len(EXPECT)]           # suite v4 (2.8.7) appends tasks after the v3 ones: tests/test_v287.py
    assert [t["id"] for t in tasks] == list(EXPECT)
    by_group: dict = {}
    for t in tasks:
        by_group.setdefault(groups[t["id"]], []).append(t["id"])
    assert {g: len(v) for g, v in by_group.items()} == {"filecalc": 3, "count": 3, "transform": 3,
                                                        "readback": 2, "compute": 4}
    for t in tasks:
        assert _answer_ok(t, EXPECT[t["id"]]), t["id"]
        assert not _answer_ok(t, "wrong 0"), t["id"]
    # every answer is a quantity the model cannot have memorised: it is not in the task text
    # (except where the task text gives the words to pick from), and no two tasks share one
    nums = [re.sub(r"\D", "", v) for v in EXPECT.values() if re.search(r"\d{2,}", v)]
    assert len(nums) == len(set(nums)) == 9


def test_holdout_suite_v3_shape_and_answers():
    tasks = load_suite("holdout")
    groups = suite_groups("holdout")
    assert not {t["id"] for t in tasks} & {t["id"] for t in load_suite("train")}
    tasks = tasks[:len(HEXPECT)]          # holdout v4 (2.8.7) appends twins after the v3 tasks: tests/test_v287.py
    assert [t["id"] for t in tasks] == list(HEXPECT)
    assert {groups[t["id"]] for t in tasks} == {"hfilecalc", "hcount", "hreadback", "harith"}
    for t in tasks:
        assert _answer_ok(t, HEXPECT[t["id"]]), t["id"]


def test_expected_values_are_right():
    """Recompute the suite's answers from its seeded data (no trust in the YAML author's arithmetic)."""
    tr = {t["id"]: t for t in load_suite("train")}
    ho = {t["id"]: t for t in load_suite("holdout")}
    ints = lambda s: [int(x) for x in s.split()]   # noqa: E731
    assert sum(ints(tr["fc_sum"]["files"]["numbers.txt"])) == 113
    assert sum(sorted(ints(tr["fc_top3"]["files"]["values.txt"]))[-3:]) == 212
    rows = [l.split(",") for l in tr["fc_avg"]["files"]["scores.csv"].splitlines()[1:]]
    assert sum(int(r[1]) for r in rows) // len(rows) == 80
    log = tr["tr_count"]["files"]["log.txt"]
    assert sum("ERROR" in l for l in log.splitlines()) == 4
    assert sum(ints(tr["tr_total"]["files"]["amounts.txt"])) == 110
    assert max(ints(tr["tr_max"]["files"]["readings.txt"])) == 87
    assert len("alpha") + len("beta") + len("gamma") == 14
    assert len("strawberry") + len("mississippi") + len("onomatopoeia") == 33
    assert [sum(c in "aeiou" for c in w) for w in ("onomatopoeia", "strawberry", "queueing")] == [8, 2, 5]
    assert len(str(7 ** 40)) == 34 and sum(int(c) for c in str(7 ** 40)) == 142

    def collatz(n):
        c, m = 0, n
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            c, m = c + 1, max(m, n)
        return c, m
    assert collatz(391) == (120, 9232) and collatz(703)[0] == 170
    assert sum(ints(ho["hfc_sum"]["files"]["data.txt"])) == 84
    assert sum(sorted(ints(ho["hfc_top2"]["files"]["nums.txt"]))[-2:]) == 83
    assert sum("FAIL" in l for l in ho["hfc_fails"]["files"]["events.txt"].splitlines()) == 3
    assert len("red") + len("blue") + len("green") == 12
    assert sum(int(c) for c in str(11 ** 30)) == 145


def test_step_budgets_force_batching_on_count_tasks():
    """One write_file per file + list + answer takes files + 2 steps; the budget allows one extra step
    (pilot 1 with files + 2: 2/12 passes - a NameError detour costs two steps), so a second detour fails."""
    for t in load_suite("train") + load_suite("holdout"):
        if t.get("group") in ("count", "hcount") and not t.get("files"):   # v4 ls_ext / h_ls_ext list seeded files
            n_files = len(re.findall(r"\w+\.(?:txt|md)", t["prompt"]))
            assert t["checks"]["max_steps"] == n_files + 3, t["id"]


def test_seed_workspace_writes_files_and_blocks_escapes(tmp_path):
    task = next(t for t in load_suite("train") if t["id"] == "fc_sum")
    assert seed_workspace(task, tmp_path) == ["numbers.txt"]
    assert (tmp_path / "numbers.txt").read_text() == "17\n23\n5\n41\n19\n8"
    assert seed_workspace({"id": "x"}, tmp_path) == []
    with pytest.raises(ValueError):
        seed_workspace({"id": "x", "files": {"../evil.txt": "no"}}, tmp_path)
    with pytest.raises(ValueError):
        seed_workspace({"id": "x", "files": ["not", "a", "mapping"]}, tmp_path)
    assert not (tmp_path.parent / "evil.txt").exists()


def test_seeded_files_reach_the_agent(tmp_path):
    """The evaluator seeds each task's fresh workspace: a sim agent that reads the file gets the data."""
    from tests.conftest import SimModel
    from isa_core.evaluator import Evaluator
    from isa_core.tools import ToolRegistry
    ev = Evaluator(SimModel(), ToolRegistry(tmp_path / "s", {"python": "subprocess"}), tmp_path / "ws", judge_weight=0)
    r = ev.evaluate({"system_prompt": "SKILL"}, "holdout")
    assert all(t.passed for t in r.tasks), [(t.id, t.notes) for t in r.tasks]
    assert r.by_id()["hfc_sum"].answer == "84"


def test_answer_literals_v3_and_file_check_strictness(tmp_path):
    lits = answer_literals("train")
    assert {"113", "212", "110", "142", "120", "9232"} <= set(lits)
    assert "10" not in lits and "12" not in lits    # small round numbers would block ordinary prompt rules
    t = next(t for t in load_suite("train") if t["id"] == "tr_count")
    (tmp_path / "count.txt").write_text("4\n")
    p, n, notes, _ = check_details(t, RunResult(task="", final_answer="4", success=True, steps=3), tmp_path)
    assert p == n == 2, notes                       # trailing newline tolerated (strip)
    (tmp_path / "count.txt").write_text("3")
    p, n, notes, _ = check_details(t, RunResult(task="", final_answer="4", success=True, steps=3), tmp_path)
    assert p == 1 and any("count.txt" in x for x in notes)


def test_eval_n_prints_pass_counts(tmp_path, capsys, monkeypatch):
    from isa_core import cli
    from tests.conftest import SimModel
    import isa_core.runtime as rt_mod

    class RT:
        def __init__(self, cfg):
            from isa_core.evaluator import Evaluator
            from isa_core.prompts import PromptStore
            from isa_core.tools import ToolRegistry
            self.task_store = PromptStore(tmp_path / "p", "task", keep=5)
            v = self.task_store.save_candidate({"system_prompt": "SKILL", "tool_guidance": ""}, parent=1)
            self.task_store.promote(v, 1.0)
            self.evaluator = Evaluator(SimModel(), ToolRegistry(tmp_path / "s", {"python": "subprocess"}),
                                       tmp_path / "ws", judge_weight=0)

            class L:
                def close(self): pass
            self.logger = L()
    monkeypatch.setattr(rt_mod, "build_runtime", lambda cfg: RT(cfg))
    assert cli.main(["--platform", "linux", "--state", str(tmp_path / "st"), "eval", "--suite", "holdout", "-n", "2"]) == 0
    out = capsys.readouterr().out
    assert "holdout score (task v2, 2 run(s)): 1.000" in out and "hfc_sum          pass=2/2" in out


@pytest.mark.parametrize("args, ok", [
    ([], True), (["--suite", "holdout"], True), (["-n", "4"], True), (["--suite", "train", "-n", "10"], True),
    (["-n", "3", "--suite", "holdout"], True),
    (["-n", "0"], False), (["-n", "11"], False), (["-n", "4", "-n", "4"], False),
    (["--suite", "x"], False), (["-n"], False), (["--suite", "train", "--suite", "train"], False),
])
def test_runner_allows_eval_n(args, ok):
    assert (validate_job({"id": "j", "cmd": "eval", "args": args}) == "") is ok, args


def test_powershell_runner_allow_list_matches(tmp_path):
    """Same cases against isa-runner.ps1 Test-Job when PowerShell is available (parity, as for 1.6.x)."""
    import shutil, subprocess
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        pytest.skip("no PowerShell")
    src = Path(__file__).resolve().parents[1] / "platforms" / "windows" / "isa-runner.ps1"
    body = src.read_text(encoding="utf-8")
    fn = body[body.index("function Get-JobArgs"):body.index("function Complete-Job")]
    cases = [([], True), (["--suite", "holdout"], True), (["-n", "4"], True), (["--suite", "train", "-n", "10"], True),
             (["-n", "0"], False), (["-n", "11"], False), (["-n", "4", "-n", "4"], False), (["--suite", "x"], False)]
    script = fn + "\n" + "\n".join(
        f"$r = Test-Job (ConvertFrom-Json '{json.dumps({'id': 'j', 'cmd': 'eval', 'args': a})}'); "
        f"Write-Output ('{i}:' + ($r -eq ''))" for i, (a, _) in enumerate(cases))
    (tmp_path / "t.ps1").write_text(script, encoding="utf-8")
    out = subprocess.run([pwsh, "-NoProfile", "-File", str(tmp_path / "t.ps1")], capture_output=True, text=True).stdout
    got = dict(line.split(":") for line in out.split() if ":" in line)
    assert {str(i): str(ok) for i, (_, ok) in enumerate(cases)} == got


# -- gate: harm_min_runs -------------------------------------------------------------------------------
def _cand(counts: dict, runs: int):
    from isa_core.evaluator import SuiteResult, TaskScore
    return SuiteResult("train", 0.5, [TaskScore(t, 1.0, None, 1.0, k == runs, 1, n_checks=2, pass_rate=k / runs)
                                      for t, k in counts.items()], runs=runs)


def test_harm_min_runs_extends_instead_of_rejecting_early():
    from isa_core.loop import stat_gate
    hist = {"runs": 20, "passes": {"a": 19, "b": 16, "c": 10}}
    g = {"a": "a", "b": "b", "c": "c"}
    bad2 = _cand({"a": 0, "b": 2, "c": 1}, 2)          # a: 0/2 vs 19/20 -> p = (2/22)^2 = 0.008 < 0.05
    pro, reason, reg, promising = stat_gate(bad2, hist, groups=g)                      # default: old behaviour
    assert not pro and reg and reason.startswith("task regression: a 0/2")
    pro, reason, reg, promising = stat_gate(bad2, hist, groups=g, harm_min_runs=4)
    assert not pro and not reg and promising and reason.startswith("possible task regression: a 0/2")
    bad4 = _cand({"a": 0, "b": 4, "c": 2}, 4)
    pro, reason, reg, promising = stat_gate(bad4, hist, groups=g, harm_min_runs=4)
    assert not pro and reg and reason.startswith("task regression: a 0/4") and not promising
    ok2 = _cand({"a": 2, "b": 2, "c": 1}, 2)           # nothing harmed: unchanged verdict
    assert stat_gate(ok2, hist, groups=g, harm_min_runs=4)[1].startswith("insufficient gain")


def test_evaluate_until_decided_adds_runs_on_a_possible_harm(tmp_path):
    from isa_core.loop import evaluate_until_decided, _synthetic
    calls = []

    class Ev:
        def evaluate_runs(self, prompt, suite, repeats=1):
            calls.append(repeats)
            return [_synthetic({"a": 0.0, "b": 1.0}, 1) for _ in range(repeats)]
    hist = {"runs": 20, "passes": {"a": 18, "b": 18}}
    pcfg = {"repeats": 2, "max_repeats": 8, "alpha": 0.01, "harm_alpha": 0.05, "pooled_alpha": 0.005,
            "promising_p": 0.25, "harm_min_runs": 4}
    cand, (pro, reason, reg, promising) = evaluate_until_decided(Ev(), {}, "train", None, hist, pcfg)
    # v2.5.4: runs are made one at a time (each is recorded as it finishes); same 2 + 2 runs, same verdict
    assert calls == [1, 1, 1, 1] and cand.runs == 4 and reg and not pro and reason.startswith("task regression: a 0/4")


def test_drill_mechanism_and_live_pass_with_harm_min_runs(cfg, no_manifest, tmp_path):
    from tests.conftest import SimModel
    from isa_core.runtime import build_runtime
    cfg["promotion"]["harm_min_runs"] = 4
    cfg["promotion"]["min_history"] = 2
    cfg["evaluator"]["judge_weight"] = 0
    rt = build_runtime(cfg, backend=SimModel())
    eng = rt.engine()
    ok, notes = eng._mechanism_check()
    assert ok, notes
    assert eng.rollback_drill()
    from isa_core.loop import load_status
    st = load_status(rt.paths["root"])
    assert st["rollback_drill_passed"] and st["rollback_drill"]["sabotage_degraded_score"]
