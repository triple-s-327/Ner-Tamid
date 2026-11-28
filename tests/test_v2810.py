"""v2.8.10: STOP-ITERATE control file for an iterate (IterationEngine.run stop_now + cli.cmd_iterate) on the time budget's own
path, and the "empty system_prompt" refiner outcome with counts of what the reply held."""
from __future__ import annotations

from pathlib import Path

import isa_core.cli as cli
from isa_core.loop import CHECKPOINT, history_key, load_status, propose
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v22 import CUR, TRAIN, Refiner, _reply
from test_v288 import _cfg, _counted, _entry


def test_stop_mid_candidate_keeps_the_checkpoint_and_the_next_iterate_reaches_the_control_verdict(tmp_path, no_manifest, monkeypatch):
    crt = build_runtime(_cfg(tmp_path, "control"), backend=SimModel())
    crt.engine(echo=None).run(1)
    want = _entry(crt.task_store, 2)

    cfg = _cfg(tmp_path, "stopped")                                    # no time budget (max_hours 0): only the stop request
    rt = build_runtime(cfg, backend=SimModel())
    lines = []
    eng = rt.engine(echo=lines.append)
    n = _counted(rt, monkeypatch)
    out = eng.run(3, stop_now=lambda: n["runs"] >= 3)                  # 2 baseline runs + 1 candidate run, then STOP
    assert out["cycles"] == 0 and n["runs"] == 3
    assert any("[loop] stop requested in cycle 1: candidate v2 checkpointed, 1 run(s) kept" in x for x in lines), lines
    assert not any("time budget" in x for x in lines) and not any(x.startswith("[cycle") for x in lines)
    assert (eng.root / CHECKPOINT).exists() and _entry(rt.task_store, 2)["status"] == "candidate"
    st = load_status(eng.root)
    assert st["clean_cycles"] == 0 and st["rejections"] == 0 and st["promotions"] == 0

    rt2 = build_runtime(cfg, backend=SimModel())
    lines2 = []
    eng2 = rt2.engine(echo=lines2.append)
    out2 = eng2.run(1, stop_now=lambda: False)
    assert out2["cycles"] == 1 and any("resuming candidate v2 with 1 kept run(s)" in x for x in lines2)
    got = _entry(rt2.task_store, 2)
    assert got["status"] == want["status"] and got.get("reason") == want.get("reason")
    assert (rt2.task_store.run_history(2, "train", eng2.hkey)["runs"]
            == crt.task_store.run_history(2, "train", history_key(_cfg(tmp_path, "control")))["runs"])
    assert not (eng2.root / CHECKPOINT).exists() and load_status(eng2.root)["clean_cycles"] == 1


def test_stop_before_the_next_cycle_and_before_a_proposal(tmp_path, no_manifest, monkeypatch):
    rt = build_runtime(_cfg(tmp_path, "a"), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    out = eng.run(4, stop_now=lambda: any(x.startswith("[cycle 1]") for x in lines))
    assert out["cycles"] == 1 and lines[-1] == "[loop] stop requested; stopping before cycle 2"
    assert load_status(eng.root)["clean_cycles"] == 1 and not (eng.root / CHECKPOINT).exists()

    rt = build_runtime(_cfg(tmp_path, "b"), backend=SimModel(always_skill=False))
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
    out = eng.run(4, stop_now=lambda: calls["baseline"] >= 2)          # asked during cycle 2's re-score
    assert out["cycles"] == 1 and calls["propose"] == 1                # cycle 2 made no refiner call
    assert any("[loop] stop requested in cycle 2: before a new proposal" in x for x in lines), lines


def test_no_stop_request_changes_nothing_and_the_budget_line_keeps_its_text(tmp_path, no_manifest):
    rt = build_runtime(_cfg(tmp_path, "s", max_hours=2), backend=SimModel(always_skill=False))
    lines = []
    eng = rt.engine(echo=lines.append)
    eng.clock = lambda: 1e9 if any(x.startswith("[cycle 1]") for x in lines) else 0.0
    out = eng.run(4, stop_now=lambda: False)
    assert out["cycles"] == 1 and lines[-1] == "[loop] time budget (2 h) reached; stopping before cycle 2"
    rt = build_runtime(_cfg(tmp_path, "t"), backend=SimModel(always_skill=False))
    lines = []
    assert rt.engine(echo=lines.append).run(2)["cycles"] == 2 and not any("stop requested" in x for x in lines)


def _cli(rt, *args):
    return cli.main(["--platform", "linux", "--state", str(rt.paths["root"]), *args])


def test_cli_iterate_obeys_a_stop_file_written_during_the_job_and_clears_it(tmp_path, no_manifest, monkeypatch, capsys):
    cfg = _cfg(tmp_path, "cli")
    rt = build_runtime(cfg, backend=SimModel())
    monkeypatch.setattr(cli, "_rt", lambda args: rt)
    root = Path(rt.paths["root"])
    n = _counted(rt, monkeypatch)
    real = rt.evaluator.evaluate_runs

    def spy(prompt, suite, repeats=1):
        out = real(prompt, suite, repeats)
        if n["runs"] >= 3:                                             # 2 baseline + 1 candidate run done: the operator writes STOP
            (root / cli.STOP_FILE).write_text("stop-iterate test", encoding="utf-8")
        return out
    monkeypatch.setattr(rt.evaluator, "evaluate_runs", spy)
    assert _cli(rt, "iterate", "-n", "3") == 0
    out = capsys.readouterr().out
    assert "[loop] stop requested in cycle 1: candidate v2 checkpointed, 1 run(s) kept" in out, out
    assert "clean cycles: 0" in out
    assert not (root / cli.STOP_FILE).exists()
    assert [p.name.endswith("-acted.txt") for p in (root / "_released").iterdir()] == [True]
    assert (root / CHECKPOINT).exists()

    rt2 = build_runtime(cfg, backend=SimModel())                       # the next iterate: no STOP file, finishes the candidate
    monkeypatch.setattr(cli, "_rt", lambda args: rt2)
    assert _cli(rt2, "iterate", "-n", "1") == 0
    out2 = capsys.readouterr().out
    assert "resuming candidate v2 with 1 kept run(s)" in out2 and "stop requested" not in out2
    assert not (root / CHECKPOINT).exists() and load_status(root)["clean_cycles"] == 1


def test_cli_iterate_ignores_and_clears_a_stale_stop_file(tmp_path, no_manifest, monkeypatch, capsys):
    rt = build_runtime(_cfg(tmp_path, "stale"), backend=SimModel(always_skill=False))
    monkeypatch.setattr(cli, "_rt", lambda args: rt)
    root = Path(rt.paths["root"])
    root.mkdir(parents=True, exist_ok=True)
    (root / cli.STOP_FILE).write_text("left over", encoding="utf-8")
    assert _cli(rt, "iterate", "-n", "1") == 0
    out = capsys.readouterr().out
    assert "ignored a STOP-ITERATE file left from before this job" in out and "stop requested" not in out
    assert load_status(root)["clean_cycles"] == 1 and not (root / cli.STOP_FILE).exists()
    assert [p.name.endswith("-stale.txt") for p in (root / "_released").iterdir()] == [True]


def test_empty_system_prompt_reason_carries_counts_and_no_reply_text():
    be = Refiner(_reply("", "- run_python: print(). Always print SECRETLINE."))
    cand, why = propose(be, {"instructions": "m"}, CUR, TRAIN)
    assert cand is None
    assert why.startswith("refiner returned an empty system_prompt (reply: system_prompt 0 chars, tool_guidance 47 chars, 0 line(s)")
    assert "SECRETLINE" not in why
    be = Refiner(_reply("Add X to the tool guidance.", "- run_python: print()."))      # every line is an editing note
    cand, why = propose(be, {"instructions": "m"}, CUR, TRAIN)
    assert cand is None and why.startswith("refiner returned an empty system_prompt (reply: system_prompt 27 chars")
    assert "1 line(s) removed by hygiene" in why
