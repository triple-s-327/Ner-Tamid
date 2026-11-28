"""v2.8.1: a probe's `eval --probe` runs are kept (probes/NAME.runs.json) and become the seeded candidate's first
runs, so a probe that met #2 over 10 runs is re-gated from those runs (first look at 12 under the extension),
not from a 2-run net (v460, 2026-11-03)."""
import json
from pathlib import Path

import pytest
import yaml

from isa_core import cli
from isa_core.evaluator import pass_counts
from isa_core.loop import CHECKPOINT, evaluate_until_decided, history_key, runs_from_counts
from isa_core.runtime import build_runtime

from conftest import SimModel
from test_v270 import PCFG, TASKS, Seq, _lift, _rows

V407 = {"runs": 136, "passes": dict(zip(TASKS, [136, 129, 129, 102, 81, 70, 132, 135, 135, 88, 101, 105, 88, 92, 119]))}
CAUSE7 = dict(zip(TASKS, [10, 9, 10, 10, 10, 8, 10, 10, 9, 4, 10, 6, 8, 5, 8]))      # probe 134, 10 runs, 127/150
V460 = dict(zip(TASKS, [2, 2, 2, 2, 2, 2, 1, 2, 2, 0, 2, 1, 1, 0, 2]))                # the seed's 2 runs (net -0.17)


@pytest.fixture
def env(cfg, no_manifest, monkeypatch):
    cfg["promotion"]["min_history"] = 2
    rt = build_runtime(cfg, backend=SimModel())
    monkeypatch.setattr(cli, "_rt", lambda args: rt)
    probes = Path(rt.paths["root"]) / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    return rt, probes


def _cli(rt, *args):
    return cli.main(["--platform", "linux", "--state", str(rt.paths["root"]), *args])


def _probe(probes, name, sp, **extra):
    (probes / f"{name}.yaml").write_text(yaml.safe_dump({"system_prompt": sp, **extra}), encoding="utf-8")


def _runs_file(rt, name):
    return json.loads((Path(rt.paths["root"]) / "probes" / f"{name}.runs.json").read_text(encoding="utf-8"))


# -- eval --probe keeps the runs ------------------------------------------------------------------------
def test_eval_probe_records_train_runs_by_text_and_key(env, capsys):
    rt, probes = env
    _probe(probes, "c7", "SKILL probe one")
    assert _cli(rt, "eval", "--probe", "c7", "-n", "2") == 0
    d = _runs_file(rt, "c7")
    assert d["probe"] == "c7" and d["hkey"] == history_key(rt.cfg) and len(d["evals"]) == 1
    ev = d["evals"][0]
    assert ev["runs"] == 2 and set(ev["passes"]) and all(0 <= k <= 2 for k in ev["passes"].values())
    assert "consumed_by" not in ev
    assert _cli(rt, "eval", "--probe", "c7", "-n", "1") == 0           # same text: appended
    assert [e["runs"] for e in _runs_file(rt, "c7")["evals"]] == [2, 1]
    assert _cli(rt, "eval", "--probe", "c7", "--suite", "holdout") == 0  # holdout runs are not gate runs: not kept
    assert [e["runs"] for e in _runs_file(rt, "c7")["evals"]] == [2, 1]
    _probe(probes, "c7", "SKILL probe one, edited")                      # new text: the old runs are discarded
    assert _cli(rt, "eval", "--probe", "c7") == 0
    d = _runs_file(rt, "c7")
    assert [e["runs"] for e in d["evals"]] == [1] and d["sha"] != ""
    # the active prompt's history is untouched by probe evals
    assert rt.task_store.run_history(rt.task_store.active_version, "train", history_key(rt.cfg))["runs"] == 0
    assert "probe c7" in capsys.readouterr().out


def test_eval_without_probe_records_nothing(env):
    rt, probes = env
    assert _cli(rt, "eval", "-n", "1") == 0
    assert not list(probes.glob("*.runs.json"))


# -- seed-candidate starts from them ----------------------------------------------------------------------
def test_seed_keeps_the_probes_runs_once(env, capsys):
    rt, probes = env
    store, hkey = rt.task_store, history_key(rt.cfg)
    _probe(probes, "c7", "SKILL seeded from runs")
    assert _cli(rt, "eval", "--probe", "c7", "-n", "3") == 0
    assert _cli(rt, "eval", "--probe", "c7", "-n", "2") == 0
    want = {}
    for ev in _runs_file(rt, "c7")["evals"]:
        for t, k in ev["passes"].items():
            want[t] = want.get(t, 0) + k
    capsys.readouterr()
    assert _cli(rt, "seed-candidate", "--probe", "c7") == 0
    out = capsys.readouterr().out
    v = max(h["version"] for h in store.history())
    assert f"seeded candidate v{v} from probe c7" in out and "5 probe run(s) kept" in out
    assert store.run_history(v, "train", hkey) == {"code": hkey, "runs": 5, "passes": want}
    notes = json.loads(store.load(v)["notes"])
    assert notes["mode"] == "seed" and notes["probe_runs"] == 5 and notes["prior_runs"] == 5
    assert all(e["consumed_by"] == v for e in _runs_file(rt, "c7")["evals"])
    ck = json.loads((Path(rt.paths["root"]) / CHECKPOINT).read_text(encoding="utf-8"))
    assert ck["cand_v"] == v and ck["hkey"] == hkey
    # the same runs are never given to a second candidate: a regate of v copies v's history (which has them)
    store.reject(v, "insufficient gain: suite 60/75 vs 70/100, p=0.2 (need < 0.0050)")
    (Path(rt.paths["root"]) / CHECKPOINT).unlink()
    _probe(probes, "c7", "SKILL seeded from runs", regate=v)
    assert _cli(rt, "seed-candidate", "--probe", "c7") == 0
    out = capsys.readouterr().out
    v2 = max(h["version"] for h in store.history())
    assert f"re-gate of v{v} with its 5 run(s) kept)" in out and "plus" not in out
    assert store.run_history(v2, "train", hkey)["runs"] == 5
    assert "probe_runs" not in json.loads(store.load(v2)["notes"])


def test_seed_ignores_runs_of_another_text_or_key(env, capsys):
    rt, probes = env
    store, hkey = rt.task_store, history_key(rt.cfg)
    _probe(probes, "c8", "SKILL first text")
    assert _cli(rt, "eval", "--probe", "c8", "-n", "2") == 0
    path = Path(rt.paths["root"]) / "probes" / "c8.runs.json"
    d = json.loads(path.read_text(encoding="utf-8")); d["hkey"] = "b-000000000000"; path.write_text(json.dumps(d), encoding="utf-8")
    capsys.readouterr()
    assert _cli(rt, "seed-candidate", "--probe", "c8") == 0            # another key: seeded from 0 runs
    v = max(h["version"] for h in store.history())
    assert store.run_history(v, "train", hkey)["runs"] == 0 and "kept" not in capsys.readouterr().out
    assert "consumed_by" not in d["evals"][0]
    (Path(rt.paths["root"]) / CHECKPOINT).unlink()
    store.reject(v, "insufficient gain: x")
    d["hkey"] = hkey; path.write_text(json.dumps(d), encoding="utf-8")
    _probe(probes, "c8", "SKILL second text")                             # another text: not these runs either
    assert _cli(rt, "seed-candidate", "--probe", "c8") == 0
    v2 = max(h["version"] for h in store.history())
    assert store.run_history(v2, "train", hkey)["runs"] == 0


def test_regate_plus_probe_runs_are_both_kept(env, capsys):
    rt, probes = env
    store, hkey = rt.task_store, history_key(rt.cfg)
    active = store.active_version
    old = store.save_candidate(dict(store.load(active), system_prompt="SKILL both"), parent=active, notes="{}")
    store.add_runs(old, "train", {"a": 1, "b": 2}, 2, hkey)
    store.reject(old, "insufficient gain: net -0.17")
    _probe(probes, "both", "SKILL both")
    assert _cli(rt, "eval", "--probe", "both", "-n", "2") == 0
    _probe(probes, "both", "SKILL both", regate=old)
    capsys.readouterr()
    assert _cli(rt, "seed-candidate", "--probe", "both") == 0
    out = capsys.readouterr().out
    v = max(h["version"] for h in store.history())
    assert f"re-gate of v{old} with its 2 run(s) kept, plus 2 from the probe" in out
    h = store.run_history(v, "train", hkey)
    assert h["runs"] == 4 and h["passes"]["a"] == 1 and h["passes"]["b"] == 2
    notes = json.loads(store.load(v)["notes"])
    assert notes["regate_of"] == old and notes["probe_runs"] == 2 and notes["prior_runs"] == 4


# -- the gate on the kept runs (loop side, unchanged code: the v2.7.0 resume path) -------------------------
def test_ten_kept_runs_skip_stage_1_and_look_at_12():
    prior = runs_from_counts("train", CAUSE7, 10)
    for seed in (1, 2, 3):
        ev = Seq(_rows({t: k / 10 for t, k in CAUSE7.items()}, 32, seed))
        cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V407, PCFG, prior=prior)
        assert cand.runs >= 12 and ev.calls == cand.runs - 10 and (cand.runs - 8) % 4 == 0
        assert "extended" in reason                                       # never a stage-1 verdict


def test_the_measured_seed_is_not_ended_by_its_two_runs():
    """v460's 2 runs plus cause7's 10: 12 kept runs, the first look is the extension's (count 34/36)."""
    merged = {t: CAUSE7[t] + V460[t] for t in TASKS}
    prior = runs_from_counts("train", merged, 12)
    ev = Seq(_rows({t: k / 12 for t, k in merged.items()}, 32, 9))
    cand, (p, reason, reg, prom) = evaluate_until_decided(ev, {}, "train", None, V407, PCFG, prior=prior)
    assert cand.runs >= 12 and ev.calls == cand.runs - 12
    assert "net -0.17" not in reason and "[2 candidate runs]" not in reason


def test_kept_runs_without_the_extension_decide_by_stage_1_on_all_of_them():
    pcfg = dict(PCFG, extend_max_runs=0)
    prior = runs_from_counts("train", CAUSE7, 10)
    ev = Seq(_rows(_lift(0.0), 8, 2))
    cand, verdict = evaluate_until_decided(ev, {}, "train", None, V407, pcfg, prior=prior)
    assert cand.runs == 10 and ev.calls == 0                               # no new runs, one decision on 10
