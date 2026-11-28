"""Command line for Windows, ODroid and Linux.

    python -m isa_core --platform windows-testbed health
    python -m isa_core --platform windows-testbed run "task text" -v
    python -m isa_core --platform windows-testbed eval [--suite train|holdout] [-n RUNS]
    python -m isa_core --platform windows-testbed eval --probe NAME [-n RUNS]   # <state>/probes/NAME.yaml, not recorded
    python -m isa_core --platform windows-testbed seed-candidate --probe NAME   # human seed: next iterate gates it
    python -m isa_core --platform windows-testbed drill            # rollback test (instruction #6)
    python -m isa_core --platform windows-testbed iterate -n 10
    python -m isa_core --platform windows-testbed status | history [--kind meta] | logs | export
    python -m isa_core --platform windows-testbed bench -n 3   # tokens/sec
    python -m isa_core --platform windows-testbed reset-status [--reason "..."]  # human: restart #6 count
    python -m isa_core --platform windows-testbed adopt-seed [--kind meta]   # human: reset to packaged seed
    python -m isa_core --platform windows-testbed adopt-clean   # human: apply prompt hygiene to the active task prompt
    python -m isa_core --platform windows-testbed rollback-to N [--kind meta]   # human: make version N active again
    python -m isa_core manifest                            # human release step (instruction #9)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import PLATFORMS, load_config

# v2.4: set by isa_core.jobrunner while a job runs in-process; polled by iterate after every cycle
# (power policy / CANCEL). None = never stop early.
STOP_HOOK = None

# v2.8.10: <state>/STOP-ITERATE = "stop this iterate at its next check point" (scripts\isa_ctl.py stop-iterate; Windows).
# Not named STOP: runner\STOP stops the RUNNER itself (isa-runner.ps1, jobrunner.tick).
# Polled like the time budget (IterationEngine.run stop_now); cleared (moved to <state>/_released) once it has acted.
STOP_FILE = "STOP-ITERATE"


def _stop_file(rt) -> Path:
    return Path(rt.paths["root"]) / STOP_FILE


def _clear_stop(rt, note: str) -> bool:
    """Move <state>/STOP-ITERATE to <state>/_released/STOP-ITERATE-<UTC stamp>-<note>.txt. True if a file was moved."""
    import time
    src = _stop_file(rt)
    if not src.exists():
        return False
    dst = src.parent / "_released"
    try:
        dst.mkdir(exist_ok=True)
        src.replace(dst / f"{STOP_FILE}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{note}.txt")
        return True
    except OSError as e:
        print(f"[loop] could not clear the {STOP_FILE} file: {e}", file=sys.stderr)
        return False


def _rt(args):
    from .runtime import build_runtime
    cfg = load_config(args.platform, args.config, args.state)
    return build_runtime(cfg)


def cmd_health(args) -> int:
    rt = _rt(args)
    print(f"ISA {__version__} | platform={args.platform} | state={rt.paths['root']}")
    print(f"backend: {rt.cfg['backend']['type']} -> {rt.backend.health()}")
    if rt.refiner is not None:   # v2.6.0: the reflection model must be pulled/served too
        from .backends import BackendError
        try:
            print(f"refiner: {getattr(rt.refiner, 'model', '?')} -> {rt.refiner.health()}")
        except BackendError as e:
            print(f"refiner: {getattr(rt.refiner, 'model', '?')} -> UNAVAILABLE ({e})")
    print(f"tools: {', '.join(rt.tools.names())}")
    print(f"task prompt v{rt.task_store.active_version}, meta prompt v{rt.meta_store.active_version}")
    from .integrity import IntegrityError, verify_manifest
    try:
        notes = verify_manifest()
        print("integrity: OK" + (f" ({len(notes)} notes)" if notes else ""))
    except IntegrityError as e:
        print(f"integrity: FAIL\n{e}")
        return 2
    return 0


def cmd_run(args) -> int:
    rt = _rt(args)
    res = rt.run_task(args.task)
    print(f"\nAnswer: {res.final_answer}")
    print(f"steps={res.steps} success={res.success} tools={res.tools_used}"
          + (f" error={res.error}" if res.error else ""))
    if args.verbose:
        print("\n" + res.trace_text(20000))
    rt.logger.close()
    return 0 if res.success else 1


PROBE_NAME = r"^[A-Za-z0-9_-]{1,40}$"
PROBE_FIELDS = ("system_prompt", "tool_guidance")
PROBE_MODEL = r"^[A-Za-z0-9._:/-]{1,80}$"   # v2.8.3: probe `model:` = a task-model tag to evaluate the probe on


def load_probe(rt, name: str) -> dict:
    """v2.6.2: a hand-written task prompt to evaluate as a diagnostic (`eval --probe NAME`).
    Read from <state>/probes/NAME.yaml; only the agent-facing fields are taken (missing ones keep the active
    prompt's text). Never saved to the prompt store and never recorded in the active prompt's run history, so
    the gate, the pooled history and the #6 count are unaffected (v2.8.1: its train runs are kept in
    probes/NAME.runs.json for seed-candidate, see record_probe_runs)."""
    import re
    from pathlib import Path
    import yaml
    from .loop import MAX_PROMPT_CHARS
    if not re.match(PROBE_NAME, name or ""):
        raise ValueError("probe name must be 1-40 letters, digits, _ or -")
    path = Path(rt.paths["root"]) / "probes" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"probe not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not (any(isinstance(data.get(k), str) for k in PROBE_FIELDS) or "model" in data):
        raise ValueError(f"probe {name}: needs system_prompt and/or tool_guidance text, or a model")
    prompt = dict(rt.task_store.load())
    for k in PROBE_FIELDS:
        if k in data:
            if not isinstance(data[k], str) or len(data[k]) > MAX_PROMPT_CHARS:
                raise ValueError(f"probe {name}: {k} must be text of at most {MAX_PROMPT_CHARS} chars")
            prompt[k] = data[k]
    prompt["probe"] = name
    if "model" in data:                     # v2.8.3: evaluate on another task model (e.g. a Q8_0 tag)
        if not isinstance(data["model"], str) or not re.match(PROBE_MODEL, data["model"]):
            raise ValueError(f"probe {name}: model must be a model tag (letters, digits, . _ : / -; at most 80)")
        prompt["probe_model"] = data["model"]
    if data.get("regate") is not None:      # v2.7.0: `regate: NNN` = re-gate that rejected version (seed-candidate)
        if not str(data["regate"]).isdigit():
            raise ValueError(f"probe {name}: regate must be a version number")
        prompt["regate"] = int(data["regate"])
    return prompt


def _probe_sha(fields: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps([str(fields.get(k, "")) for k in PROBE_FIELDS]).encode()).hexdigest()[:16]


def probe_runs_path(rt, name: str) -> Path:
    return Path(rt.paths["root"]) / "probes" / f"{name}.runs.json"


def record_probe_runs(rt, name: str, prompt: dict, suite: str, result) -> dict:
    """v2.8.1: keep a probe's runs on the gate suite (train) in <state>/probes/NAME.runs.json, keyed by the probe
    text (sha) and the history key, so `seed-candidate` can start the seeded candidate from them. They are
    independent samples of the probe on the task model, exactly what the gate pools; today they were thrown
    away and the seed was re-gated from 0 runs, where a 2-run net <= 0 ends it (v460, 2026-11-03). Runs of
    another probe text or key are discarded. The prompt store and the active prompt's history are untouched."""
    from .loop import _now, history_key
    if suite != "train" or result.backend_errors:
        return {}
    sha, hkey = _probe_sha(prompt), history_key(rt.cfg)
    path = probe_runs_path(rt, name)
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    if not isinstance(data, dict) or data.get("sha") != sha or data.get("hkey") != hkey:
        data = {"probe": name, "sha": sha, "hkey": hkey, "evals": []}
    passes = {t.id: int(round(t.pass_rate * result.runs)) for t in result.tasks}
    data["evals"].append({"at": _now(), "session": rt.logger.session_id, "runs": int(result.runs), "passes": passes})
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)
    return data


def probe_runs(rt, name: str, fields: dict) -> tuple[dict, list]:
    """v2.8.1: the probe's recorded runs not yet given to a seeded candidate, for the current probe text and
    history key: ({"runs": n, "passes": {task: k}}, eval indices to mark as consumed)."""
    from .loop import history_key
    path = probe_runs_path(rt, name)
    out: dict = {"runs": 0, "passes": {}}
    if not path.exists():
        return out, []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out, []
    if not isinstance(data, dict) or data.get("sha") != _probe_sha(fields) or data.get("hkey") != history_key(rt.cfg):
        return out, []
    used = []
    for i, ev in enumerate(data.get("evals") or []):
        if not isinstance(ev, dict) or ev.get("consumed_by") is not None or int(ev.get("runs", 0)) <= 0:
            continue
        out["runs"] += int(ev["runs"])
        for t, k in (ev.get("passes") or {}).items():
            out["passes"][t] = out["passes"].get(t, 0) + int(k)
        used.append(i)
    return out, used


def consume_probe_runs(rt, name: str, used: list, cand_v: int) -> None:
    path = probe_runs_path(rt, name)
    if not used or not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    for i in used:
        data["evals"][i]["consumed_by"] = int(cand_v)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def cmd_eval(args) -> int:
    """v2.5.0: `-n RUNS` (1..10) averages independent runs and prints per-task pass counts
    (suite base rates for a suite design or gate simulation); runs are not recorded in history.
    v2.6.2: `--probe NAME` evaluates <state>/probes/NAME.yaml instead of the active prompt (diagnostic).
    v2.8.1: a probe's train runs are kept in probes/NAME.runs.json for seed-candidate (record_probe_runs)."""
    rt = _rt(args)
    n = max(1, min(10, int(getattr(args, "n", 1) or 1)))
    probe = getattr(args, "probe", None)
    try:
        prompt = load_probe(rt, probe) if probe else rt.task_store.load()
    except (ValueError, FileNotFoundError) as e:
        print(f"eval: {e}", file=sys.stderr)
        rt.logger.close()
        return 2
    model = prompt.pop("probe_model", None) if probe else None
    if model:
        # v2.8.3: the probe runs on another task model. The runtime is rebuilt with that backend model only, so
        # the runs are keyed by its own history key (probes/NAME.runs.json; they can never seed the active key)
        # and nothing is recorded in any prompt's history.
        import copy
        from .runtime import build_runtime
        cfg = copy.deepcopy(rt.cfg)
        cfg["backend"]["model"] = model
        rt.logger.close()
        rt = build_runtime(cfg)
        from .backends import BackendError
        try:
            state = rt.backend.health()
        except BackendError as e:
            state = f"unreachable: {e}"
        if "not listed" in state or state.startswith("unreachable"):
            print(f"eval: model {model} is not available ({state}); pull it first", file=sys.stderr)
            rt.logger.close()
            return 2
    r = rt.evaluator.evaluate(prompt, args.suite, repeats=n)
    if probe:
        try:                      # keeping the runs must never fail the eval itself
            record_probe_runs(rt, probe, prompt, args.suite, r)
        except (OSError, ValueError, TypeError, AttributeError) as e:
            print(f"eval: could not keep the probe's runs: {e}", file=sys.stderr)
    what = f"probe {probe} on task v{rt.task_store.active_version}" if probe else f"task v{rt.task_store.active_version}"
    if model:
        what += f" [model {model}]"
    print(f"{args.suite} score ({what}, {r.runs} run(s)): {r.score:.3f}")
    for t in r.tasks:
        judge = "-" if t.judge is None else f"{t.judge:.2f}"
        k = int(round(t.pass_rate * r.runs))
        print(f"  {t.id:<16} pass={k}/{r.runs} overall={t.overall:.2f} checks={t.det:.2f} judge={judge} "
              f"steps={t.steps} {'; '.join(t.notes)}")
    passes = sum(int(round(t.pass_rate * r.runs)) for t in r.tasks)
    print(f"[eval] {what}: {passes}/{len(r.tasks) * r.runs} passed, " + " ".join(
        f"{t.id}={int(round(t.pass_rate * r.runs))}" for t in r.tasks))
    rt.logger.close()
    return 0


def cmd_seed_candidate(args) -> int:
    """v2.6.3 (the owner option 3, 10-27): save a hand-written probe as an ordinary candidate of the active
    prompt and checkpoint it, so the NEXT iterate evaluates it in cycle 1 through the unchanged gate
    (the v2.5.4 resume path: no refiner call, runs recorded one by one, promoted only if the gate passes,
    rejected otherwise). Refused while another candidate is pending, for a duplicate of any earlier
    prompt, or when it adds a train answer literal. The candidate's notes say it was seeded.
    v2.8.1: the probe's own `eval --probe` runs (same text and history key) are copied in as the candidate's
    first runs (notes: probe_runs), as the regate path copies a rejected version's runs."""
    from .loop import CHECKPOINT, _has_literal, _now, answer_literals, diff_lines, duplicate_of, history_key
    rt = _rt(args)
    store = rt.task_store
    try:
        prompt = load_probe(rt, args.probe)
        if prompt.get("probe_model"):
            raise ValueError(f"probe {args.probe} names a model; a model probe is a diagnostic and cannot be seeded")
        root = Path(rt.paths["root"])
        if (root / CHECKPOINT).exists():
            raise ValueError("a candidate is already pending (cycle-checkpoint.json); let the next iterate decide it first")
        fields = {k: prompt[k] for k in PROBE_FIELDS}
        dup = duplicate_of(store, fields)
        regate = prompt.get("regate")
        if dup and regate is None:
            raise ValueError(f"probe {args.probe} is identical to v{dup[0]} ({dup[1]})")
        if regate is not None:
            # v2.7.0: re-gate a candidate the OLD gate rejected for insufficient gain under the extended gate
            # (stage 1 is unchanged, so its same-key runs are the sequential design's first stage: copied,
            # not repeated). Refused unless the probe is identical to that rejected version.
            if not dup or dup[0] != regate or dup[1] != "rejected":
                raise ValueError(f"probe {args.probe}: regate {regate} must be a rejected version identical to the probe"
                                 + (f" (found v{dup[0]} {dup[1]})" if dup else " (no identical version)"))
            if "regression" in str(next((h.get("reason") for h in store.history() if h["version"] == regate), "")):
                raise ValueError(f"probe {args.probe}: v{regate} was rejected as a regression; not re-gated")
        active_v = store.active_version
        current = store.load(active_v)
        cur_text = str(current.get("system_prompt", "")) + "\n" + str(current.get("tool_guidance", ""))
        new_text = fields["system_prompt"] + "\n" + fields["tool_guidance"]
        leaked = [v for v in answer_literals("train") if _has_literal(new_text, v) and not _has_literal(cur_text, v)]
        if leaked:
            raise ValueError(f"probe {args.probe} adds {len(leaked)} train answer literal(s)")
    except (ValueError, FileNotFoundError) as e:
        print(f"seed-candidate: {e}", file=sys.stderr)
        rt.logger.close()
        return 2
    added, removed = diff_lines(current, fields["system_prompt"], fields["tool_guidance"])
    hkey = history_key(rt.cfg)
    prior = dict(store.run_history(regate, "train", hkey)) if regate is not None else {"runs": 0, "passes": {}}
    prior["passes"] = dict(prior.get("passes") or {})
    # v2.8.1: the probe's own `eval --probe` runs (same text, same key; not yet given to a candidate) are the seeded
    # candidate's first runs. With more than max_repeats kept the loop goes straight to the extension's next look
    # (resume path), so a probe that met #2 over 10 runs is judged on 12+ runs, never on a 2-run net.
    kept, used = probe_runs(rt, args.probe, fields)
    for t, k in kept["passes"].items():
        prior["passes"][t] = prior["passes"].get(t, 0) + int(k)
    prior["runs"] = int(prior.get("runs", 0)) + int(kept["runs"])
    note = {"analysis": f"human seed from probe {args.probe} (not written by the refiner)",
            "mode": "seed", "seed": args.probe, "added": added, "removed": removed}
    if regate is not None:
        note.update({"regate_of": regate, "prior_runs": int(prior.get("runs", 0))})
    if kept["runs"] > 0:
        note.update({"probe_runs": int(kept["runs"]), "prior_runs": int(prior.get("runs", 0))})
    cand_v = store.save_candidate(fields, parent=active_v, notes=json.dumps(note))
    if int(prior.get("runs", 0)) > 0:
        store.add_runs(cand_v, "train", prior["passes"], int(prior["runs"]), hkey)
    consume_probe_runs(rt, args.probe, used, cand_v)
    ck = {"cand_v": cand_v, "active_v": active_v, "hkey": hkey, "cycle": 1, "at": _now(), "seed": args.probe}
    tmp = root / (CHECKPOINT + ".tmp")
    tmp.write_text(json.dumps(ck), encoding="utf-8")
    tmp.replace(root / CHECKPOINT)
    print(f"seeded candidate v{cand_v} from probe {args.probe} (parent v{active_v}, +{len(added)}/-{len(removed)} lines"
          + (f"; re-gate of v{regate} with its {int(prior['runs']) - int(kept['runs'])} run(s) kept" if regate is not None else "")
          + ((f", plus {int(kept['runs'])} from the probe" if regate is not None else f"; {int(kept['runs'])} probe run(s) kept")
             if kept["runs"] > 0 else "")
          + "); the next iterate evaluates it in cycle 1 through the gate")
    rt.logger.close()
    return 0


DRILL_STOPPED_RC = 3     # v2.5.3: the drill stopped between runs on request (power change); runs kept


def cmd_drill(args) -> int:
    from .loop import StopRequested
    rt = _rt(args)
    eng = rt.engine()
    eng.should_stop = STOP_HOOK
    try:
        ok = eng.rollback_drill()
    except StopRequested as e:
        print(f"[drill] stopped: {e}; it resumes when it runs again")
        return DRILL_STOPPED_RC
    finally:
        rt.logger.close()
    return 0 if ok else 1


def cmd_iterate(args) -> int:
    rt = _rt(args)
    # v2.8.10: a STOP-ITERATE file that is already there was written for an earlier job: clear it, do not obey it
    if _clear_stop(rt, "stale"):
        print("[loop] ignored a STOP-ITERATE file left from before this job (moved to _released)")
    out = rt.engine().run(args.n, should_stop=STOP_HOOK, stop_now=_stop_file(rt).exists)
    _clear_stop(rt, "acted")
    print(json.dumps({k: v for k, v in out.items() if k != "status"}, indent=2))
    st = out["status"]
    print(f"clean cycles: {st['clean_cycles']} (with a candidate: {st.get('candidate_cycles', 0)}) "
          f"| drill passed: {st['rollback_drill_passed']} "
          f"| phase 2 unlocked: {st['phase2_unlocked']}")
    rt.logger.close()
    return 0


def cmd_status(args) -> int:
    from .config import state_paths
    from .loop import load_status
    cfg = load_config(args.platform, args.config, args.state)
    print(json.dumps(load_status(state_paths(cfg)["root"]), indent=2))
    return 0


def cmd_history(args) -> int:
    from .config import state_paths
    from .prompts import PromptStore
    cfg = load_config(args.platform, args.config, args.state)
    store = PromptStore(state_paths(cfg)["prompts"], args.kind)
    for h in store.history():
        print(f"v{h['version']:<4} {h['status']:<12} score={h.get('score')} parent={h.get('parent')} "
              f"{h.get('reason', '')}")
    return 0


def cmd_logs(args) -> int:
    from .config import state_paths
    from .log import ISALogger
    cfg = load_config(args.platform, args.config, args.state)
    lg = ISALogger.__new__(ISALogger)  # read-only listing; do not open a new session
    lg.log_dir = state_paths(cfg)["logs"]
    for s in ISALogger.list_sessions(lg):
        print(f"{s['session']}  {s['started']} -> {s['ended']}  {s['entries']} entries  {s['kb']} KB")
    return 0


def cmd_export(args) -> int:
    from .runtime import export_bundle
    rt = _rt(args)
    rt.logger.close()
    print(f"exported: {export_bundle(rt)}")
    return 0


def cmd_bench(args) -> int:
    """Throughput check: one agent-sized prompt, N runs (compare CPU vs Vulkan, 3B vs 7B)."""
    import time
    rt = _rt(args)
    msgs = [{"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": "Write a Python function that returns the n-th prime, "
                                        "with a docstring and two doctests."}]
    rows = []
    for i in range(args.n):
        t0 = time.monotonic()
        out = rt.backend.chat(msgs, max_tokens=256, temperature=0.0)
        dt = time.monotonic() - t0
        usage = getattr(rt.backend, "last_usage", None) or {}
        toks = usage.get("completion_tokens") or max(1, len(out) // 4)
        rows.append((dt, toks))
        print(f"run {i + 1}: {dt:6.1f}s  {toks} tokens  {toks / dt:5.1f} tok/s"
              + ("" if usage else "  (tokens estimated)"))
    if len(rows) > 1:  # first run includes model load
        warm = rows[1:]
        print(f"warm average: {sum(t for _, t in warm) / sum(d for d, _ in warm):.1f} tok/s")
    rt.logger.metric("bench", model=rt.cfg["backend"].get("model", ""), runs=len(rows),
                     tok_per_s=round(rows[-1][1] / rows[-1][0], 2))
    rt.logger.close()
    return 0


def cmd_adopt_seed(args) -> int:
    """Human override: make the packaged seed prompt the active version (new version number,
    full history kept, previous version stays available for rollback)."""
    import yaml
    from .config import DATA_DIR, state_paths
    from .prompts import PromptStore
    cfg = load_config(args.platform, args.config, args.state)
    store = PromptStore(state_paths(cfg)["prompts"], args.kind)
    seed = yaml.safe_load((DATA_DIR / "prompts" / f"{args.kind}_v1.yaml").read_text(encoding="utf-8"))
    fields = {k: v for k, v in seed.items() if k in ("system_prompt", "tool_guidance", "instructions")}
    before = store.active_version
    current = store.load()
    if all(str(current.get(k, "")).strip() == str(v).strip() for k, v in fields.items()):
        print(f"{args.kind} prompt v{before} already equals the packaged seed; nothing to do")
        return 0
    v = store.save_candidate(fields, parent=before, notes=f"human: adopt packaged seed (ISA {__version__})")
    store.promote(v)
    if args.kind == "meta":  # a human-chosen meta prompt is not on automatic probation
        from .loop import load_status, save_status
        st = load_status(state_paths(cfg)["root"])
        if st.get("meta_probation"):
            st["meta_probation"] = None
            save_status(state_paths(cfg)["root"], st)
    print(f"{args.kind} prompt: v{before} -> v{v} (packaged seed). Undo: history shows v{before}.")
    return 0


def cmd_adopt_clean(args) -> int:
    """Human override (v2.3.4): apply the candidate hygiene rules (editing notes, refiner vocabulary,
    guidance for unregistered tools, duplicate lines) to the ACTIVE task prompt. It can only remove
    lines, never add text. No-op if nothing would be removed.
    v2.3.7: the cleaned prompt is a candidate, not adopted blindly. The source version's pooled history
    is topped up to promotion.min_history runs, the candidate is evaluated promotion.max_repeats runs,
    and it becomes active only if no task regresses (the loop's harm test, harm_alpha). Otherwise it is
    rejected and the active version does not change (v30 lesson: removing one bogus line collapsed
    gcd/fib20/count_txt on the 3B model)."""
    from .loop import clean_prompt_text, harm_check
    rt = _rt(args)
    try:
        return _adopt_clean(rt, clean_prompt_text, harm_check)
    finally:
        rt.logger.close()


def _adopt_clean(rt, clean_prompt_text, harm_check) -> int:
    from .evaluator import combine, pass_counts
    from .backends import BackendError
    store = rt.task_store
    pcfg = rt.cfg["promotion"]
    before = store.active_version
    current = store.load()
    removed: list = []
    fields, dups = {}, 0
    for k in ("system_prompt", "tool_guidance"):
        txt, _n, d = clean_prompt_text(str(current.get(k, "")), "", removed)
        fields[k], dups = txt, dups + d
    if not removed and not dups:
        print(f"task prompt v{before}: nothing to clean; no change")
        return 0
    if not fields["system_prompt"]:
        print(f"task prompt v{before}: cleaning would leave an empty system_prompt; no change")
        return 1
    for r in removed:
        print(f"would remove: {r}")
    if dups:
        print(f"would remove {dups} duplicate line(s)")
    hkey = rt.engine(echo=None).hkey
    # 1. source history (the reference the cleaned prompt must not fall below)
    need = int(pcfg.get("min_history", 0)) - store.run_history(before, "train", hkey)["runs"]
    if need > 0:
        print(f"topping up v{before} history: {need} run(s)")
        res = combine(rt.evaluator.evaluate_runs(store.load(), "train", repeats=need))
        if res.backend_errors:
            raise BackendError(f"{res.backend_errors} task(s) hit backend errors scoring v{before}")
        store.add_runs(before, "train", pass_counts(res), res.runs, hkey)
    hist = store.run_history(before, "train", hkey)
    # 2. candidate
    v = store.save_candidate(fields, parent=before,
                             notes=f"human: adopt-clean of v{before} (ISA {__version__}); removed: "
                                   + " | ".join(r[:120] for r in removed) + (f"; {dups} duplicate line(s)" if dups else ""))
    m = max(int(pcfg.get("repeats", 1)), int(pcfg.get("max_repeats", 1)))
    print(f"evaluating v{v} (cleaned): {m} run(s) vs v{before} history {hist['runs']} run(s)")
    cand = combine(rt.evaluator.evaluate_runs(store.load(v), "train", repeats=m))
    if cand.backend_errors:
        store.reject(v, "adopt-clean: backend errors during evaluation")
        raise BackendError(f"{cand.backend_errors} task(s) hit backend errors scoring v{v}; v{before} stays active")
    store.set_score(v, cand.score)
    harmed, reason = harm_check(cand, hist, float(pcfg.get("harm_alpha", 0.05)))
    counts = pass_counts(cand)
    print("  " + ", ".join(f"{t} {counts[t]}/{cand.runs} (v{before} {hist['passes'].get(t, 0)}/{hist['runs']})"
                           for t in sorted(counts)))
    rt.logger.log("INFO" if not harmed else "WARN", "adopt_clean", source=before, candidate=v,
                  promoted=not harmed, reason=reason, runs=cand.runs)
    if harmed:
        store.reject(v, f"adopt-clean refused: {reason}")
        print(f"REFUSED: {reason}. v{before} stays active; v{v} marked rejected.")
        return 1
    store.promote(v, cand.score)
    store.add_runs(v, "train", counts, cand.runs, hkey)   # these runs are evaluations of the new active prompt
    print(f"task prompt: v{before} -> v{v} (hygiene cleanup, no task regression). Undo: rollback-to {before}.")
    return 0


def cmd_rollback_to(args) -> int:
    """Human override (v2.3.6): make an earlier prompt version active again (e.g. after a human edit
    turned out worse). The current version is marked rolled_back; pooled history of N is kept."""
    from .config import state_paths
    from .prompts import PromptStore
    cfg = load_config(args.platform, args.config, args.state)
    store = PromptStore(state_paths(cfg)["prompts"], args.kind)
    before = store.active_version
    if args.version == before:
        print(f"{args.kind} prompt v{before} is already active; no change")
        return 0
    entry = store._load_index()["versions"].get(str(args.version))
    if entry is None:
        print(f"{args.kind} prompt v{args.version} does not exist; no change")
        return 1
    if entry.get("status") not in ("retired", "rolled_back"):   # only versions that were active before
        print(f"{args.kind} prompt v{args.version} was never active (status {entry.get('status')}); no change")
        return 1
    try:
        store.rollback_to(args.version)
    except FileNotFoundError as e:
        print(f"{e}; no change")
        return 1
    if args.kind == "meta":
        from .loop import load_status, save_status
        st = load_status(state_paths(cfg)["root"])
        if st.get("meta_probation"):
            st["meta_probation"] = None
            save_status(state_paths(cfg)["root"], st)
    print(f"{args.kind} prompt: v{before} -> v{args.version} (human rollback). v{before} marked rolled_back.")
    return 0


def cmd_reset_status(args) -> int:
    """Human step: restart the instruction-#6 count (clean cycles, drill, Phase 2 unlock), e.g. after a
    code release. The old status.json is archived first; prompts and logs are not touched."""
    import shutil
    from datetime import datetime, timezone
    from .config import state_paths
    from .loop import DEFAULT_STATUS, load_status, save_status
    cfg = load_config(args.platform, args.config, args.state)
    root = state_paths(cfg)["root"]
    old = load_status(root)
    src = root / "status.json"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archived = None
    if src.exists():
        archived = root / f"status-{stamp}.json"
        shutil.copy2(src, archived)
    new = dict(DEFAULT_STATUS)
    new.update({"reset_at": stamp, "reset_reason": args.reason, "code_version": __version__})
    save_status(root, new)
    print(f"status reset (was: clean_cycles={old['clean_cycles']}, drill passed={old['rollback_drill_passed']}, "
          f"phase 2 unlocked={old['phase2_unlocked']})")
    print(f"archived: {archived}" if archived else "no previous status.json")
    print("next: run `drill`, then `iterate` (both are needed again before Phase 2 can unlock)")
    return 0


def cmd_manifest(args) -> int:
    from .integrity import write_manifest
    print(f"wrote {write_manifest()}")
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):   # progress shows up live when output goes to a log file
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="isa", description=f"ISA {__version__}")
    ap.add_argument("--platform", choices=PLATFORMS, default="windows-testbed" if sys.platform == "win32" else "linux")
    ap.add_argument("--config", help="optional user YAML merged over platform defaults")
    ap.add_argument("--state", help="state directory (prompts, logs, workspace)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    p = sub.add_parser("run"); p.add_argument("task"); p.add_argument("-v", "--verbose", action="store_true")
    p = sub.add_parser("eval"); p.add_argument("--suite", choices=("train", "holdout", "pilot"), default="train")  # pilot (11-11): data/evals/pilot.yaml,
    # candidate suite tasks measured on the active prompt; not in BEHAVIOR_FILES or the manifest, never used by iterate, nothing recorded
    p.add_argument("-n", type=int, default=1, help="independent runs to average (1..10)")
    p.add_argument("--probe", default=None, help="evaluate <state>/probes/NAME.yaml (diagnostic; v2.8.1: its train runs are kept for seed-candidate)")
    sub.add_parser("drill")
    p = sub.add_parser("seed-candidate", help="human: gate a probe as the next candidate (v2.6.3)")
    p.add_argument("--probe", required=True)
    p = sub.add_parser("iterate"); p.add_argument("-n", type=int, default=10)
    sub.add_parser("status")
    p = sub.add_parser("history"); p.add_argument("--kind", choices=("task", "meta"), default="task")
    sub.add_parser("logs")
    sub.add_parser("export")
    sub.add_parser("manifest")
    p = sub.add_parser("reset-status", help="restart the clean-cycle/drill count (human, archived)")
    p.add_argument("--reason", default="code release")
    p = sub.add_parser("adopt-seed", help="make the packaged seed prompt active (human override)")
    p.add_argument("--kind", choices=("task", "meta"), default="task")
    sub.add_parser("adopt-clean", help="apply prompt hygiene to the active task prompt (human override)")
    p = sub.add_parser("rollback-to", help="make an earlier prompt version active (human override)")
    p.add_argument("version", type=int); p.add_argument("--kind", choices=("task", "meta"), default="task")
    p = sub.add_parser("bench"); p.add_argument("-n", type=int, default=3)
    args = ap.parse_args(argv)
    handler = globals()[f"cmd_{args.cmd.replace('-', '_')}"]
    from .backends import BackendError
    from .integrity import IntegrityError
    try:
        return handler(args)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except BackendError as e:
        print(f"backend error: {e}\nCheck the inference server (Ollama / llama-server / RKLLM shim), then run `health`.")
        return 3
    except IntegrityError as e:
        print(f"integrity halt: {e}\nIf the change was intentional, approve it with `python -m isa_core manifest`.")
        return 4
