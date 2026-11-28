"""Evaluation: deterministic checks (primary) + optional LLM judge (secondary).

Deterministic checks anchor the score so the model cannot raise it by judging
itself generously. Eval suites live in data/evals/*.yaml and are protected by
the integrity guard.
"""

from __future__ import annotations

import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .agent import Agent, RunResult
from .backends import Backend, BackendError
from .config import DATA_DIR
from .jsonutil import JSONExtractError, extract_json
from .tools import ToolRegistry

JUDGE_SYSTEM = """You are a strict evaluation judge. Given a task, the agent's trace and its
final answer, score from 0.0 to 1.0:
- correctness: is the final answer right and complete?
- efficiency: were steps and tool calls proportionate?
- clarity: is the final answer clear and direct?
Reply with JSON only: {"correctness": 0.0, "efficiency": 0.0, "clarity": 0.0, "note": "<one line>"}"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"correctness": {"type": "number"}, "efficiency": {"type": "number"},
                   "clarity": {"type": "number"}, "note": {"type": "string"}},
    "required": ["correctness", "efficiency", "clarity", "note"],
}


def load_suite(name: str) -> list[dict]:
    data = yaml.safe_load((DATA_DIR / "evals" / f"{name}.yaml").read_text(encoding="utf-8"))
    tasks = data.get("tasks", [])
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate task ids in suite {name}")
    return tasks


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def seed_workspace(task: dict, workspace: Path) -> list[str]:
    """v2.5.0 (suite v3): write a task's `files:` ({relative path: text}) into its fresh workspace
    before the agent runs, so a task can ask for a computation over data the agent must read with a
    tool (no answer the model could 'know'). Paths stay inside the workspace. Returns the paths."""
    files = task.get("files") or {}
    if not isinstance(files, dict):
        raise ValueError(f"task {task.get('id')}: `files` must be a mapping of path -> content")
    root = Path(workspace).resolve()
    out = []
    for rel, content in files.items():
        p = (root / str(rel)).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"task {task.get('id')}: file path escapes the workspace: {rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content), encoding="utf-8")
        out.append(str(rel))
    return out


def check_details(task: dict, run: RunResult, workspace: Path) -> tuple[int, int, list, list]:
    """Return (passed, total, notes, public_notes).

    `notes` may reveal expected values (for humans: CLI, logs). `public_notes` never do;
    only they are shown to the refiner, so it cannot copy answers into prompts."""
    checks = task.get("checks", {})
    answer = run.final_answer or ""
    passed, total, notes, public = 0, 0, [], []

    def fail(note: str, pub: str) -> None:
        notes.append(note)
        if pub not in public:
            public.append(pub)

    for needle in checks.get("answer_contains", []):
        total += 1
        if _norm(str(needle)) in _norm(answer):
            passed += 1
        else:
            fail(f"answer lacks '{needle}'", "final answer is wrong or incomplete")
    if "answer_regex" in checks:
        total += 1
        if re.search(checks["answer_regex"], answer, re.I | re.S):
            passed += 1
        else:
            fail(f"answer does not match /{checks['answer_regex']}/",
                 "final answer is wrong or not in the requested form")
    if "file_equals" in checks:
        total += 1
        spec = checks["file_equals"]
        p = (workspace / spec["path"]).resolve()
        try:
            ok = p.is_relative_to(workspace) and p.is_file() and \
                p.read_text(encoding="utf-8").strip() == str(spec["content"]).strip()
        except (OSError, ValueError):   # v2.8.6 ValueError: a file the agent wrote in another encoding is a failed check, not a crash
            ok = False
        if ok:
            passed += 1
        else:
            fail(f"file {spec['path']} missing or wrong content",
                 f"file {spec['path']} missing or wrong content")
    if "tool_used" in checks:
        total += 1
        if checks["tool_used"] in run.tools_used:
            passed += 1
        else:
            fail(f"did not use {checks['tool_used']}", f"did not use {checks['tool_used']}")
    if "max_steps" in checks:
        total += 1
        if run.steps <= int(checks["max_steps"]) and run.success:
            passed += 1
        else:
            fail(f"took {run.steps} steps (limit {checks['max_steps']})",
                 f"took {run.steps} steps (limit {checks['max_steps']})")
    if total == 0:  # a task must have at least one check
        total, notes, public = 1, ["task has no checks"], ["task has no checks"]
    return passed, total, notes, public


def run_checks(task: dict, run: RunResult, workspace: Path) -> tuple[int, int, list[str]]:
    """Return (passed, total, failure_notes) — full notes, for humans."""
    p, n, notes, _ = check_details(task, run, workspace)
    return p, n, notes


@dataclass
class TaskScore:
    id: str
    det: float
    judge: Optional[float]
    overall: float
    passed: bool
    steps: int
    notes: list = field(default_factory=list)
    trace: str = ""
    backend_error: bool = False
    n_checks: int = 1
    pass_rate: Optional[float] = None   # fraction of repeated runs in which the task fully passed
    public_notes: list = field(default_factory=list)   # notes safe to show the refiner
    answer: str = ""                    # final answer (of a failing run, if any)
    last_output: str = ""               # last tool output of that same run

    def __post_init__(self):
        if self.pass_rate is None:
            self.pass_rate = 1.0 if self.passed else 0.0


@dataclass
class SuiteResult:
    suite: str
    score: float
    tasks: list
    unit: float = 0.0      # score change caused by flipping ONE check on ONE task
    runs: int = 1          # how many repeated evaluations were averaged

    @property
    def backend_errors(self) -> int:
        return sum(1 for t in self.tasks if t.backend_error)

    def passed_ids(self) -> set:
        """Tasks that passed in every repeated run."""
        return {t.id for t in self.tasks if t.passed}

    def pass_rates(self) -> dict:
        return {t.id: t.pass_rate for t in self.tasks}

    def by_id(self) -> dict:
        return {t.id: t for t in self.tasks}


def regressed_tasks(candidate: SuiteResult, baseline: SuiteResult) -> list:
    """Tasks whose pass rate fell by MORE than half (noise-tolerant).

    With 1 run: passed -> failed. With 2 runs: 2/2 -> 0/2 (a 2/2 -> 1/2 flake is tolerated).
    With 3 runs: 3/3 -> 1/3 or worse.
    """
    cand = candidate.pass_rates()
    return sorted(tid for tid, rate in baseline.pass_rates().items()
                  if rate - cand.get(tid, 0.0) > 0.5 + 1e-9)


def pass_counts(result: SuiteResult) -> dict:
    """Task id -> number of runs (out of result.runs) in which the task fully passed."""
    return {t.id: int(round(t.pass_rate * result.runs)) for t in result.tasks}


def combine(results: list) -> SuiteResult:
    """Average repeated SuiteResults of the same prompt and suite."""
    if len(results) == 1:
        return results[0]
    by_task: dict = {}
    for r in results:
        for t in r.tasks:
            by_task.setdefault(t.id, []).append(t)
    tasks = []
    for tid, runs in by_task.items():
        k = len(runs)
        judges = [t.judge for t in runs if t.judge is not None]
        failing = [t for t in runs if not t.passed]
        notes, public = [], []
        for t in failing:
            for n in t.notes:
                if n not in notes:
                    notes.append(n)
            for n in t.public_notes:
                if n not in public:
                    public.append(n)
        rate = sum(1 for t in runs if t.passed) / k
        rep = failing[0] if failing else runs[0]
        tally = [f"passed {sum(1 for t in runs if t.passed)}/{k} runs"] if 0 < rate < 1 else []
        tasks.append(TaskScore(
            id=tid,
            det=round(sum(t.det for t in runs) / k, 4),
            judge=round(sum(judges) / len(judges), 4) if judges else None,
            overall=round(sum(t.overall for t in runs) / k, 4),
            passed=rate == 1.0,
            steps=round(sum(t.steps for t in runs) / k),
            notes=notes + tally,
            trace=rep.trace,
            backend_error=any(t.backend_error for t in runs),
            n_checks=runs[0].n_checks,
            pass_rate=round(rate, 4),
            public_notes=public + tally,
            answer=rep.answer,
            last_output=rep.last_output,
        ))
    score = sum(t.overall for t in tasks) / len(tasks)
    return SuiteResult(results[0].suite, round(score, 4), tasks, unit=results[0].unit, runs=len(results))


class Evaluator:
    def __init__(self, backend: Backend, tools: ToolRegistry, workspace_root: Path,
                 judge_weight: float = 0.3, max_steps: int = 10, logger=None):
        self.backend = backend
        self.tools = tools
        self.root = Path(workspace_root) / "eval"
        self.judge_weight = float(judge_weight)
        self.max_steps = max_steps
        self.log = logger

    def _judge(self, task: dict, run: RunResult) -> Optional[float]:
        if self.judge_weight <= 0:
            return None
        msg = (f"## Task\n{task['prompt']}\n\n## Trace\n{run.trace_text(3000)}\n\n"
               f"## Final answer\n{run.final_answer or '(none)'}")
        try:
            raw = self.backend.chat([{"role": "system", "content": JUDGE_SYSTEM},
                                     {"role": "user", "content": msg}],
                                    schema=JUDGE_SCHEMA, temperature=0.0)
            obj = extract_json(raw)
            vals = [max(0.0, min(1.0, float(obj.get(k, 0.0))))
                    for k in ("correctness", "efficiency", "clarity")]
            return sum(vals) / 3
        except (BackendError, JSONExtractError, TypeError, ValueError):
            return 0.0  # unparsable judgement counts as zero, never as a pass

    def evaluate(self, prompt: dict, suite: str, repeats: int = 1) -> SuiteResult:
        """Evaluate `prompt` on `suite`, averaging `repeats` independent runs (noise control)."""
        return combine(self.evaluate_runs(prompt, suite, repeats))

    def evaluate_runs(self, prompt: dict, suite: str, repeats: int = 1) -> list:
        """The individual runs (one SuiteResult each), so callers can add runs later."""
        runs = []
        for _ in range(max(1, int(repeats))):
            r = self._evaluate_once(prompt, suite)
            runs.append(r)
            if r.backend_errors:  # no point repeating against a broken backend
                break
        return runs

    def _evaluate_once(self, prompt: dict, suite: str) -> SuiteResult:
        tasks = [t for t in load_suite(suite)
                 if all(r in self.tools.names() for r in t.get("requires", []))]
        if not tasks:
            raise ValueError(f"no runnable tasks in suite '{suite}' for this platform")
        run_dir = self.root / uuid.uuid4().hex[:8]
        scores = []
        try:
            for task in tasks:
                ws = run_dir / task["id"]
                ws.mkdir(parents=True, exist_ok=True)
                seed_workspace(task, ws)
                tools = self.tools.with_workspace(ws)
                agent = Agent(self.backend, tools, prompt, max_steps=self.max_steps)
                run = agent.run(task["prompt"])
                p, n, notes, public = check_details(task, run, ws.resolve())
                det = p / n
                judge = self._judge(task, run)
                w = self.judge_weight if judge is not None else 0.0
                overall = (1 - w) * det + w * (judge or 0.0)
                ts = TaskScore(task["id"], round(det, 4), None if judge is None else round(judge, 4),
                               round(overall, 4), p == n and run.success, run.steps,
                               notes + ([f"error: {run.error}"] if run.error else []),
                               run.trace_text(3000),
                               backend_error=bool(run.error and run.error.startswith("backend")),
                               n_checks=n,
                               public_notes=public + ([f"error: {run.error}"] if run.error else []),
                               answer=(run.final_answer or "")[:500],
                               last_output=run.last_observation[:500])
                scores.append(ts)
                if self.log:
                    self.log.debug("eval_task", suite=suite, id=ts.id, det=ts.det, judge=ts.judge,
                                   overall=ts.overall, passed=ts.passed, steps=ts.steps,
                                   notes="; ".join(ts.notes),
                                   answer=(run.final_answer or "")[:300],
                                   last_output=run.last_observation[:300],
                                   repeats_blocked=run.repeat_calls,
                                   trace="" if ts.passed else ts.trace[:2000])
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
        mean = sum(t.overall for t in scores) / len(scores)
        w = self.judge_weight if self.judge_weight > 0 else 0.0
        unit = (1 - w) * min(1.0 / t.n_checks for t in scores) / len(scores)
        return SuiteResult(suite, round(mean, 4), scores, unit=round(unit, 4))
