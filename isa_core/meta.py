"""Phase 2 — bounded recursion (instruction #9). Depth is capped at 1.

Level 0: task prompt          (refined by the loop, Phase 1)
Level 1: meta-prompt          (the refiner's instructions; optimised HERE)
Level 2: meta-optimizer prompt (data/prompts/meta_optimizer.yaml) — FIXED, integrity-protected.
          Nothing in this codebase writes it; there is no level 3.

A meta-prompt candidate is judged by the quality of the task prompt it produces,
measured on the HOLDOUT suite (never shown to any refiner). It is promoted only if
  the promotion gate (loop.decide: per-task binomial test by default) passes on HOLDOUT
  against the active meta-prompt's produced prompt, and P_candidate shows no task-level
  regression on TRAIN against the active task prompt's pooled history.
Produced task prompts are discarded here; task promotion happens only via the Phase 1 gate.
A promoted meta-prompt enters probation; loop.py rolls it back on the next task-level regression.
"""

from __future__ import annotations

import json
import re

import yaml

from .backends import Backend, BackendError
from .config import DATA_DIR
from .evaluator import Evaluator, SuiteResult, combine, pass_counts
from .jsonutil import JSONExtractError, extract_json
from .loop import (MAX_PROMPT_CHARS, BudgetReached, decide, evaluate_until_decided, focus_tasks, history_key,
                   propose, reply_diag, runs_from_counts)
from .prompts import PromptStore

RECURSION_DEPTH = 1

# v2.3.11: "instructions" first. Constrained decoding emits properties in schema order, so a long
# analysis (#12: 8381 chars, finish=length at max_tokens 2048) can no longer cut off the instructions.
META_SCHEMA = {
    "type": "object",
    "properties": {"instructions": {"type": "string"}, "analysis": {"type": "string"}},
    "required": ["instructions", "analysis"],
}
# v2.8.8: 3072 -> 1792. The 14B reflection model copies the instructions and then repeats sentences until the
# cap (every meta step on the 14B ended finish=length at ~17,000 raw chars, 4,200-5,900 after de-duplication), so
# a larger cap only lengthens the loop. 1792 tokens is 7,100-10,200 chars at 4-5.7 chars per token (5.7 measured
# on the cut replies): room for a full MAX_PROMPT_CHARS (6000) text, at about 60 % of the generation time. finish=length on a meta
# reply is therefore the normal case, handled by salvage_partial + trim_to; schema maxLength is not used (a
# hard cut needs the same clean-up, and the analysis field written after the instructions is never read).
META_MAX_TOKENS = 1792
CHECKPOINT = "meta-checkpoint.json"   # v2.8.8: the meta candidate under evaluation (state/prompts/meta)
CAND_SUITE = "holdout-cand"           # run history of a meta candidate's produced prompt: never the reference pool


def salvage_field(raw: str, field: str):
    """Value of a complete JSON string field in a reply that is not valid JSON as a whole
    (e.g. cut off later at max_tokens). None if the field or its closing quote is missing."""
    import re
    m = re.search(r'"%s"\s*:\s*"' % re.escape(field), raw or "")
    if not m:
        return None
    try:
        val, _ = json.JSONDecoder().raw_decode(raw[m.end() - 1:])
    except (json.JSONDecodeError, ValueError):
        return None
    return val if isinstance(val, str) else None


def load_optimizer_prompt() -> str:
    data = yaml.safe_load((DATA_DIR / "prompts" / "meta_optimizer.yaml").read_text(encoding="utf-8"))
    return data["instructions"]


def salvage_partial(raw: str, field: str):
    """v2.3.13: text of a JSON string field that was cut off (finish=length), cleaned for reuse:
    complete sentences only, repeated sentences/lines dropped (the 3B model loops: #13 wrote a
    17,674-char instructions field). None if nothing usable remains."""
    import re
    m = re.search(r'"%s"\s*:\s*"' % re.escape(field), raw or "")
    if not m:
        return None
    body = raw[m.end():]
    text = None
    for cut in range(0, 8):                     # drop a partial escape sequence at the end
        try:
            text = json.loads('"' + body[:len(body) - cut] + '"')
            break
        except (json.JSONDecodeError, ValueError):
            continue
    if not text:
        return None
    out = dedupe_sentences(text).splitlines()
    while out and not out[-1].strip():
        out.pop()
    if out:                                      # the last sentence was cut mid-way unless it ends cleanly
        last = re.split(r"(?<=[.!?])\s+", out[-1])
        if last and not re.search(r"[.!?:)\]\"']$", last[-1]):
            last = last[:-1]
        out[-1] = " ".join(last)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return cleaned or None


def dedupe_sentences(text: str) -> str:
    """Repeated sentences/lines dropped (first occurrence kept, order kept). v2.6.0: also applied to a
    complete reply that is over MAX_PROMPT_CHARS (phone 10-23: the 3B wrote 9,385 chars of repeated
    rules; finish was not "length", so salvage_partial never ran and the step was lost)."""
    import re
    out, seen = [], set()
    for line in text.splitlines():
        kept = []
        for sent in re.split(r"(?<=[.!?])\s+", line.strip()):
            key = re.sub(r"\W+", " ", sent).strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            kept.append(sent.strip())
        out.append(" ".join(kept))
    return "\n".join(out)


def trim_to(text: str, limit: int) -> str:
    """v2.8.8: whole sentences (then whole lines) dropped from the end until the text fits `limit` chars."""
    import re
    lines = text.splitlines()
    while lines and len("\n".join(lines)) > limit:
        sents = re.split(r"(?<=[.!?])\s+", lines[-1].strip())
        if len(sents) > 1:
            lines[-1] = " ".join(sents[:-1])
        else:
            lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()
    return "\n".join(lines).strip()


def _canon(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _sentence_keys(text: str) -> set:
    """Sentences of a text as dedupe_sentences compares them (case and punctuation ignored)."""
    keys = set()
    for line in (text or "").splitlines():
        for sent in re.split(r"(?<=[.!?])\s+", line.strip()):
            key = re.sub(r"\W+", " ", sent).strip().lower()
            if key:
                keys.add(key)
    return keys


class MetaOptimizer:
    def __init__(self, cfg: dict, backend: Backend, evaluator: Evaluator,
                 task_store: PromptStore, meta_store: PromptStore, logger=None, echo=print,
                 refiner_backend: Backend | None = None, propose_extra=None):
        assert RECURSION_DEPTH == 1, "recursion depth is fixed at 1"
        self.cfg = cfg
        self.backend = backend
        # v2.6.0: meta proposals and the produced task prompts use the reflection model (as the task
        # loop's refiner does); holdout/train scoring stays on the evaluator's task model.
        self.refiner = refiner_backend or backend
        self.propose_extra = propose_extra or (lambda: {})   # tools_text / pool for propose()
        self.evaluator = evaluator
        self.tasks = task_store
        self.meta = meta_store
        self.log = logger
        self.echo = echo or (lambda *_: None)
        self.why = ""

    def _outcomes(self, events: list | None = None, n: int = 10) -> str:
        """Outcome of each recent refinement. v2.3.4: built from the loop's refiner events, so
        proposals discarded before evaluation (no_candidate, with the stripped lines) are visible;
        rollback-drill candidates are never listed (they are canned, not the refiner's work)."""
        if events:
            out = []
            for e in events[-n:]:
                row = f"- cycle {e.get('cycle')}: {e.get('outcome')}: {e.get('reason', '')}"
                if e.get("stripped"):
                    row += " | removed lines: " + " / ".join(f'"{x[:120]}"' for x in e["stripped"][:2])
                out.append(row)
            return "\n".join(out)
        rows = [r for r in self.tasks.history()
                if not str(r.get("reason", "")).startswith("rollback drill")][-n:]
        return "\n".join(f"- v{r['version']}: {r.get('status')} score={r.get('score')} "
                         f"{r.get('reason', '')}" for r in rows)

    def _propose_meta(self, current: str, events: list | None = None) -> str | None:
        self.why = ""
        cut = False
        user = (f"## Current refiner instructions\n{current}\n\n"
                f"## Recent task-prompt candidates (outcome of each refinement)\n{self._outcomes(events)}")
        raw = self.refiner.chat([{"role": "system", "content": load_optimizer_prompt()},
                                 {"role": "user", "content": user}],
                                schema=META_SCHEMA, max_tokens=META_MAX_TOKENS)  # BackendError propagates
        try:
            obj = extract_json(raw)
        except JSONExtractError:
            text, how = salvage_field(raw, "instructions"), "complete field"
            if text is None and getattr(self.refiner, "last_finish", None) == "length":
                text, how = salvage_partial(raw, "instructions"), "cut-off field, de-duplicated"
                cut = True
            if text is None:
                self.why = f"reply was not JSON: {raw[:120]!r} ({reply_diag(self.refiner, raw)})"
                return None
            obj = {"instructions": text}   # truncated reply; the candidate is still judged on holdout
            if self.log:
                self.log.metric("meta_salvaged", how=how, chars=len(text), detail=reply_diag(self.refiner, raw))
        text = str(obj.get("instructions", "")).strip() if isinstance(obj, dict) else ""
        if len(text) > MAX_PROMPT_CHARS:         # v2.6.0: drop repeated sentences before giving up
            short = re.sub(r"\n{3,}", "\n\n", dedupe_sentences(text)).strip()
            how = "over-long reply, de-duplicated"
            if len(short) > MAX_PROMPT_CHARS:    # v2.8.8: still too long -> whole sentences dropped from the end
                short, how = trim_to(short, MAX_PROMPT_CHARS), how + ", trimmed"
            if short and self.log:
                self.log.metric("meta_salvaged", how=how, chars=len(short), detail=f"{len(text)} chars before")
            text = short
        if not text:
            self.why = "empty instructions"
        elif len(text) > MAX_PROMPT_CHARS:
            self.why = f"instructions too long ({len(text)} chars)"
        elif _canon(text) == _canon(current) or _canon(dedupe_sentences(text)) == _canon(dedupe_sentences(current)):
            self.why = "instructions unchanged"    # v2.8.8: also when only spacing or repeated sentences differ
        elif cut and _sentence_keys(text) <= _sentence_keys(current):
            self.why = "instructions unchanged"    # v2.8.8: a cut-off loop of the current text: no new sentence
        else:
            return text
        return None

    def _produced(self, meta_prompt: dict, train_base: SuiteResult,
                  train_hist: dict | None = None) -> tuple[dict, bool]:
        """Task prompt this meta-prompt produces (or the active one if it produces nothing).
        v2.3.16: same refiner settings as the task loop (add-only, focus)."""
        lcfg = self.cfg.get("loop", {})
        focus = focus_tasks(train_hist or {}, int(lcfg.get("refine_focus", 0) or 0),
                            float(lcfg.get("refine_focus_max_rate", 0.5)))
        produced, _why = propose(self.refiner, meta_prompt, self.tasks.load(), train_base,
                                 add_only=max(0, int(lcfg.get("refine_add_only", 0) or 0)), focus=focus,
                                 **self.propose_extra())
        if produced is None:
            return self.tasks.load(), False
        return {k: v for k, v in produced.items() if not k.startswith("_")}, True

    # -- v2.8.8: resumable meta step ----------------------------------------------------------------
    def _ck_path(self):
        return self.meta.dir / CHECKPOINT

    def _load_ck(self) -> dict:
        try:
            ck = json.loads(self._ck_path().read_text(encoding="utf-8"))
            return ck if isinstance(ck, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_ck(self, ck: dict) -> None:
        try:
            tmp = self._ck_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(ck, default=str), encoding="utf-8")
            tmp.replace(self._ck_path())
        except OSError:
            pass

    def _clear_ck(self) -> None:
        self._ck_path().unlink(missing_ok=True)

    def pending_candidate(self, active_v: int):
        """Newest unjudged candidate of the active meta-prompt (an earlier step was paused or killed before
        its verdict), or None. It is judged before a new one is proposed; one whose file is gone is rejected."""
        for h in reversed(self.meta.history()):
            if h.get("status") == "candidate" and int(h.get("parent") or -1) == int(active_v):
                try:
                    if str(self.meta.load(h["version"]).get("instructions", "")).strip():
                        return int(h["version"])
                except (OSError, ValueError, KeyError):
                    pass
                self.meta.reject(h["version"], "interrupted meta step could not be resumed")
        return None

    def step(self, train_base: SuiteResult, train_hist: dict, events: list | None = None,
             should_pause=None) -> dict:
        """One meta step. v2.8.8: resumable. An unjudged candidate of the active meta-prompt is continued
        instead of proposing again; reference runs are made and recorded one at a time; the candidate's
        produced prompt and its holdout runs are kept (meta-checkpoint.json, run history CAND_SUITE), so a
        step paused by the time budget (`should_pause`, BudgetReached) or killed continues where it stopped."""
        pcfg = self.cfg["promotion"]
        active_v = self.meta.active_version
        current = self.meta.load()
        cand_v = self.pending_candidate(active_v)
        if cand_v is None:
            self._clear_ck()
            text = self._propose_meta(current["instructions"], events)
            if text is None:
                self.echo(f"[meta] no valid meta-prompt candidate ({self.why})")
                if self.log:
                    self.log.metric("meta_step", promoted=False, active=active_v,
                                    reason=f"no valid candidate: {self.why}")
                return {"promoted": False}
            cand_v = self.meta.save_candidate({"instructions": text}, parent=active_v,
                                              notes="meta-optimizer proposal")
        else:
            self.echo(f"[meta] continuing candidate v{cand_v} (unjudged since an earlier step)")
        # Reference: holdout runs of the prompts the ACTIVE meta-prompt produces. v2.3.21: pooled
        # across meta steps in the meta store (version = active meta, suite "holdout", keyed like the
        # train history), topped up to promotion.min_history, then `repeats` fresh runs per step.
        # Before, 8 fresh runs were scored every step and discarded: the reference never grew past
        # 8 runs, so a 2/2 vs n/8 comparison at alpha/5 could only promote on a ~0% holdout task
        # (runs 001-009: meta v21-v27 all rejected at p 0.36-0.64). Each step samples a new produced
        # prompt, so the pool estimates what the active meta-prompt produces, not one lucky prompt.
        # The pool is also tied to the active TASK prompt (a produced prompt = active prompt + rule).
        hkey = f"{history_key(self.cfg)}-t{self.tasks.active_version}"
        ck = self._load_ck()
        resumed = (ck.get("cand_v") == cand_v and ck.get("active") == active_v and ck.get("hkey") == hkey
                   and isinstance(ck.get("prompt"), dict))
        if resumed:
            # the reference runs of this step are done and the candidate's produced prompt is on file
            cand_prompt, produced = ck["prompt"], bool(ck.get("produced"))
            hold_hist = self.meta.run_history(active_v, "holdout", hkey)
            hold_active = combine(runs_from_counts("holdout", hold_hist["passes"], hold_hist["runs"]))
            kept = self.meta.run_history(cand_v, CAND_SUITE, hkey)
            prior = runs_from_counts("holdout", kept.get("passes", {}), int(kept.get("runs", 0)))
            self.echo(f"[meta] candidate v{cand_v}: {len(prior)} holdout run(s) kept")
        else:
            self._clear_ck()
            have = int(self.meta.run_history(active_v, "holdout", hkey).get("runs", 0))
            n_ref = max(int(pcfg.get("repeats", 1)), int(pcfg.get("min_history", 1)) - have)
            ref_prompt, _ = self._produced(current, train_base, train_hist)
            ref_runs: list = []
            for _ in range(n_ref):      # one run at a time, recorded at once: a pause or kill keeps them
                if should_pause and should_pause():
                    raise BudgetReached(f"meta candidate v{cand_v} kept, {len(ref_runs)} of {n_ref} "
                                        "reference run(s) recorded")
                one = combine(self.evaluator.evaluate_runs(ref_prompt, "holdout", repeats=1))
                if one.backend_errors:
                    raise BackendError("backend errors while scoring a meta-prompt")
                self.meta.add_runs(active_v, "holdout", pass_counts(one), one.runs, hkey)
                ref_runs.append(one)
            hold_active = combine(ref_runs)
            hold_hist = self.meta.run_history(active_v, "holdout", hkey)
            cand_prompt, produced = self._produced(self.meta.load(cand_v), train_base, train_hist)
            prior = []
            self._save_ck({"cand_v": cand_v, "active": active_v, "hkey": hkey, "produced": bool(produced),
                           "prompt": cand_prompt})
        hold_cand, (ok, reason, _, _) = evaluate_until_decided(
            self.evaluator, cand_prompt, "holdout", hold_active, hold_hist, pcfg,
            on_run=lambda r, _v=cand_v: self.meta.add_runs(_v, CAND_SUITE, pass_counts(r), r.runs, hkey),
            prior=prior, should_pause=should_pause)
        if hold_cand.backend_errors:
            raise BackendError("backend errors while scoring a meta-prompt")
        reason = "holdout " + reason
        if ok and produced:  # the produced task prompt must not hurt TRAIN tasks
            train_cand = self.evaluator.evaluate(cand_prompt, "train", repeats=int(pcfg.get("repeats", 1)))
            if train_cand.backend_errors:
                raise BackendError("backend errors while scoring a meta-prompt")
            _, why, reg, _ = decide(train_cand, train_base, train_hist, pcfg)
            if reg:
                ok, reason = False, reason + f"; train {why}"
        if ok:
            self.meta.promote(cand_v, hold_cand.score)
        else:
            self.meta.reject(cand_v, reason)
        self._clear_ck()
        if self.log:
            self.log.metric("meta_step", promoted=ok, active=self.meta.active_version, reason=reason,
                            detail=json.dumps({"h_active": hold_active.score, "h_cand": hold_cand.score,
                                               "h_ref_runs": hold_hist["runs"]}))
        self.echo(f"[meta] {'PROMOTED' if ok else 'rejected'} v{cand_v}: {reason}")
        return {"promoted": ok, "previous": active_v, "new": cand_v}
