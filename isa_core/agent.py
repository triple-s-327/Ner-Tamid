"""ReAct-style agent loop: think -> act (tool) -> observe -> ... -> final_answer.

The JSON protocol below is fixed in code (not refinable) so prompt refinement
can change strategy and wording but can never break the wire format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from .backends import Backend, BackendError
from .jsonutil import JSONExtractError, extract_json
from .tools import ToolRegistry

AGENT_SCHEMA = {
    "type": "object",
    "properties": {
        "think": {"type": "string"},
        "action": {"type": "string"},
        "action_input": {"type": "object"},
        "final_answer": {"type": "string"},
    },
    "required": ["think", "action", "action_input", "final_answer"],
}

PROTOCOL = """## Response protocol (mandatory)
Reply with ONE JSON object and nothing else:
{"think": "<brief reasoning>", "action": "<tool name or empty>", "action_input": {<tool input or empty>}, "final_answer": "<answer or empty>"}
- To use a tool: set "action" and "action_input"; leave "final_answer" as "".
- When finished: set "final_answer"; leave "action" as "" and "action_input" as {}.
- Never invent tool results; wait for the observation.
- Tools are called ONLY through "action". They are not Python functions: code given to
  run_python cannot call read_file, write_file, list_files or any other tool."""

# v2.8.2: the reply after a repeat of a SUCCESSFUL call, and the reply of the last step, are constrained to a
# final answer: "action" must be "" and "final_answer" non-empty (enforced by the server where the backend
# passes the schema on; the note below carries the same instruction for the other modes).
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "think": {"type": "string"},
        "action": {"type": "string", "enum": [""]},
        "action_input": {"type": "object"},
        "final_answer": {"type": "string", "minLength": 1},
    },
    "required": ["think", "action", "action_input", "final_answer"],
}

REPEAT_NOTE = ("You already called {action} with exactly this input and the result will not change. "
               "Change the input, use a different tool, or give final_answer now.")

# v2.8.2: a repeat of a call that succeeded is the model re-checking a result it already has (trace census of
# v466, 2026-11-06: 15 of 143 failed task-runs ended "stuck" with the correct value printed, 9 of them st_lengths;
# under copied code recipes 17/30). The result is handed back and the next reply must be the final answer.
FINAL_NOTE = ("You already called {action} with exactly this input; it succeeded and its result will not change. "
              "That printed result is the value to report. Do not call a tool again: reply with \"action\": \"\" and "
              "\"final_answer\" set to the value the task asks for, taken from this result exactly as printed:\n{obs}")

LAST_STEP_NOTE = ("This is your last step: no tool call can run after it. Reply with \"action\": \"\" and "
                  "\"final_answer\" set to the value the task asks for, from the observations you already have.")


def _clip(text: str, limit: int) -> str:
    """Cut `text` to `limit` chars with an explicit marker of how much was dropped."""
    return text if len(text) <= limit else text[:limit] + f"…(+{len(text) - limit} chars)"


def build_system_prompt(prompt: dict, tools: ToolRegistry) -> str:
    parts = [prompt.get("system_prompt", "").strip()]
    if prompt.get("tool_guidance"):
        parts.append("## Tool guidance\n" + prompt["tool_guidance"].strip())
    parts.append(tools.describe())
    parts.append(PROTOCOL)
    return "\n\n".join(p for p in parts if p)


@dataclass
class RunResult:
    task: str
    final_answer: Optional[str] = None
    success: bool = False
    steps: int = 0
    tools_used: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    parse_failures: int = 0
    repeat_calls: int = 0              # identical consecutive tool calls that were not re-run
    forced_finals: int = 0             # v2.8.2: replies constrained to a final answer (repeat of a success / last step)
    last_observation: str = ""         # output of the last executed tool call
    error: Optional[str] = None

    def trace_text(self, limit: int = 4000) -> str:
        """Whole trace, or its head and tail (the end holds the final answer) if too long."""
        t = "\n".join(self.trace)
        if len(t) <= limit:
            return t
        half = max(1, (limit - 40) // 2)
        return t[:half] + f"\n[... {len(t) - 2 * half} chars of trace omitted ...]\n" + t[-half:]


class Agent:
    def __init__(self, backend: Backend, tools: ToolRegistry, prompt: dict,
                 max_steps: int = 10, max_history_turns: int = 12,
                 max_obs_chars: int = 3000, max_trace_input: int = 1200, max_repeats: int = 2,
                 logger=None):
        self.backend = backend
        self.tools = tools
        self.system = build_system_prompt(prompt, tools)
        self.max_steps = max_steps
        self.max_history_turns = max_history_turns
        self.max_obs_chars = max_obs_chars
        self.max_trace_input = max_trace_input
        self.max_repeats = max_repeats   # consecutive identical calls tolerated before giving up
        self.log = logger

    def _window(self, msgs: list[dict]) -> list[dict]:
        """Keep system + task + the most recent turns (bounded context)."""
        head, tail = msgs[:2], msgs[2:]
        keep = self.max_history_turns * 2
        return head + tail[-keep:] if len(tail) > keep else msgs

    def run(self, task: str) -> RunResult:
        res = RunResult(task=task)
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": f"Task: {task}"}]
        if self.log:
            self.log.info("agent_start", task=task[:300])
        last_call, last_obs, last_ok, streak = None, "", False, 0
        force_final = False

        for step in range(1, self.max_steps + 1):
            res.steps = step
            if step == self.max_steps and not force_final and step > 1:
                # v2.8.2: a tool call on the last step can never be followed by an answer.
                force_final = True
                res.trace.append(f"[{step}] final answer required (last step)")
                msgs.append({"role": "user", "content": LAST_STEP_NOTE})
            schema = FINAL_SCHEMA if force_final else AGENT_SCHEMA
            if force_final:
                res.forced_finals += 1
            force_final = False
            try:
                raw = self.backend.chat(self._window(msgs), schema=schema)
            except BackendError as e:
                res.error = f"backend: {e}"
                res.trace.append(f"[{step}] BACKEND ERROR {e}")
                break
            try:
                obj = extract_json(raw)
                if not isinstance(obj, dict):
                    raise JSONExtractError("top-level JSON is not an object")
            except JSONExtractError:
                res.parse_failures += 1
                res.trace.append(f"[{step}] unparsable reply: {raw[:300]!r}")
                msgs += [{"role": "assistant", "content": raw[:2000]},
                         {"role": "user", "content": "That was not a valid JSON object per the "
                                                     "protocol. Reply with the JSON object only."}]
                continue

            think = str(obj.get("think", ""))[:1500]
            action = str(obj.get("action") or "").strip()
            action_input = obj.get("action_input") or {}
            final = obj.get("final_answer")
            final = "" if final is None else str(final).strip()
            msgs.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:4000]})
            res.trace.append(f"[{step}] think: {think[:400]}")

            if final and not action:
                res.final_answer, res.success = final, True
                res.trace.append(f"[{step}] final: {final[:600]}")
                break
            if not action:
                res.trace.append(f"[{step}] no action and no final_answer")
                msgs.append({"role": "user", "content": "Provide either an action or a final_answer."})
                continue

            call_key = (action, json.dumps(action_input, sort_keys=True, ensure_ascii=False))
            shown_input = _clip(json.dumps(action_input, ensure_ascii=False), self.max_trace_input)
            if call_key == last_call:
                # Repeated-call guard: identical consecutive call -> do not re-run it.
                res.repeat_calls += 1
                streak += 1
                res.trace.append(f"[{step}] {action}({shown_input}) -> REPEAT (not re-run)")
                if last_ok and streak == 1 and step < self.max_steps:
                    # v2.8.2: the repeated call succeeded: hand its result back and require the answer next
                    # (once per call: a model that still repeats it under the constraint meets the old guard).
                    force_final = True
                    res.trace.append(f"[{step}] final answer required (repeat of a successful call)")
                    msgs.append({"role": "user", "content": FINAL_NOTE.format(action=action, obs=last_obs)})
                    continue
                if streak >= self.max_repeats:
                    res.error = f"stuck: repeated the same {action} call {streak + 1} times"
                    res.trace.append(f"[{step}] stopped: {res.error}")
                    break
                msgs.append({"role": "user",
                             "content": REPEAT_NOTE.format(action=action)
                                        + f"\nPrevious observation:\n{last_obs}"})
                continue

            streak = 0
            result = self.tools.execute(action, action_input)
            res.tools_used.append(action)
            obs = result.output[:self.max_obs_chars]
            last_call, last_obs, last_ok = call_key, obs, result.success
            res.last_observation = obs
            res.trace.append(f"[{step}] {action}({shown_input}) -> "
                             f"{'ok' if result.success else 'FAIL'}: {_clip(obs, 600)}")
            if self.log:
                self.log.debug("tool", tool=action, ok=result.success, ms=result.duration_ms,
                               preview=obs[:300])
            msgs.append({"role": "user",
                         "content": f"Observation from {action} "
                                    f"({'success' if result.success else 'error'}):\n{obs}"})

        if self.log:
            self.log.info("agent_end", success=res.success, steps=res.steps,
                          tools=",".join(res.tools_used), error=res.error or "")
        return res
