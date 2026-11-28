"""v2.3.4: refiner feedback (stripped lines, previous outcome) and refiner events for the meta-optimizer."""

from __future__ import annotations

import json

from isa_core.backends.base import Backend
from isa_core.evaluator import SuiteResult
from isa_core.loop import (MAX_EVENTS, clean_prompt_text, load_status, propose, push_event,
                           refiner_feedback)
from isa_core.meta import MetaOptimizer
from isa_core.runtime import build_runtime

from conftest import SimModel

META = "Diagnose first:\n- If the answer differs, the agent copied the result wrongly: add a rule about reporting values exactly as printed."
CUR = {"system_prompt": "Be exact.", "tool_guidance": "- run_python: print()."}


class Rec(Backend):
    name = "rec"

    def __init__(self, obj):
        self.obj, self.user = obj, ""

    def chat(self, messages, **kw):
        self.user = messages[-1]["content"]
        return json.dumps(self.obj)

    def health(self):
        return "ok"


def _reply(sp, tg="- run_python: print()."):
    return {"analysis": "a", "changes": [], "system_prompt": sp, "tool_guidance": tg}


def test_clean_reports_removed_lines():
    removed = []
    out, notes, dups = clean_prompt_text("Keep me.\nAdd X to the tool guidance.\nKeep me.", "", removed)
    assert out == "Keep me." and notes == 1 and dups == 1
    assert removed == ["Add X to the tool guidance."]


def test_propose_reports_stripped_and_sends_feedback():
    be = Rec(_reply("Be exact.\n- the agent copied the result wrongly: add a rule about reporting values exactly as printed."))
    stripped = []
    cand, why = propose(be, {"instructions": META}, CUR, SuiteResult("train", 0.5, []),
                        feedback="It was rejected (x).", stripped=stripped)
    assert cand is None and "unchanged" in why
    assert len(stripped) == 1 and "copied the result wrongly" in stripped[0]
    assert "## Outcome of your previous proposal\nIt was rejected (x)." in be.user


def test_lines_copied_from_feedback_are_stripped():
    fb = refiner_feedback({"outcome": "no_candidate", "reason": "unchanged",
                           "stripped": ["add a rule about reporting values exactly as printed"]})
    be = Rec(_reply("Be exact.\nWrite each new rule in your own words, as a direct instruction to the agent."))
    cand, why = propose(be, {"instructions": "m"}, CUR, SuiteResult("train", 0.5, []), feedback=fb)
    assert cand is None and "unchanged" in why


def test_feedback_texts():
    assert refiner_feedback(None) == ""
    assert refiner_feedback({"outcome": "promoted", "reason": "ok"}) == ""
    r = refiner_feedback({"outcome": "rejected", "reason": "task regression: gcd 0/2 vs 8/8"})
    assert "rejected (task regression: gcd 0/2 vs 8/8)" in r
    s = refiner_feedback({"outcome": "no_candidate", "reason": "r", "stripped": ["copied line"]})
    assert "- copied line" in s and "own words" in s
    d = refiner_feedback({"outcome": "no_candidate", "reason": "candidate identical to v24 (rejected); not re-evaluated"})
    assert "identical to v24" in d and "different" in d


def test_push_event_caps():
    st = {}
    for i in range(MAX_EVENTS + 5):
        push_event(st, {"cycle": i})
    assert len(st["refiner_events"]) == MAX_EVENTS and st["refiner_events"][-1]["cycle"] == MAX_EVENTS + 4


def test_meta_outcomes_show_no_candidate_and_hide_drill(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    ts = rt.task_store
    v = ts.save_candidate({"system_prompt": "s", "tool_guidance": "t"}, parent=1, notes="")
    ts.reject(v, "rollback drill: task regression: fib")
    m = MetaOptimizer(cfg, rt.backend, rt.evaluator, ts, rt.meta_store)
    assert "rollback drill" not in m._outcomes()
    ev = [{"cycle": 1, "outcome": "no_candidate", "reason": "refiner returned the prompt unchanged",
           "stripped": ["add a rule about X"]}]
    out = m._outcomes(ev)
    assert "cycle 1: no_candidate" in out and 'removed lines: "add a rule about X"' in out


def test_loop_records_events_and_feeds_back(cfg, no_manifest):
    class Stuck(SimModel):
        def __init__(self):
            super().__init__(always_skill=False)
            self.refiner_users = []

        def chat(self, messages, **kw):
            if "You improve the system prompt" in messages[0]["content"]:
                self.refiner_users.append(messages[-1]["content"])
                cur = messages[-1]["content"].split("## Current system_prompt\n")[1].split("\n\n## Current tool_guidance")[0]
                return json.dumps({"analysis": "a", "changes": [],
                                   "system_prompt": cur + "\nAdd a rule to the system prompt about care.",
                                   "tool_guidance": messages[-1]["content"].split("## Current tool_guidance\n")[1].split("\n\n## ")[0]})
            return super().chat(messages, **kw)
    cfg["loop"]["patience"] = 2
    cfg["phase2"]["enabled"] = False
    be = Stuck()
    rt = build_runtime(cfg, backend=be)
    rt.engine(echo=lambda *_: None).run(2)
    st = load_status(rt.paths["root"])
    ev = st["refiner_events"]
    assert [e["outcome"] for e in ev] == ["no_candidate", "no_candidate"]
    assert ev[0]["stripped"] == ["Add a rule to the system prompt about care."]
    assert "Outcome of your previous proposal" not in be.refiner_users[0]
    assert "Add a rule to the system prompt about care." in be.refiner_users[1]


V27_TG = ("run_python: print() every value you need; only printed output is returned.\n"
          "write_file / read_file: paths are relative to the workspace.\n"
          "list_files: use '.' for the workspace root.\n"
          "web_search / web_fetch (when available): only for facts you cannot compute.\n"
          "define_function: define a function with a name and parameters; use it in subsequent tool calls.")


def test_unknown_tool_lines_are_dropped_known_kept():
    from isa_core.loop import unknown_tool_line
    removed = []
    out, notes, _ = clean_prompt_text(V27_TG, "", removed)
    assert "define_function" not in out and notes == 1
    assert out.count("\n") == 3 and "web_search / web_fetch (when available)" in out
    assert removed[0].startswith("define_function:")
    assert unknown_tool_line("- `make_dir`: create a folder")
    assert unknown_tool_line("read_file / open_url: x")
    assert not unknown_tool_line("Rules: be exact")
    assert not unknown_tool_line("- Note: is_palindrome(text) must be defined before use")
    assert not unknown_tool_line("run_python(code): print results")


def test_seed_prompt_survives_hygiene():
    import yaml
    from isa_core.config import DATA_DIR
    seed = yaml.safe_load((DATA_DIR / "prompts" / "task_v1.yaml").read_text(encoding="utf-8"))
    for f in ("system_prompt", "tool_guidance"):
        assert clean_prompt_text(seed[f])[1] == 0, f


def test_meta_invalid_candidate_reason_is_logged(cfg, no_manifest):
    class Same(SimModel):
        def chat(self, messages, **kw):
            if "You improve the instructions given to a prompt-refiner" in messages[0]["content"]:
                cur = messages[-1]["content"].split("## Current refiner instructions\n")[1].split("\n\n## Recent")[0]
                return json.dumps({"analysis": "a", "instructions": cur})
            return super().chat(messages, **kw)
    rt = build_runtime(cfg, backend=Same())
    msgs = []
    m = MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=msgs.append)
    assert m.step(None, {}) == {"promoted": False}
    assert msgs == ["[meta] no valid meta-prompt candidate (instructions unchanged)"]


def _sim_runtime(monkeypatch):
    """CLI commands that evaluate (adopt-clean, v2.3.7) run against the deterministic SimModel."""
    import isa_core.runtime as runtime
    real = runtime.build_runtime
    monkeypatch.setattr(runtime, "build_runtime",
                        lambda cfg, backend=None, **kw: real(cfg, backend=SimModel(always_skill=False), **kw))


def test_cli_adopt_clean(tmp_path, capsys, monkeypatch):
    from isa_core.cli import main
    from isa_core.config import load_config, state_paths
    from isa_core.prompts import PromptStore
    _sim_runtime(monkeypatch)
    state = str(tmp_path / "st")
    assert main(["--platform", "linux", "--state", state, "health"]) in (0, 1, 2, 3)  # creates the state
    cfg = load_config("linux", None, state)
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    cur = store.load()
    v27 = {"system_prompt": cur["system_prompt"] + "\n- SKILL. Define functions and use them correctly.",
           "tool_guidance": V27_TG}
    v = store.save_candidate(v27, parent=store.active_version); store.promote(v)
    capsys.readouterr()
    assert main(["--platform", "linux", "--state", state, "adopt-clean"]) == 0
    out = capsys.readouterr().out
    assert "would remove: define_function:" in out and f"v{v} -> v{v + 1}" in out
    assert "topping up" in out and "no task regression" in out
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    new = store.load()
    assert store.active_version == v + 1 and "define_function" not in new["tool_guidance"]
    assert new["system_prompt"] == v27["system_prompt"] and "list_files" in new["tool_guidance"]
    idx = store._load_index()["versions"]
    assert idx[str(v)]["status"] == "retired" and idx[str(v + 1)]["history"]["train"]["runs"] >= 1
    assert main(["--platform", "linux", "--state", state, "adopt-clean"]) == 0   # idempotent
    assert "nothing to clean" in capsys.readouterr().out and store.active_version == v + 1


def test_cli_adopt_clean_refuses_regression(tmp_path, capsys, monkeypatch):
    """v30 lesson: the removed line carried the behaviour (here: SKILL); cleaning must be refused."""
    from isa_core.cli import main
    from isa_core.config import load_config, state_paths
    from isa_core.prompts import PromptStore
    _sim_runtime(monkeypatch)
    state = str(tmp_path / "st")
    main(["--platform", "linux", "--state", state, "health"])
    cfg = load_config("linux", None, state)
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    cur = store.load()
    tg = V27_TG.replace("define_function: define", "define_function: SKILL. define")
    v = store.save_candidate({"system_prompt": cur["system_prompt"], "tool_guidance": tg},
                             parent=store.active_version); store.promote(v)
    capsys.readouterr()
    assert main(["--platform", "linux", "--state", state, "adopt-clean"]) == 1
    out = capsys.readouterr().out
    assert "REFUSED: task regression" in out and f"v{v} stays active" in out
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    assert store.active_version == v and "define_function" in store.load()["tool_guidance"]
    assert store._load_index()["versions"][str(v + 1)]["status"] == "rejected"


def test_cli_rollback_to(tmp_path, capsys, monkeypatch):
    from isa_core.cli import main
    _sim_runtime(monkeypatch)
    from isa_core.config import load_config, state_paths
    from isa_core.prompts import PromptStore
    state = str(tmp_path / "st")
    main(["--platform", "linux", "--state", state, "health"])
    cfg = load_config("linux", None, state)
    store = PromptStore(state_paths(cfg)["prompts"], "task")
    cur = store.load()
    a = store.save_candidate({"system_prompt": cur["system_prompt"] + "\nA.", "tool_guidance": V27_TG}, parent=1)
    store.promote(a)
    rej = store.save_candidate({"system_prompt": "x", "tool_guidance": ""}, parent=a); store.reject(rej, "bad")
    assert main(["--platform", "linux", "--state", state, "adopt-clean"]) == 0
    b = a + 2
    assert PromptStore(state_paths(cfg)["prompts"], "task").active_version == b
    capsys.readouterr()
    assert main(["--platform", "linux", "--state", state, "rollback-to", str(rej)]) == 1      # never active
    assert main(["--platform", "linux", "--state", state, "rollback-to", "999"]) == 1        # missing
    assert main(["--platform", "linux", "--state", state, "rollback-to", str(a)]) == 0
    out = capsys.readouterr().out
    assert f"v{b} -> v{a} (human rollback)" in out
    st = PromptStore(state_paths(cfg)["prompts"], "task")
    assert st.active_version == a and st._load_index()["versions"][str(b)]["status"] == "rolled_back"
    assert "define_function" in st.load()["tool_guidance"]
    assert main(["--platform", "linux", "--state", state, "rollback-to", str(a)]) == 0      # already active
