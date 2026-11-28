"""v2.3.11: meta-optimizer reply — instructions first, larger budget, salvage after truncation."""
from __future__ import annotations

import json

from isa_core.meta import META_MAX_TOKENS, META_SCHEMA, MetaOptimizer, salvage_field
from isa_core.runtime import build_runtime

from conftest import SimModel

META_SYS = "You improve the instructions given to a prompt-refiner"


def test_schema_puts_instructions_first():
    assert list(META_SCHEMA["properties"]) == ["instructions", "analysis"]
    assert META_SCHEMA["required"][0] == "instructions"
    assert META_MAX_TOKENS * 3.35 >= 6000   # v2.8.8 (was > 2048): room for a full MAX_PROMPT_CHARS text; see meta.py


def test_salvage_complete_field_from_truncated_reply():
    raw = '{\n  "instructions": "Rule one.\\nRule \\"two\\".",\n  "analysis": "long text that was cut of'
    assert salvage_field(raw, "instructions") == 'Rule one.\nRule "two".'
    assert salvage_field('{"analysis": "cut', "instructions") is None
    assert salvage_field('{"instructions": "unterminated', "instructions") is None
    assert salvage_field(None, "instructions") is None


class _Truncating(SimModel):
    def __init__(self, raw):
        super().__init__()
        self.raw, self.kw = raw, None

    def chat(self, messages, **kw):
        if META_SYS in messages[0]["content"]:
            self.kw = kw
            return self.raw
        return super().chat(messages, **kw)


def test_truncated_meta_reply_is_salvaged(cfg, no_manifest):
    be = _Truncating('{"instructions": "New refiner instructions here.", "analysis": "rambling and cut')
    rt = build_runtime(cfg, backend=be)
    m = MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None)
    assert m._propose_meta("Old instructions.") == "New refiner instructions here."
    assert be.kw["max_tokens"] == META_MAX_TOKENS and be.kw["schema"] is META_SCHEMA


def test_truncated_before_instructions_is_still_rejected(cfg, no_manifest):
    be = _Truncating('{"analysis": "rambling and cut')
    rt = build_runtime(cfg, backend=be)
    m = MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None)
    assert m._propose_meta("Old instructions.") is None
    assert m.why.startswith("reply was not JSON")


def test_unchanged_salvaged_instructions_rejected(cfg, no_manifest):
    be = _Truncating(json.dumps({"instructions": "Old instructions."})[:-1] + ', "analysis": "x')
    rt = build_runtime(cfg, backend=be)
    m = MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None)
    assert m._propose_meta("Old instructions.") is None and m.why == "instructions unchanged"


# -- seed: independent evaluation runs ---------------------------------------------------------
import pytest

from isa_core.backends.base import BackendError, call_seed
from isa_core.config import load_config
from isa_core.loop import history_key


def test_call_seed_modes():
    a = {call_seed("random") for _ in range(20)}
    assert len(a) > 15 and all(isinstance(x, int) and 0 < x < 2**31 for x in a)
    assert call_seed(7) == 7 and call_seed(None) is None and call_seed("RANDOM") > 0
    with pytest.raises(BackendError):
        call_seed("seven")


def test_default_config_uses_random_seed():
    for platform in ("windows-testbed", "linux", "android", "odroid-m2"):
        assert load_config(platform)["backend"]["seed"] == "random"


def test_history_key_changes_with_seed_mode():
    cfg = load_config("windows-testbed")
    rnd = history_key(cfg)
    cfg["backend"]["seed"] = 7
    old = history_key(cfg)
    cfg["backend"]["seed"] = 11
    assert rnd != old != history_key(cfg)     # fixed-seed history is never pooled with random-seed runs


from test_integrity_and_http import server  # noqa: E402,F401  (pytest fixture)


def _post_seeds(url, seed, n=3):
    from isa_core.backends.openai_compat import OpenAICompatBackend
    from test_integrity_and_http import _Handler
    be = OpenAICompatBackend(url, "m", structured="none", seed=seed)
    seen = []
    for _ in range(n):
        be.chat([{"role": "user", "content": "hi"}])
        seen.append(_Handler.last_body.get("seed", "absent"))
        assert be.last_seed == (None if seen[-1] == "absent" else seen[-1])
    return seen


def test_openai_compat_seed_modes(server):
    assert len(set(_post_seeds(server, "random"))) == 3
    assert _post_seeds(server, 7) == [7, 7, 7]
    assert _post_seeds(server, None) == ["absent"] * 3


# -- v2.3.13: partial salvage of a looping, cut-off instructions field ------------------------
from isa_core.meta import salvage_partial


def test_salvage_partial_dedupes_and_drops_cut_tail():
    loop = "Report values exactly as printed. Check the output. " * 50
    raw = '{\n  "instructions": "Rule A.\\nRule B: print values.\\n' + loop + 'Ensure the final answer is accur'
    out = salvage_partial(raw, "instructions")
    assert out == "Rule A.\nRule B: print values.\nReport values exactly as printed. Check the output."
    assert salvage_partial('{"analysis": "x', "instructions") is None
    assert salvage_partial('{"instructions": "only a cut fragm', "instructions") is None
    assert salvage_partial('{"instructions": "Done.\\u00', "instructions") == "Done."


class _CutBackend(_Truncating):
    def __init__(self, raw, finish):
        super().__init__(raw)
        self.last_finish = finish


def test_cut_off_meta_reply_partially_salvaged_only_on_length(cfg, no_manifest):
    raw = '{"instructions": "New rule one. New rule one. New rule two. Half a sen'
    be = _CutBackend(raw, "length")
    rt = build_runtime(cfg, backend=be)
    m = MetaOptimizer(cfg, rt.backend, rt.evaluator, rt.task_store, rt.meta_store, echo=lambda *_: None)
    assert m._propose_meta("Old instructions.") == "New rule one. New rule two."
    be2 = _CutBackend(raw, "stop")       # not cut off by the budget: no guessing
    rt2 = build_runtime(cfg, backend=be2)
    m2 = MetaOptimizer(cfg, rt2.backend, rt2.evaluator, rt2.task_store, rt2.meta_store, echo=lambda *_: None)
    assert m2._propose_meta("Old instructions.") is None and m2.why.startswith("reply was not JSON")


# -- v2.3.14: tried rules only from rejections under the current history key ------------------
from isa_core.loop import tried_lines


def test_tried_lines_filters_by_history_key(cfg, no_manifest):
    rt = build_runtime(cfg, backend=SimModel())
    st = rt.task_store
    cur = st.load()
    old = st.save_candidate({"system_prompt": cur["system_prompt"] + "\nOld fixed-seed rule.",
                             "tool_guidance": cur.get("tool_guidance", "")}, parent=1)
    st.add_runs(old, "train", {"fib20": 1}, 2, "b-oldkey")
    st.reject(old, "task regression: fib20 1/2 vs 70/70")
    new = st.save_candidate({"system_prompt": cur["system_prompt"] + "\nNew random-seed rule.",
                             "tool_guidance": cur.get("tool_guidance", "")}, parent=1)
    st.add_runs(new, "train", {"fib20": 1}, 2, "b-newkey")
    st.reject(new, "insufficient gain")
    assert tried_lines(st, cur, code="b-newkey") == ["New random-seed rule."]
    assert tried_lines(st, cur) == ["New random-seed rule.", "Old fixed-seed rule."]   # no key: all (old behaviour)
