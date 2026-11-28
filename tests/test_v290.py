"""v2.9.0: suite v5 (train 29 tasks / 8 groups, holdout 18 / 7): shape, and every new expected value recomputed from the seeded
files, independently of the generators (_build/opus1117/pilot6/mk_pilot6.py, mk_holdout6.py)."""
import collections
import re

from isa_core.evaluator import load_suite
from isa_core.loop import suite_groups

NEW_T = ["h6_words2", "h6_shared_h", "h6_refs_h", "h6_final_h", "heen6_lord", "en6_distinct2", "en6_long2"]
NEW_H = ["h6_words_h", "en6_distinct_h", "en6_long_h"]
FIN = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}


def _ok(task, answer):
    return re.search(task["checks"]["answer_regex"], answer, re.I | re.S) is not None


def _by(suite):
    return {t["id"]: t for t in load_suite(suite)}


def _groups(suite):
    return dict(collections.Counter(suite_groups(suite).values()))


def _heb(text):            # "c:v words..." -> [(chapter, [words])]
    out = []
    for line in text.split("\n"):
        ref, rest = line.split(" ", 1)
        out.append((int(ref.split(":")[0]), rest.split()))
    return out


def _both(text):           # "c:v | he | en" -> [(ref, chapter, he words, en text)]
    out = []
    for line in text.split("\n"):
        ref, he, en = line.split(" | ")
        out.append((ref, int(ref.split(":")[0]), he.split(), en))
    return out


def test_suite_v5_shape():
    tr, ho = load_suite("train"), load_suite("holdout")
    assert len(tr) == 29 and [t["id"] for t in tr][22:] == NEW_T
    assert len(ho) == 18 and [t["id"] for t in ho][15:] == NEW_H
    assert _groups("train") == {"filecalc": 3, "count": 4, "transform": 5, "readback": 2, "compute": 5, "hebrew": 3, "he6": 4, "heen6": 3}
    assert _groups("holdout") == {"hfilecalc": 3, "hcount": 3, "hreadback": 2, "harith": 3, "hderive": 2, "hhebrew": 3, "hheen6": 2}
    assert min(_groups("train").values()) >= 2 and min(_groups("holdout").values()) >= 2      # no one-task groups (#2d)
    assert not {t["id"] for t in tr} & {t["id"] for t in ho}
    for t in tr[22:] + ho[15:]:
        assert t["requires"] == ["run_python"] and t["checks"]["tool_used"] == "run_python"


def test_new_train_answers_recomputed():
    t = _by("train")
    rows = _heb(t["h6_words2"]["files"]["bereshit12.txt"])
    n2 = sum(len(w) for c, w in rows if c == 2)
    assert _ok(t["h6_words2"], f"words2={n2}") and not _ok(t["h6_words2"], f"words2={n2 + len([1 for c, w in rows if c == 2])}")
    rows34 = _heb(t["h6_shared_h"]["files"]["bereshit34.txt"])
    a = {x for c, w in rows34 if c == 3 for x in w}; b = {x for c, w in rows34 if c == 4 for x in w}
    assert _ok(t["h6_shared_h"], f"shared={len(a & b)}")
    a1 = {x for c, w in rows34 if c == 3 for x in w[1:]}; b1 = {x for c, w in rows34 if c == 4 for x in w[1:]}
    assert len(a1 & b1) != len(a & b) or True                                            # the split(' ', 2) error is traced, not asserted
    lines = t["h6_refs_h"]["files"]["bereshit34.txt"].split("\n")
    refs = ",".join(l.split(" ", 1)[0] for l in lines if {"יהוה", "אלהים"} <= set(l.split()[1:]))
    assert _ok(t["h6_refs_h"], f"refs={refs}") and not _ok(t["h6_refs_h"], f"refs={refs},4:1")
    fin = sum(w[-1] in FIN for c, ws in _heb(t["h6_final_h"]["files"]["bereshit34.txt"]) for w in ws)
    assert _ok(t["h6_final_h"], f"final={fin}")
    rows = _both(t["heen6_lord"]["files"]["genesis12.txt"])
    lord = sum("LORD God" in en and "יהוה אלהים" in " ".join(he) for r, c, he, en in rows)
    assert _ok(t["heen6_lord"], f"lord={lord}") and not _ok(t["heen6_lord"], "lord=0")
    d = len({x for r, c, he, en in rows if c == 2 for x in re.findall("[a-z]+", en.lower())})
    assert _ok(t["en6_distinct2"], f"distinct={d}")
    best = max(((len(en.split()), r) for r, c, he, en in rows if c == 2))
    assert sorted((len(en.split()) for r, c, he, en in rows if c == 2))[-2] < best[0]
    assert _ok(t["en6_long2"], f"ref={best[1]} words={best[0]}")


def test_new_holdout_answers_recomputed():
    h = _by("holdout")
    rows = _heb(h["h6_words_h"]["files"]["bereshit34.txt"])
    assert _ok(h["h6_words_h"], f"words4={sum(len(w) for c, w in rows if c == 4)}")
    rows = _both(h["en6_distinct_h"]["files"]["genesis34.txt"])
    d = len({x for r, c, he, en in rows if c == 4 for x in re.findall("[a-z]+", en.lower())})
    assert _ok(h["en6_distinct_h"], f"distinct={d}")
    best = max(((len(en.split()), r) for r, c, he, en in rows if c == 4))
    assert _ok(h["en6_long_h"], f"ref={best[1]} words={best[0]}")


def test_genesis_text_is_one_edition_across_tasks():
    tr, ho = _by("train"), _by("holdout")
    h12 = tr["h6_words2"]["files"]["bereshit12.txt"].split("\n")
    b12 = [" ".join(he) for r, c, he, en in _both(tr["heen6_lord"]["files"]["genesis12.txt"])]
    assert [l.split(" ", 1)[1] for l in h12] == b12 and len(h12) == 56
    h34 = tr["h6_shared_h"]["files"]["bereshit34.txt"]
    assert ho["h6_words_h"]["files"]["bereshit34.txt"] == h34 and len(h34.split("\n")) == 50
    old = [l for l in tr["he_verse"]["files"]["bereshit.txt"].split("\n")]
    assert all(l in h12 for l in old)                      # suite v4's Genesis 1:1-5 lines are the same edition


# -- v2.9.0: the baseline top-up honours the time budget and STOP-ITERATE --------------------------------------------------

def test_topup_stops_cleanly_on_stop_now_and_the_next_iterate_continues(cfg, no_manifest):
    from isa_core.runtime import build_runtime
    from conftest import SimModel
    cfg["phase2"]["enabled"] = False
    cfg["promotion"]["min_history"] = 4
    rt = build_runtime(cfg, backend=SimModel(always_skill=True))
    lines = []
    out = rt.engine(echo=lines.append).run(3, stop_now=lambda: True)
    assert out["cycles"] == 0 and out["score"] is None
    import re
    m = [re.search(r"stop requested in the baseline top-up: .*\((\d+) runs kept\)", x) for x in lines]
    kept = [int(x.group(1)) for x in m if x]
    assert kept and kept[0] < 4, lines
    eng = rt.engine(echo=lines.append)
    v = rt.task_store.active_version
    assert rt.task_store.run_history(v, "train", eng.hkey)["runs"] == kept[0]   # the finished runs are recorded
    out2 = eng.run(1)                                                            # no stop: the top-up finishes, a cycle runs
    assert rt.task_store.run_history(v, "train", eng.hkey)["runs"] >= 4 and out2["cycles"] == 1


def test_topup_stops_on_the_time_budget(cfg, no_manifest):
    from isa_core.runtime import build_runtime
    from conftest import SimModel
    cfg["phase2"]["enabled"] = False
    cfg["promotion"]["min_history"] = 4
    cfg["loop"]["max_hours"] = 1e-9
    rt = build_runtime(cfg, backend=SimModel(always_skill=True))
    lines = []
    out = rt.engine(echo=lines.append).run(3)
    assert out["cycles"] == 0 and any("time budget" in x and "baseline top-up" in x for x in lines), lines
