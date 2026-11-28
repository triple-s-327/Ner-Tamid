"""v2.8.7: suite v4 (train 22 tasks / 6 groups, holdout 15 / 6): shape, and every new expected value recomputed
from the seeded data, independently of the generator (_build/fable6)."""
import math
import re

from isa_core.evaluator import load_suite, seed_workspace
from isa_core.loop import answer_literals, suite_groups

HEB = lambda ch: "א" <= ch <= "ת"   # noqa: E731
NEW_T = ["tr_unique", "tr_filter", "ls_ext", "ar_fact", "he_lines", "he_verse", "he_find"]
NEW_H = ["h_tr_unique", "h_tr_filter", "h_ls_ext", "h_ar_fact", "h_he_lines", "h_he_verse"]


def _ok(task, answer):
    return re.search(task["checks"]["answer_regex"], answer, re.I | re.S) is not None


def _by(suite):
    return {t["id"]: t for t in load_suite(suite)}


def _groups(suite):
    out: dict = {}
    for t, g in suite_groups(suite).items():
        out[g] = out.get(g, 0) + 1
    return out


def test_suite_v4_shape():
    tr, ho = load_suite("train"), load_suite("holdout")
    assert [t["id"] for t in tr][15:22] == NEW_T and len(tr) >= 22   # v5 (2.9.0) appends tasks
    assert [t["id"] for t in ho][9:15] == NEW_H and len(ho) >= 15
    g = _groups("train"); assert {k: g[k] for k in ("filecalc", "count", "transform", "readback", "compute", "hebrew")} == {"filecalc": 3, "count": 4, "transform": 5, "readback": 2, "compute": 5, "hebrew": 3}
    g = _groups("holdout"); assert {k: g[k] for k in ("hfilecalc", "hcount", "hreadback", "harith", "hderive")} == {"hfilecalc": 3, "hcount": 3, "hreadback": 2, "harith": 3, "hderive": 2}
    assert not {t["id"] for t in tr} & {t["id"] for t in ho}
    assert "288" in answer_literals("train")          # a candidate prompt may not carry the new multi-digit answers


def _fact(n):
    f = str(math.factorial(n))
    return len(f) - len(f.rstrip("0")), sum(map(int, f)), f.count("0")


def _lines(text):
    ls = text.split("\n")
    h = sum(any(HEB(c) for c in l) for l in ls)
    e = sum(any(c.isalpha() for c in l) and not any(HEB(c) for c in l) for l in ls)
    return h, e, len(ls)


def _verse(text):
    rows = [l.split(" ") for l in text.split("\n")]
    best = max(rows, key=lambda r: len(r) - 1)
    return best[0], len(best) - 1


def test_new_train_answers_recomputed():
    t = _by("train")
    names = sorted({n.lower() for n in t["tr_unique"]["files"]["names.txt"].split()})
    assert t["tr_unique"]["checks"]["file_equals"]["content"] == "\n".join(names) and _ok(t["tr_unique"], str(len(names)))
    rows = [l.split(",") for l in t["tr_filter"]["files"]["results.csv"].split("\n")[1:]]
    keep = [n for n, s in rows if int(s) >= 70]
    assert t["tr_filter"]["checks"]["file_equals"]["content"] == "\n".join(keep) and _ok(t["tr_filter"], str(len(keep)))
    fs = list(t["ls_ext"]["files"])
    c, x = sum(f.endswith(".csv") for f in fs), sum(f.endswith(".txt") for f in fs)
    assert _ok(t["ls_ext"], f"csv={c} txt={x}") and not _ok(t["ls_ext"], f"csv={c} txt={x - 1}")
    z, s, allz = _fact(60)
    assert _ok(t["ar_fact"], f"zeros={z} sum={s}") and allz != z and not _ok(t["ar_fact"], f"zeros={allz} sum={s}")
    h, e, n = _lines(t["he_lines"]["files"]["mixed.txt"])
    assert _ok(t["he_lines"], f"hebrew={h} english={e}") and not _ok(t["he_lines"], f"hebrew={h} english={n - h}")
    ref, w = _verse(t["he_verse"]["files"]["bereshit.txt"])
    assert _ok(t["he_verse"], f"ref={ref} words={w}") and not _ok(t["he_verse"], f"ref={ref} words={w + 1}")
    vs = [l.split(" ", 1)[1] for l in t["he_find"]["files"]["bereshit.txt"].split("\n")]
    sub, ex = sum("אור" in v for v in vs), sum(x == "אור" for v in vs for x in v.split())
    assert _ok(t["he_find"], f"verses={sub} exact={ex}")
    assert not _ok(t["he_find"], f"verses={sub} exact={sum(v.count('אור') for v in vs)}")


def test_new_holdout_answers_recomputed():
    t = _by("holdout")
    c = sorted({n.lower() for n in t["h_tr_unique"]["files"]["cities.txt"].split()})
    assert t["h_tr_unique"]["checks"]["file_equals"]["content"] == "\n".join(c) and _ok(t["h_tr_unique"], str(len(c)))
    rows = [l.split(",") for l in t["h_tr_filter"]["files"]["stock.csv"].split("\n")[1:]]
    low = [n for n, q in rows if int(q) < 10]
    assert t["h_tr_filter"]["checks"]["file_equals"]["content"] == "\n".join(low) and _ok(t["h_tr_filter"], str(len(low)))
    fs = list(t["h_ls_ext"]["files"])
    assert _ok(t["h_ls_ext"], f"log={sum(f.endswith('.log') for f in fs)} json={sum(f.endswith('.json') for f in fs)}")
    z, s, _ = _fact(45)
    assert _ok(t["h_ar_fact"], f"zeros={z} sum={s}")
    h, e, _ = _lines(t["h_he_lines"]["files"]["phrases.txt"])
    assert _ok(t["h_he_lines"], f"hebrew={h} english={e}")
    ref, w = _verse(t["h_he_verse"]["files"]["verses.txt"])
    assert _ok(t["h_he_verse"], f"ref={ref} words={w}")


def test_hebrew_files_are_seeded_as_utf8(tmp_path):
    t = _by("train")["he_verse"]
    seed_workspace(t, tmp_path)
    raw = (tmp_path / "bereshit.txt").read_bytes()
    assert raw.decode("utf-8") == t["files"]["bereshit.txt"] and raw.startswith(b"1:1 \xd7\x91")
