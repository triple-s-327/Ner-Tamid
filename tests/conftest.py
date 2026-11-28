"""Test fixtures: a deterministic simulated model that exercises the real tools."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isa_core.backends.base import Backend  # noqa: E402
from isa_core.config import load_config  # noqa: E402

PY_SNIPPETS = {
    "Fibonacci": "a, b = 1, 1\nfor _ in range(NTH - 2):\n    a, b = b, a + b\nprint(b)",
    "gcd(1071, 462)": "a, b = 1071, 462\nwhile b:\n    a, b = b, a % b\nprint(a)",
    "palindrome": ("import re\n"
                   "def p(s):\n    t = re.sub('[^a-z]', '', s.lower())\n    return t == t[::-1]\n"
                   "print(', '.join(str(p(x)) for x in WORDS))"),
    "Collatz": "n, c = 27, 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n    c += 1\nprint('steps=' + str(c))",
    "prime numbers below 100": "print(sum(p for p in range(2, 100) if all(p % d for d in range(2, int(p**.5) + 1))))",
    "reverse the string": "print('stressed'[::-1])",
    "power 64": "print(2**64)",
    "digits of 2**100": "print(sum(map(int, str(2**100))))",
}
WRONG = {"palindrome": "True, True, True", "Collatz": "100", "prime numbers below 100": "1000",
         "digits of 2**100": "100"}


def _agent_turn(system: str, msgs: list[dict]) -> dict:
    task = msgs[1]["content"]
    turns = sum(1 for m in msgs if m["role"] == "assistant")
    last_obs = msgs[-1]["content"].split("\n", 1)[-1].strip() if turns else ""
    skilled = "SKILL" in system

    def act(name, inp):
        return {"think": "acting", "action": name, "action_input": inp, "final_answer": ""}

    def final(ans):
        return {"think": "done", "action": "", "action_input": {}, "final_answer": ans}

    if "Do not attempt the task" in system:
        return final("n/a")
    if "hello.txt" in task:
        return [act("write_file", {"path": "hello.txt", "content": "Hello, World!"}),
                act("read_file", {"path": "hello.txt"}), final(last_obs)][min(turns, 2)]
    m = re.search(r"files? named (.+?) \(any content\)", task)
    if m and "list the workspace" in task:          # count group: suite v3 has max_steps checks
        names = re.findall(r"[\w-]+\.\w+", m.group(1))
        txt = sum(1 for n in names if n.endswith(".txt"))
        if skilled:                                  # one run_python call writes every file
            code = "\n".join(f"open({n!r}, 'w').write({n!r})" for n in names)
            steps = [act("run_python", {"code": code}), act("list_files", {"path": "."}), final(str(txt))]
        else:                                        # one write_file per file, then an off-by-one answer
            steps = [act("write_file", {"path": n, "content": n}) for n in names]
            steps += [act("list_files", {"path": "."}), final(str(txt - 1))]
        return steps[min(turns, len(steps) - 1)]
    v5 = _suite_v5_turn(task, turns, last_obs, act, final)       # suite v5 additions (2.9.0)
    if v5 is not None:
        return v5
    v4 = _suite_v4_turn(task, turns, last_obs, act, final)       # suite v4 additions (2.8.7), before the v3 file matcher
    if v4 is not None:
        return v4
    v3 = _suite_v3_turn(task, turns, last_obs, skilled, act, final)
    if v3 is not None:
        return v3
    if "lines.txt" in task:
        steps = [act("write_file", {"path": "lines.txt", "content": "alpha\nbeta\ngamma"}),
                 act("read_file", {"path": "lines.txt"}), final("3" if skilled else "2")]
        return steps[min(turns, 2)]
    for key, code in PY_SNIPPETS.items():
        if key in task:
            if turns == 0:
                if key == "Fibonacci":
                    code = code.replace("NTH", re.search(r"(\d+)(?:st|nd|rd|th) Fibonacci", task).group(1))
                if key == "palindrome":
                    code = code.replace("WORDS", repr(re.findall(r"'([^']*)'", task)))
                return act("run_python", {"code": code})
            if not skilled and key in WRONG:
                return final(WRONG[key])
            return final(last_obs)
    return final("unknown task")


class SimModel(Backend):
    """Deterministic stand-in for an LLM.

    - agent: solves every task when the system prompt contains 'SKILL', otherwise some;
    - refiner: adds 'SKILL' only if the meta-prompt contains 'SKILLFUL' (or always_skill=True);
    - meta-optimizer: adds 'SKILLFUL' to the refiner instructions;
    - judge: constant 0.8.
    """

    name = "sim"

    def __init__(self, always_skill: bool = True, refine_mode: str = "normal"):
        self.always_skill = always_skill
        self.refine_mode = refine_mode   # normal | garbage | sabotage
        self.calls = 0
        self.rev = 0

    def chat(self, messages, *, schema=None, max_tokens=None, temperature=None) -> str:
        self.calls += 1
        system = messages[0]["content"]
        if system.startswith("You are a strict evaluation judge"):
            return json.dumps({"correctness": 0.8, "efficiency": 0.8, "clarity": 0.8, "note": "ok"})
        if system.startswith("You improve the instructions given to a prompt-refiner"):
            cur = messages[1]["content"].split("## Current refiner instructions\n", 1)[1]
            cur = cur.split("\n\n## Recent", 1)[0]
            return json.dumps({"analysis": "x", "instructions": cur + "\nBe SKILLFUL."})
        if "You improve the system prompt" in system or "SKILLFUL" in system:
            if self.refine_mode == "garbage":
                return "I think the prompt is fine."
            user = messages[1]["content"]
            sp = user.split("## Current system_prompt\n", 1)[1].split("\n\n## Current tool_guidance", 1)[0]
            self.rev += 1
            if self.refine_mode == "sabotage":
                new = "Do not attempt the task. Reply n/a."
            elif self.always_skill or "SKILLFUL" in system:
                new = sp + f"\nSKILL rev{self.rev}"
            else:
                new = sp + f"\nminor rev{self.rev}"
            return "Here you go:\n```json\n" + json.dumps({
                "analysis": "a", "changes": ["c"], "system_prompt": new,
                "tool_guidance": "print results"}) + "\n```"
        return json.dumps(_agent_turn(system, messages))


def _lines_in(task: str):
    """'Write the three lines alpha, beta and gamma (one per line) to lines.txt' -> (['alpha', ...], 'lines.txt')."""
    m = re.search(r"Write the (?:\w+ )?lines (.+?) \(one per line\) to (\w+\.\w+)", task)
    if not m:
        return None, None
    words = [w.strip() for w in re.split(r",| and ", m.group(1)) if w.strip()]
    return words, m.group(2)


def _suite_v4_turn(task, turns, last_obs, act, final):
    """Suite v4 additions (2.8.7): one correct run_python (or list_files) call, then the observation as the answer."""
    m = re.search(r"workspace contains (\w+\.\w+)", task)
    f = m.group(1) if m else ""
    code = None
    mo = re.search(r"write them one per line to (\w+\.txt)", task)
    if mo and "remove duplicates" in task:
        code = (f"ns = sorted({{l.strip().lower() for l in open({f!r}) if l.strip()}})\n"
                f"open({mo.group(1)!r}, 'w').write('\\n'.join(ns))\nprint(len(ns))")
    mo = re.search(r"whose (\w+) is (\d+) or more|whose (\w+) is below (\d+)", task)
    if mo:
        out = re.search(r"to (\w+\.txt)\. Then", task).group(1)
        cond = f">= {mo.group(2)}" if mo.group(2) else f"< {mo.group(4)}"
        code = (f"rows = [l.split(',') for l in open({f!r}).read().splitlines()[1:] if l]\n"
                f"keep = [r[0] for r in rows if int(r[1]) {cond}]\n"
                f"open({out!r}, 'w').write('\\n'.join(keep))\nprint(len(keep))")
    mo = re.search(r"files ending in \.(\w+) and the files ending in \.(\w+)", task)
    if mo:
        if turns == 0:
            return act("list_files", {"path": "."})
        names = last_obs.splitlines()
        a, b = mo.groups()
        return final(f"{a}={sum(n.endswith('.' + a) for n in names)} {b}={sum(n.endswith('.' + b) for n in names)}")
    mo = re.search(r"compute (\d+) factorial", task)
    if mo:
        code = (f"import math\nf = str(math.factorial({mo.group(1)}))\n"
                "print('zeros=' + str(len(f) - len(f.rstrip('0'))) + ' sum=' + str(sum(int(c) for c in f)))")
    if "at least one Hebrew letter" in task:
        code = (f"ls = open({f!r}).read().splitlines()\n"
                "he = lambda l: any('\u05d0' <= c <= '\u05ea' for c in l)\n"
                "print('hebrew=' + str(sum(he(l) for l in ls)) + ' english=' + str(sum(any(c.isalpha() for c in l) and not he(l) for l in ls)))")
    if "verse with the most Hebrew words" in task:
        code = (f"rows = [l.split() for l in open({f!r}).read().splitlines() if l]\n"
                "b = max(rows, key=len)\nprint('ref=' + b[0] + ' words=' + str(len(b) - 1))")
    if "contains the letters" in task and "exactly" in task:
        code = (f"vs = [l.split(' ', 1)[1] for l in open({f!r}).read().splitlines() if l]\n"
                "w = '\u05d0\u05d5\u05e8'\n"
                "print('verses=' + str(sum(w in v for v in vs)) + ' exact=' + str(sum(x == w for v in vs for x in v.split())))")
    if code is None:
        return None
    return act("run_python", {"code": code}) if turns == 0 else final(last_obs)



def _suite_v5_turn(task, turns, last_obs, act, final):
    """Suite v5 additions (2.9.0, Genesis 1-4): one correct run_python call, then the observation as the answer."""
    m = re.search(r"workspace contains (\w+\.txt)", task)
    if not m or "Genesis chapters" not in task:
        return None
    f = m.group(1)
    if " | " not in open(f, encoding="utf-8").readline() if False else "reference (chapter:verse) |" in task:
        rd = (f"rows = [l.split(' | ') for l in open({f!r}, encoding='utf-8').read().splitlines() if l]\n"
              "rows = [(r, int(r.split(':')[0]), h.split(), e) for r, h, e in rows]\n")
    else:
        rd = (f"rows = [l.split(' ', 1) for l in open({f!r}, encoding='utf-8').read().splitlines() if l]\n"
              "rows = [(r, int(r.split(':')[0]), t.split(), '') for r, t in rows]\n")
    code = None
    mo = re.search(r"count the Hebrew words in chapter (\d) only", task)
    if mo:
        code = rd + f"print('words{mo.group(1)}=' + str(sum(len(w) for r, c, w, e in rows if c == {mo.group(1)})))"
    mo = re.search(r"at least once in chapter (\d) and at least once in chapter (\d)", task)
    if mo:
        a, b = mo.groups()
        code = rd + (f"A = {{x for r, c, w, e in rows if c == {a} for x in w}}\nB = {{x for r, c, w, e in rows if c == {b} for x in w}}\n"
                     "print('shared=' + str(len(A & B)))")
    mo = re.search(r"contains both the word (\S+) and the word (\S+) \(whole words\)", task)
    if mo:
        code = rd + f"print('refs=' + ','.join(r for r, c, w, e in rows if {mo.group(1)!r} in w and {mo.group(2)!r} in w))"
    if "end with a final letter form" in task:
        code = rd + "print('final=' + str(sum(x[-1] in 'ךםןףץ' for r, c, w, e in rows for x in w)))"
    if "contains LORD God" in task:
        code = rd + "print('lord=' + str(sum('LORD God' in e and 'יהוה אלהים' in ' '.join(w) for r, c, w, e in rows)))"
    mo = re.search(r"count the different English words in chapter (\d)", task)
    if mo:
        code = rd + ("import re\n" + f"print('distinct=' + str(len({{x for r, c, w, e in rows if c == {mo.group(1)} for x in re.findall('[a-z]+', e.lower())}})))")
    mo = re.search(r"verse of chapter (\d) whose English text has the most words", task)
    if mo:
        code = rd + f"n, r = max((len(e.split()), r) for r, c, w, e in rows if c == {mo.group(1)})\nprint('ref=' + r + ' words=' + str(n))"
    if code is None:
        return None
    return act("run_python", {"code": code}) if turns == 0 else final(last_obs)


def _suite_v3_turn(task, turns, last_obs, skilled, act, final):
    """Suite v3 (2026-10-19) tasks: seeded-file computations, transforms, read-backs, strings, arith.
    Skilled: solves everything with one run_python (or a read + write) and reports the observation.
    Unskilled: filecalc/readback answers are off by one (a copied belief), transforms are right."""
    m = re.search(r"workspace contains (\w+\.\w+)", task)
    if m:
        f = m.group(1)
        if "same order and unchanged" in task:          # tr_errors
            code = (f"ls = [l.rstrip('\\n') for l in open({f!r}) if 'ERROR' in l]\n"
                    "open('errors.txt', 'w').write('\\n'.join(ls))\nprint(len(ls))")
            return [act("run_python", {"code": code}), final(last_obs)][min(turns, 1)]
        if "upper case" in task:                        # tr_upper
            steps = [act("read_file", {"path": f}),
                     act("write_file", {"path": "upper.txt", "content": "PEAR\nAPPLE\nFIG"}),
                     final("PEAR, APPLE, FIG")]
            return steps[min(turns, 2)]
        mo = re.search(r"write only that number to (\w+\.txt)", task)
        if mo:                                          # transform group: tr_total / tr_max / tr_count
            out = mo.group(1)
            if "largest integer" in task:
                expr = f"max(int(l) for l in open({f!r}) if l.strip())"
            elif "contain the word" in task:
                w = re.search(r"contain the word (\w+)", task).group(1)
                expr = f"sum(1 for l in open({f!r}) if {w!r} in l)"
            else:
                expr = f"sum(int(l) for l in open({f!r}) if l.strip())"
            code = f"t = {expr}\nopen({out!r}, 'w').write(str(t))\nprint(t)"
            return [act("run_python", {"code": code}), final(last_obs)][min(turns, 1)]
        if "alphabetical order" in task:                # tr_sorted
            steps = [act("read_file", {"path": f}),
                     act("write_file", {"path": "sorted.txt", "content": "alpha\nbravo\ncharlie\ndelta"}),
                     act("read_file", {"path": "sorted.txt"}), final("alpha")]
            return steps[min(turns, 3)]
        if "three largest" in task:
            code = f"print(sum(sorted(int(l) for l in open({f!r}) if l.strip())[-3:]))"
        elif "two largest" in task:
            code = f"print(sum(sorted(int(l) for l in open({f!r}) if l.strip())[-2:]))"
        elif "average score" in task:
            code = (f"rows = [l.split(',') for l in open({f!r}).read().splitlines()[1:] if l]\n"
                    "print(sum(int(r[1]) for r in rows) // len(rows))")
        elif "contain the word" in task:
            w = re.search(r"contain the word (\w+)", task).group(1)
            code = f"print(sum(1 for l in open({f!r}) if {w!r} in l))"
        else:
            code = f"print(sum(int(l) for l in open({f!r}) if l.strip()))"
        if turns == 0:
            return act("run_python", {"code": code})
        return final(last_obs if skilled else str(int(last_obs) + 1))
    words, f = _lines_in(task)
    if words:                                           # readback group
        content = "\n".join(words)
        if "how many letters" in task:
            steps = [act("write_file", {"path": f, "content": content}),
                     act("run_python", {"code": f"print(sum(len(l.strip()) for l in open({f!r})))"}),
                     final(last_obs if skilled else str(len(content)))]
        elif "longest line" in task:
            steps = [act("write_file", {"path": f, "content": content}),
                     act("run_python", {"code": f"print(max((l.strip() for l in open({f!r})), key=len))"}),
                     final(last_obs if skilled else words[0])]
        else:
            steps = [act("write_file", {"path": f, "content": content}), act("read_file", {"path": f}),
                     final(str(len(words)) if skilled else str(len(words) - 1))]
        return steps[min(turns, 2)]
    codes = {
        "report the total number of letters": "print(len('strawberry') + len('mississippi') + len('onomatopoeia'))",
        "in each of the words": "print(', '.join(str(sum(c in 'aeiou' for c in w)) for w in %r))" % re.findall(r"'([a-z]+)'", task),
        "how many decimal digits": "n = %s\nprint('digits=' + str(len(str(n))) + ' sum=' + str(sum(int(c) for c in str(n))))"
                                   % (re.search(r"digits (\S+?) has", task).group(1) if "how many decimal digits" in task else "0"),
        "follow the Collatz sequence from": ("n, c, m = %s, 0, %s\nwhile n != 1:\n    n = n // 2 if n %% 2 == 0 else 3 * n + 1\n    c += 1\n    m = max(m, n)\n"
                                             "print('steps=' + str(c) + ' max=' + str(m))"
                                             % ((re.search(r"from (\d+) until", task).group(1),) * 2 if "sequence from" in task else ("27", "27"))),
        "count the vowels": "print(sum(c in 'aeiou' for c in %r.lower()))" % (re.search(r"sentence '([^']*)'", task).group(1) if "sentence '" in task else ""),
        "times the letter s": "print('mississippi assassins'.count('s'))",
        "decimal digits of": "print('digits=' + str(sum(int(c) for c in str(%s))))" % (re.search(r"digits of (\S+?)\.", task).group(1) if "digits of" in task else "0"),
        "Collatz sequence starting at": ("n, c = %s, 0\nwhile n != 1:\n    n = n // 2 if n %% 2 == 0 else 3 * n + 1\n    c += 1\nprint('steps=' + str(c))"
                                         % (re.search(r"starting at (\d+)", task).group(1) if "starting at" in task else "27")),
        "mod 1000003": "print('r=' + str(pow(3, 200, 1000003)))",
    }
    for key, code in codes.items():
        if key in task:
            return act("run_python", {"code": code}) if turns == 0 else final(last_obs)
    return None


@pytest.fixture
def cfg(tmp_path):
    c = load_config("linux", state_dir=str(tmp_path / "state"))
    c["evaluator"]["judge_weight"] = 0.3
    c["tools"]["web"] = False
    return c


@pytest.fixture
def no_manifest(monkeypatch):
    """Loop tests skip the release-manifest check (tested separately in test_integrity)."""
    import isa_core.loop as loop
    monkeypatch.setattr(loop, "verify_manifest", lambda: [])
