"""v2.8.6: run_python children run in UTF-8 mode (Hebrew file I/O and print on Windows); a file check on a
file in another encoding fails instead of raising."""
import sys
from pathlib import Path

from isa_core.agent import RunResult
from isa_core.evaluator import check_details
from isa_core.tools import registry as reg
from isa_core.tools.registry import ToolRegistry

HE = "שלום עולם"


def _tools(tmp_path):
    return ToolRegistry(workspace=tmp_path, policy={"python": "subprocess", "timeout_s": 30})


def test_child_command_has_utf8_mode(tmp_path, monkeypatch):
    seen = {}
    real = reg.run_child

    def spy(args, **kw):
        seen["args"] = list(args)
        return real(args, **kw)

    monkeypatch.setattr(reg, "run_child", spy)
    assert _tools(tmp_path).execute("run_python", {"code": "print(1)"}).success
    a = seen["args"]
    assert a[0] == sys.executable and a[1:3] == ["-X", "utf8"] and "-E" in a


def test_utf8_mode_is_on_in_the_child_even_with_a_non_utf8_locale(tmp_path, monkeypatch):
    monkeypatch.setenv("LANG", "C"); monkeypatch.setenv("LC_ALL", "C")   # kept by _child_env: would give ASCII without -X utf8
    r = _tools(tmp_path).execute("run_python", {"code": "import sys, locale\nprint(sys.flags.utf8_mode, sys.stdout.encoding, locale.getpreferredencoding(False))"})
    assert r.success and r.output.lower().replace("-", "") == "1 utf8 utf8"


def test_hebrew_roundtrip_open_and_print(tmp_path, monkeypatch):
    monkeypatch.setenv("LANG", "C"); monkeypatch.setenv("LC_ALL", "C")
    t = _tools(tmp_path)
    (tmp_path / "in.txt").write_text(HE, encoding="utf-8")
    r = t.execute("run_python", {"code": "s = open('in.txt').read()\nopen('out.txt', 'w').write(s[::-1])\nprint(s, len(s))"})
    assert r.success, r.output
    assert r.output == f"{HE} {len(HE)}"
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == HE[::-1]
    assert t.execute("read_file", {"path": "out.txt"}).output == HE[::-1]


def test_error_output_with_hebrew_is_returned(tmp_path):
    r = _tools(tmp_path).execute("run_python", {"code": f"raise ValueError('{HE}')"})
    assert not r.success and HE in r.output


def test_file_check_on_a_non_utf8_file_fails_without_raising(tmp_path):
    (tmp_path / "plain.txt").write_bytes(HE.encode("cp1255"))
    task = {"id": "t", "checks": {"file_equals": {"path": "plain.txt", "content": HE}}}
    passed, total, notes, public = check_details(task, RunResult(task="t", final_answer="x"), Path(tmp_path))
    assert (passed, total) == (0, 1) and "plain.txt" in notes[0]
