"""Tests for the read-only offline documentation and repository hygiene checker.

Synthetic leak strings are built at runtime so this file does not contain
contiguous path, marker, or identifier text. Fixtures live only under tmp_path.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "suite_hygiene.py"
TEST_FILE = Path(__file__).resolve()


def _run(root: Path | None = None, *extra: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(SCRIPT)]
    if root is not None:
        command.extend(["--root", str(root)])
    command.extend(extra)
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _load_checker():
    name = "suite_hygiene_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load hygiene checker")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _fence() -> str:
    return "`" * 3


def _win_drive() -> str:
    return "C" + ":" + "\\" + "src" + "\\" + "proj"


def _win_drive_forward() -> str:
    return "D" + ":" + "/" + "work" + "/" + "tree"


def _win_users() -> str:
    return "C" + ":" + "\\" + "Users" + "\\" + "exampleuser" + "\\" + "proj"


def _proton_space() -> str:
    return "Proton" + " " + "Drive" + "\\" + "Notes"


def _proton_joined() -> str:
    return "Proton" + "Drive" + "-" + "Account"


def _ask_id() -> str:
    return "ASK" + "-" + "12"


def _coord_id() -> str:
    return "COORD" + "_" + "7A"


def _open_ask_id() -> str:
    return "OPEN" + "-ASK-" + "3"


def _scratch_local() -> str:
    return "local" + "-scratch" + "/notes.txt"


def _scratch_tmp() -> str:
    return "/" + "tmp" + "/" + "scratch" + "/out.txt"


def _scratch_home() -> str:
    return "~/" + "scratch" + "/draft.md"


def _conflict_start() -> str:
    return "<" * 7 + " HEAD"


def _conflict_mid() -> str:
    return "=" * 7


def _conflict_end() -> str:
    return ">" * 7 + " branch"


def _unix_home() -> str:
    return "/" + "home" + "/" + "exampleuser" + "/" + "proj"


def _tmp_dir() -> str:
    return "/" + "tmp" + "/" + "work" + "/" + "out.txt"


def test_clean_tree(tmp_path: Path) -> None:
    target = tmp_path / "readme.md"
    _write(
        target,
        "hello\n"
        "```bash\n"
        "echo ok\n"
        "```\n"
        "1. Start the server:\n"
        "   ```bash\n"
        "   echo nested\n"
        "   ```\n"
        "users folder is generic\n"
        "see https://example.invalid/docs\n"
        "note = \"server:\\n\"\n"
        "snippet = \"class A:\\n    x = 3\"\n"
        "========\n",
    )
    _write(tmp_path / "src" / "app.py", "print('ok')\n")
    (tmp_path / "empty.txt").write_bytes(b"")
    before = target.read_bytes()
    mode = target.stat().st_mode
    proc = _run(tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert proc.stderr == ""
    assert target.read_bytes() == before
    assert target.stat().st_mode == mode


def test_crlf_line_endings(tmp_path: Path) -> None:
    (tmp_path / "crlf.txt").write_bytes(b"one\r\ntwo\r\n")
    _write(tmp_path / "lf.txt", "one\ntwo\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == ["crlf.txt:1: crlf: crlf line endings"]


def test_utf8_bom(tmp_path: Path) -> None:
    (tmp_path / "bom.txt").write_bytes(b"\xef\xbb\xbfhello\n")
    _write(tmp_path / "plain.txt", "hello\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == ["bom.txt:1: utf8_bom: utf-8 bom"]


def test_trailing_whitespace(tmp_path: Path) -> None:
    _write(tmp_path / "space.txt", "ok\nbad  \nalso\t\nclean\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "space.txt:2: trailing_whitespace: trailing whitespace",
        "space.txt:3: trailing_whitespace: trailing whitespace",
    ]


def test_missing_final_newline(tmp_path: Path) -> None:
    (tmp_path / "nonewline.txt").write_bytes(b"hello")
    _write(tmp_path / "ok.txt", "hello\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "nonewline.txt:1: missing_final_newline: missing final newline",
    ]


def test_conflict_markers(tmp_path: Path) -> None:
    _write(
        tmp_path / "conflict.txt",
        "\n".join(["keep", _conflict_start(), "left", _conflict_mid(), "right", _conflict_end()])
        + "\n",
    )
    _write(tmp_path / "heading.txt", "Title\n" + ("=" * 8) + "\n" + ("=" * 6) + "\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "conflict.txt:2: conflict_marker: git conflict marker",
        "conflict.txt:4: conflict_marker: git conflict marker",
        "conflict.txt:6: conflict_marker: git conflict marker",
    ]


def test_unclosed_fence(tmp_path: Path) -> None:
    _write(tmp_path / "open.md", "intro\n" + _fence() + "bash\necho hi\n")
    _write(tmp_path / "closed.md", _fence() + "\nok\n" + _fence() + "\n")
    _write(tmp_path / "notes.txt", _fence() + " not markdown\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "open.md:2: unclosed_fence: unclosed markdown code fence",
    ]


def test_fence_on_list_item(tmp_path: Path) -> None:
    numbered = "4. " + _fence() + "bash\n   echo hi\n   " + _fence() + "\n"
    bulleted = "- " + _fence() + "\ncode\n" + _fence() + "\n"
    valid = "4. Start the server:\n   " + _fence() + "bash\n   echo hi\n   " + _fence() + "\n"
    _write(tmp_path / "numbered.md", numbered)
    _write(tmp_path / "bulleted.md", bulleted)
    _write(tmp_path / "valid.md", valid)
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "bulleted.md:1: fence_on_list_item: code fence opened on a list-item line",
        "numbered.md:1: fence_on_list_item: code fence opened on a list-item line",
    ]


def test_windows_and_proton_paths(tmp_path: Path) -> None:
    _write(
        tmp_path / "paths.txt",
        "\n".join([_win_drive(), _win_drive_forward(), _proton_space(), _proton_joined(), _win_users()])
        + "\n",
    )
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "paths.txt:1: windows_drive_path: local windows path",
        "paths.txt:2: windows_drive_path: local windows path",
        "paths.txt:3: proton_drive_path: cloud folder path",
        "paths.txt:4: proton_drive_path: cloud folder path",
    ]
    assert _win_drive() not in proc.stdout
    assert "Proton" not in proc.stdout
    assert "exampleuser" not in proc.stdout


def test_coordination_ids(tmp_path: Path) -> None:
    _write(
        tmp_path / "ids.txt",
        "\n".join([_ask_id(), _coord_id(), _open_ask_id(), "please ask later"]) + "\n",
    )
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "ids.txt:1: coordination_id: private coordination id",
        "ids.txt:2: coordination_id: private coordination id",
        "ids.txt:3: coordination_id: private coordination id",
    ]
    assert _ask_id() not in proc.stdout
    assert _coord_id() not in proc.stdout


def test_scratch_references(tmp_path: Path) -> None:
    _write(
        tmp_path / "notes.txt",
        "\n".join(
            [
                _scratch_local(),
                _scratch_tmp(),
                _scratch_home(),
                "workspace scratch folder is fine",
            ]
        )
        + "\n",
    )
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "notes.txt:1: scratch_ref: stray local scratch reference",
        "notes.txt:2: scratch_ref: stray local scratch reference",
        "notes.txt:3: scratch_ref: stray local scratch reference",
    ]
    assert _scratch_tmp() not in proc.stdout


def test_strict_home_and_tmp_paths(tmp_path: Path) -> None:
    _write(tmp_path / "local.txt", _unix_home() + "\n" + _tmp_dir() + "\n")
    relaxed = _run(tmp_path)
    assert relaxed.returncode == 0
    assert relaxed.stdout == ""
    strict = _run(tmp_path, "--strict")
    assert strict.returncode == 1
    assert strict.stdout.splitlines() == [
        "local.txt:1: unix_home_path: local home path",
        "local.txt:2: tmp_path: local temporary path",
    ]
    assert "exampleuser" not in strict.stdout


def test_json_output(tmp_path: Path) -> None:
    (tmp_path / "bom.txt").write_bytes(b"\xef\xbb\xbfhello\n")
    proc = _run(tmp_path, "--json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert payload["findings"] == [
        {
            "line": 1,
            "path": "bom.txt",
            "rule": "utf8_bom",
            "summary": "utf-8 bom",
        }
    ]
    clean = tmp_path / "clean"
    clean.mkdir()
    _write(clean / "ok.txt", "ok\n")
    clean_proc = _run(clean, "--json")
    assert clean_proc.returncode == 0
    assert json.loads(clean_proc.stdout) == {"findings": [], "ok": True}


def test_skips_git_venv_cache_and_binary(tmp_path: Path) -> None:
    git = tmp_path / ".git"
    git.mkdir()
    (git / "hidden.txt").write_bytes(b"secret  \r\n")
    venv = tmp_path / ".venv" / "lib"
    venv.mkdir(parents=True)
    _write(venv / "pkg.py", "x = 1  \n")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "mod.txt").write_bytes(b"nope\r\n")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01trailing  \r\n")
    (tmp_path / "blob.dat").write_bytes(b"\x00hidden  \n")
    _write(tmp_path / "keep.txt", "ok\n")
    proc = _run(tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""


def test_missing_root_is_usage_error(tmp_path: Path) -> None:
    proc = _run(tmp_path / "nope")
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "not a directory" in proc.stderr


def test_cli_exit_codes(tmp_path: Path) -> None:
    _write(tmp_path / "ok.txt", "ok\n")
    clean = _run(tmp_path)
    assert clean.returncode == 0
    _write(tmp_path / "bad.txt", "bad \n")
    dirty = _run(tmp_path)
    assert dirty.returncode == 1
    help_proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--root" in help_proc.stdout
    assert "--json" in help_proc.stdout
    assert "--strict" in help_proc.stdout


def test_default_root_is_repository_root() -> None:
    checker = _load_checker()
    assert checker.default_root() == ROOT


def test_new_files_pass_self_check(tmp_path: Path) -> None:
    for source in (SCRIPT, TEST_FILE):
        target = tmp_path / source.name
        target.write_bytes(source.read_bytes())
        before = source.read_bytes()
        proc = _run(tmp_path)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert source.read_bytes() == before
        target.unlink()


def test_tilde_fence_and_longer_closer(tmp_path: Path) -> None:
    _write(tmp_path / "tilde.md", "~~~\ncode\n~~~~\n")
    _write(tmp_path / "short.md", _fence() + "\ncode\n``\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "short.md:1: unclosed_fence: unclosed markdown code fence",
    ]


@pytest.mark.parametrize(
    "payload,rule",
    [
        (b"line\r\n", "crlf"),
        (b"\xef\xbb\xbfok\n", "utf8_bom"),
        (b"trail \n", "trailing_whitespace"),
        (b"no-newline", "missing_final_newline"),
    ],
)
def test_byte_hygiene_rules(tmp_path: Path, payload: bytes, rule: str) -> None:
    (tmp_path / "sample.txt").write_bytes(payload)
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert any(rule in line for line in proc.stdout.splitlines())
