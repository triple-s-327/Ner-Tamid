"""Tests for the read-only public repository scrub checker.

Synthetic leak strings are built at runtime so this file does not contain
contiguous path, token, or key text. Fixtures live only under tmp_path.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "scrub_check.py"

_FILENAME_CASES: tuple[tuple[str, str, bool], ...] = (
    ("BOARD.md", "BOARD*.md", False),
    ("COORDINATION.md", "COORDINATION*.md", False),
    ("HANDOFF.md", "HANDOFF*.md", False),
    ("OPEN-ASKS.md", "OPEN-ASKS*.md", False),
    ("PROGRESS-2.md", "PROGRESS*.md", False),
    ("PROJECT-INSTRUCTIONS.md", "PROJECT-INSTRUCTIONS*.md", False),
    ("app.apk", "*.apk", False),
    ("docs/HANDOFF.md", "HANDOFF*.md", False),
    ("events.jsonl", "*.jsonl", False),
    ("file Name clash.txt", "*Name clash*", False),
    ("model.gguf", "*.gguf", False),
    ("notes Edit conflict copy.md", "*Edit conflict*", False),
    ("run.log", "*.log", False),
    ("trace.log", "*.log", True),
)


def _run(root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root), *extra],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _sk() -> str:
    return "sk-" + ("A" * 16)


def _ghp() -> str:
    return "ghp_" + ("b" * 20)


def _xai() -> str:
    return "xai-" + ("c" * 16)


def _private_key(kind: str) -> str:
    return "BEGIN " + kind + " PRIVATE KEY"


def _win(drive: str = "C", folder: str = "Users") -> str:
    return drive + ":\\" + folder + "\\" + "exampleuser" + "\\" + "proj"


def _session() -> str:
    return "/" + "sessions" + "/" + "examplebox" + "/note.txt"


def _materialize(root: Path, rel: str, is_dir: bool) -> None:
    path = root / rel
    if is_dir:
        path.mkdir(parents=True, exist_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x\n", encoding="utf-8")


def test_clean_tree(tmp_path: Path) -> None:
    (tmp_path / "readme.md").write_text(
        "hello\nsessions are discussed here\nusers folder is generic\n",
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "empty.txt").write_bytes(b"")
    target = tmp_path / "src" / "app.py"
    before = target.read_bytes()
    mode = target.stat().st_mode
    proc = _run(tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert proc.stderr == ""
    assert target.read_bytes() == before
    assert target.stat().st_mode == mode


def test_forbidden_filenames(tmp_path: Path) -> None:
    for rel, _pattern, is_dir in _FILENAME_CASES:
        _materialize(tmp_path, rel, is_dir)
    (tmp_path / "README.md").write_text("fine\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("fine\n", encoding="utf-8")
    expected = sorted(
        f"{rel}:0: forbidden_filename: matched {pattern}"
        for rel, pattern, _is_dir in _FILENAME_CASES
    )
    proc = _run(tmp_path)
    again = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == expected
    assert again.stdout == proc.stdout


def test_windows_and_session_paths(tmp_path: Path) -> None:
    text = "\n".join([_win(), _session(), _win("d", "users")]) + "\n"
    (tmp_path / "leak.txt").write_text(text, encoding="utf-8")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "leak.txt:1: windows_user_path: windows user path",
        "leak.txt:2: container_session_path: container session path",
        "leak.txt:3: windows_user_path: windows user path",
    ]
    assert "exampleuser" not in proc.stdout
    assert "/" + "sessions" + "/" not in proc.stdout


def test_secret_patterns(tmp_path: Path) -> None:
    body = "\n".join(
        [
            _sk(),
            _ghp(),
            _xai(),
            _private_key("RSA"),
            _private_key("OPENSSH"),
            _private_key("EC"),
        ]
    ) + "\n"
    (tmp_path / "secrets.txt").write_text(body, encoding="utf-8")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "secrets.txt:1: secret_sk: api token pattern",
        "secrets.txt:2: secret_ghp: api token pattern",
        "secrets.txt:3: secret_xai: api token pattern",
        "secrets.txt:4: private_key: private key header",
        "secrets.txt:5: private_key: private key header",
        "secrets.txt:6: private_key: private key header",
    ]
    assert "sk-" not in proc.stdout
    assert "ghp_" not in proc.stdout
    assert "xai-" not in proc.stdout
    assert "PRIVATE KEY" not in proc.stdout
    assert "BEGIN" not in proc.stdout


def test_deny_term(tmp_path: Path) -> None:
    term_a = "placeholder-sync-name"
    term_b = "other-marker"
    term_re = "marker-[0-9]+"
    (tmp_path / "a.txt").write_text(
        "alpha " + term_a.upper() + " beta " + term_b + " marker-42\n",
        encoding="utf-8",
    )
    flagged = _run(tmp_path, "--deny-term", term_a, "--deny-term", term_b, "--deny-term", term_re)
    assert flagged.returncode == 1
    assert flagged.stdout.splitlines() == [
        "a.txt:1: deny_term: denied term matched: " + term_re,
        "a.txt:1: deny_term: denied term matched: " + term_b,
        "a.txt:1: deny_term: denied term matched: " + term_a,
    ]
    clean = _run(tmp_path)
    assert clean.returncode == 0
    assert clean.stdout == ""


def test_deny_term_literal_fallback(tmp_path: Path) -> None:
    term = "placeholder["
    (tmp_path / "a.txt").write_text("see placeholder[ now\n", encoding="utf-8")
    proc = _run(tmp_path, "--deny-term", term)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "a.txt:1: deny_term: denied term matched: " + term,
    ]


def test_commit_msg_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.txt").write_text("clean\n", encoding="utf-8")
    msg = tmp_path / "COMMIT_EDITMSG"
    msg.write_text("ship " + _sk() + "\n", encoding="utf-8")
    clean = _run(repo, "--commit-msg-file", str(repo / "ok.txt"))
    assert clean.returncode == 0
    assert clean.stdout == ""
    proc = _run(repo, "--commit-msg-file", str(msg))
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "../COMMIT_EDITMSG:1: secret_sk: api token pattern",
    ]
    assert "sk-" not in proc.stdout


def test_binary_skip(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01" + _sk().encode("ascii") + b"\xff")
    (tmp_path / "odd.dat").write_bytes(bytes([0xFF, 0xFE, 0xFD]) + _ghp().encode("ascii"))
    proc = _run(tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert proc.stderr == ""


def test_git_dir_excluded(tmp_path: Path) -> None:
    git = tmp_path / ".git"
    (git / "objects").mkdir(parents=True)
    (git / "HANDOFF.md").write_text("notes\n", encoding="utf-8")
    (git / "objects" / "pack.jsonl").write_text(_sk() + "\n", encoding="utf-8")
    nested = tmp_path / "sub" / ".git"
    nested.mkdir(parents=True)
    (nested / "run.log").write_text("noise\n", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("ok\n", encoding="utf-8")
    proc = _run(tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""

    msg = git / "COMMIT_EDITMSG"
    msg.write_text(_session() + "\n", encoding="utf-8")
    hidden = _run(tmp_path)
    assert hidden.returncode == 0
    shown = _run(tmp_path, "--commit-msg-file", str(msg))
    assert shown.returncode == 1
    assert shown.stdout.splitlines() == [
        ".git/COMMIT_EDITMSG:1: container_session_path: container session path",
    ]


def test_missing_root_is_usage_error(tmp_path: Path) -> None:
    proc = _run(tmp_path / "nope")
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "not a directory" in proc.stderr


def test_repo_tree_passes() -> None:
    """The tracked tree, including isa_core and platforms, stays clean.

    Synthetic fixtures are created under tmp_path and are not part of this scan.
    """
    proc = _run(ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout == ""
    core = _run(ROOT / "isa_core")
    platforms = _run(ROOT / "platforms")
    assert core.returncode == 0, core.stdout + core.stderr
    assert platforms.returncode == 0, platforms.stdout + platforms.stderr
    assert core.stdout == ""
    assert platforms.stdout == ""
