"""Tests for the read-only public repository scrub checker.

Synthetic leak strings are built at runtime so this file does not contain
contiguous path, token, or key text. Fixtures live only under tmp_path.
"""

from __future__ import annotations

import shutil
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


def _ghp(count: int = 20) -> str:
    return "ghp_" + ("b" * count)


def _xai() -> str:
    return "xai-" + ("c" * 16)


def _private_key(kind: str) -> str:
    return "BEGIN " + kind + " PRIVATE KEY"


def _win(drive: str = "C", folder: str = "Users", sep: str = "\\") -> str:
    return drive + ":" + sep + folder + sep + "exampleuser" + sep + "proj"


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


def test_windows_escaped_and_forward_slash(tmp_path: Path) -> None:
    escaped = _win(sep="\\\\")
    forward = _win(drive="c", folder="users", sep="/")
    (tmp_path / "win.txt").write_text(escaped + "\n" + forward + "\n", encoding="utf-8")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "win.txt:1: windows_user_path: windows user path",
        "win.txt:2: windows_user_path: windows user path",
    ]
    assert "exampleuser" not in proc.stdout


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
        "a.txt:1: deny_term: denied term #1 matched",
        "a.txt:1: deny_term: denied term #2 matched",
        "a.txt:1: deny_term: denied term #3 matched",
    ]
    for term in (term_a, term_a.upper(), term_b, term_re, "marker-42"):
        assert term not in flagged.stdout
    clean = _run(tmp_path)
    assert clean.returncode == 0
    assert clean.stdout == ""


def test_deny_term_literal_fallback(tmp_path: Path) -> None:
    term = "placeholder["
    (tmp_path / "a.txt").write_text("see placeholder[ now\n", encoding="utf-8")
    proc = _run(tmp_path, "--deny-term", term)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "a.txt:1: deny_term: denied term #1 matched",
    ]
    assert term not in proc.stdout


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


def _utf16(text: str, byte_order: str) -> bytes:
    if byte_order == "le":
        return b"\xff\xfe" + text.encode("utf-16-le")
    return b"\xfe\xff" + text.encode("utf-16-be")


def test_utf16_and_latin1_tokens(tmp_path: Path) -> None:
    token = _ghp(24)
    (tmp_path / "le.txt").write_bytes(_utf16(token + "\n", "le"))
    (tmp_path / "be.txt").write_bytes(_utf16(token + "\n", "be"))
    (tmp_path / "latin.txt").write_bytes(bytes([0x92]) + b" " + token.encode("ascii") + b"\n")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "be.txt:1: secret_ghp: api token pattern",
        "latin.txt:1: secret_ghp: api token pattern",
        "le.txt:1: secret_ghp: api token pattern",
    ]
    assert "ghp_" not in proc.stdout


def test_commit_msg_utf16_and_latin1(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.txt").write_text("clean\n", encoding="utf-8")
    token = _ghp(24)
    payloads = {
        "msg-le.txt": _utf16(token + "\n", "le"),
        "msg-be.txt": _utf16(token + "\n", "be"),
        "msg-latin.txt": bytes([0x92]) + b" " + token.encode("ascii") + b"\n",
    }
    for name, payload in payloads.items():
        path = tmp_path / name
        path.write_bytes(payload)
        proc = _run(repo, "--commit-msg-file", str(path))
        assert proc.returncode == 1
        assert proc.stdout.splitlines() == [
            "../" + name + ":1: secret_ghp: api token pattern",
        ]
        assert "ghp_" not in proc.stdout


def test_binary_skip(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01" + _ghp(24).encode("ascii") + b"\xff")
    proc = _run(tmp_path)
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert proc.stderr == ""


def test_commit_msg_binary_is_a_finding(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.txt").write_text("clean\n", encoding="utf-8")
    msg = tmp_path / "binary-msg.bin"
    msg.write_bytes(b"\x00\x01" + _ghp(24).encode("ascii"))
    proc = _run(repo, "--commit-msg-file", str(msg))
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "../binary-msg.bin:0: binary_file: binary file",
    ]
    assert "ghp_" not in proc.stdout


def test_unreadable_file(tmp_path: Path) -> None:
    locked = tmp_path / "locked.txt"
    locked.write_text(_ghp(24) + "\n", encoding="utf-8")
    locked.chmod(0)
    msg = tmp_path / "locked-msg.txt"
    msg.write_text("clean\n", encoding="utf-8")
    msg.chmod(0)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.txt").write_text("clean\n", encoding="utf-8")
    try:
        proc = _run(tmp_path)
        assert proc.returncode == 1
        assert "locked.txt:0: unreadable_file: unreadable file" in proc.stdout.splitlines()
        assert "ghp_" not in proc.stdout
        shown = _run(repo, "--commit-msg-file", str(msg))
        assert shown.returncode == 1
        assert shown.stdout.splitlines() == [
            "../locked-msg.txt:0: unreadable_file: unreadable file",
        ]
    finally:
        locked.chmod(0o644)
        msg.chmod(0o644)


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


def _snapshot_tracked(dest: Path) -> None:
    """Copy files git already tracks. Untracked and gitignored paths are omitted."""
    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    for name in listed.stdout.decode("utf-8").split("\0"):
        if not name:
            continue
        src = ROOT / name
        if not src.is_file():
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def test_repo_tree_passes(tmp_path: Path) -> None:
    """Tracked files stay clean, including isa_core and platforms.

    A gitignored local artifact such as logs/run.log is not part of the root
    check. Synthetic fixtures live under tmp_path.
    """
    ignored = ROOT / "logs" / "run.log"
    ignored.parent.mkdir(exist_ok=True)
    ignored.write_text(_ghp(24) + "\n", encoding="utf-8")
    try:
        snapshot = tmp_path / "tracked"
        _snapshot_tracked(snapshot)
        proc = _run(snapshot)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert not (snapshot / "logs" / "run.log").exists()
        core = _run(ROOT / "isa_core")
        platforms = _run(ROOT / "platforms")
        assert core.returncode == 0, core.stdout + core.stderr
        assert platforms.returncode == 0, platforms.stdout + platforms.stderr
        assert core.stdout == ""
        assert platforms.stdout == ""
    finally:
        ignored.unlink(missing_ok=True)
        try:
            ignored.parent.rmdir()
        except OSError:
            pass
