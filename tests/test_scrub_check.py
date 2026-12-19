"""Tests for the read-only public repository scrub checker.

Synthetic leak strings are built at runtime so this file does not contain
contiguous path, token, or key text. Fixtures live only under tmp_path.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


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


def _sk_ant() -> str:
    return "sk-" + "ant-" + ("D" * 12) + "-" + ("E" * 4)


def _sk_proj() -> str:
    return "sk-" + "proj-" + ("F" * 12) + "_" + ("G" * 4)


def _ghp(count: int = 20) -> str:
    return "ghp_" + ("b" * count)


def _github_pat(count: int = 20) -> str:
    return "github" + "_pat_" + ("h" * (count - 1)) + "_"


def _xai() -> str:
    return "xai-" + ("c" * 16)


def _private_key(kind: str) -> str:
    return "BEGIN " + kind + " PRIVATE KEY"


def _pkcs8_private_key() -> str:
    return "BEGIN " + "PRIVATE KEY"


def _n1_tokens() -> tuple[str, str, str, str]:
    return (_sk_ant(), _sk_proj(), _github_pat(), _pkcs8_private_key())


def _assert_n1_output_clean(stdout: str, tokens: tuple[str, ...]) -> None:
    for token in tokens:
        assert token not in stdout
    assert "sk-" + "ant-" not in stdout
    assert "sk-" + "proj-" not in stdout
    assert "github" + "_pat_" not in stdout
    assert "PRIVATE KEY" not in stdout
    assert "BEGIN" not in stdout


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


def _load_scrub_check():
    name = "scrub_check_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load scrub checker")
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks up the class module in sys.modules while the file executes.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _deny_read(self, *args, **kwargs):
    raise PermissionError("denied")


def test_unreadable_file_in_process(tmp_path: Path, monkeypatch, capsys) -> None:
    """PermissionError on open is a finding on every platform, including root."""
    token = _ghp(24)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "locked.txt").write_text(token + "\n", encoding="utf-8")
    msg = tmp_path / "commit-msg.txt"
    msg.write_text(token + "\n", encoding="utf-8")
    empty = tmp_path / "empty"
    empty.mkdir()
    checker = _load_scrub_check()
    monkeypatch.setattr(checker.Path, "open", _deny_read)

    findings = checker.scan(tree)
    assert [(item.relpath, item.line, item.rule_id) for item in findings] == [
        ("locked.txt", 0, "unreadable_file"),
    ]
    rendered = "\n".join(item.format() for item in findings)
    assert "ghp_" not in rendered
    assert token not in rendered

    capsys.readouterr()
    assert checker.main([str(tree)]) == 1
    tree_out = capsys.readouterr().out
    assert tree_out.splitlines() == ["locked.txt:0: unreadable_file: unreadable file"]
    assert "ghp_" not in tree_out
    assert token not in tree_out

    msg_findings = checker.scan(empty, commit_msg_file=msg)
    rel = Path(os.path.relpath(msg.resolve(), empty.resolve())).as_posix()
    assert [(item.relpath, item.line, item.rule_id) for item in msg_findings] == [
        (rel, 0, "unreadable_file"),
    ]
    assert checker.main([str(empty), "--commit-msg-file", str(msg)]) == 1
    msg_out = capsys.readouterr().out
    assert msg_out.splitlines() == [f"{rel}:0: unreadable_file: unreadable file"]
    assert "ghp_" not in msg_out
    assert token not in msg_out


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod(0) does not block reads on Windows or as root",
)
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


def _git_env() -> dict[str, str]:
    """Environment for git subprocesses, without inherited GIT_* variables."""
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _git(cwd: Path, *args: str, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=text,
        check=True,
        env=_git_env(),
    )


def _git_can_list(root: Path) -> bool:
    return shutil.which("git") is not None and (root / ".git").exists()


def _snapshot_tracked(source: Path, dest: Path) -> None:
    """Copy files git already tracks. Untracked and gitignored paths are omitted."""
    listed = _git(source, "ls-files", "-z", text=False)
    for name in listed.stdout.decode("utf-8").split("\0"):
        if not name:
            continue
        src = source / name
        if not src.is_file():
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def _assert_clean(root: Path) -> None:
    proc = _run(root)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout == ""


def test_repo_tree_passes(tmp_path: Path) -> None:
    """Tracked package trees stay clean. ROOT itself is only read.

    With git, scan a snapshot of tracked files so ignored files under
    isa_core or platforms are not part of the check. Without git or .git,
    scan those two directories in place.
    """
    if _git_can_list(ROOT):
        snapshot = tmp_path / "tracked"
        _snapshot_tracked(ROOT, snapshot)
        targets = (snapshot, snapshot / "isa_core", snapshot / "platforms")
    else:
        targets = (ROOT / "isa_core", ROOT / "platforms")
    for target in targets:
        _assert_clean(target)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_gitignored_log_excluded_from_snapshot(tmp_path: Path) -> None:
    repo = tmp_path / "mini"
    repo.mkdir()
    _git(repo, "init")
    (repo / "keep.txt").write_text("clean\n", encoding="utf-8")
    (repo / ".gitignore").write_text("logs/\n", encoding="utf-8")
    ignored = repo / "logs" / "run.log"
    ignored.parent.mkdir()
    ignored.write_text(_ghp(24) + "\n", encoding="utf-8")
    _git(repo, "add", "--", "keep.txt", ".gitignore")
    snapshot = tmp_path / "tracked"
    _snapshot_tracked(repo, snapshot)
    assert ignored.is_file()
    assert not (snapshot / "logs" / "run.log").exists()
    _assert_clean(snapshot)
    assert "ghp_" not in _run(snapshot).stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_git_calls_leave_foreign_index_unchanged(tmp_path: Path, monkeypatch) -> None:
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    _git(foreign, "init")
    (foreign / "keep.txt").write_text("clean\n", encoding="utf-8")
    ignore_path = foreign / ".gitignore"
    ignore_path.write_text("logs/\n", encoding="utf-8")
    _git(foreign, "add", "--", "keep.txt", ".gitignore")
    index_path = foreign / ".git" / "index"
    index_before = index_path.read_bytes()
    ignore_before = ignore_path.read_bytes()
    monkeypatch.setenv("GIT_DIR", os.fspath((foreign / ".git").resolve()))
    monkeypatch.setenv("GIT_INDEX_FILE", os.fspath(index_path.resolve()))

    repo = tmp_path / "work"
    repo.mkdir()
    _git(repo, "init")
    (repo / "keep.txt").write_text("clean\n", encoding="utf-8")
    (repo / ".gitignore").write_text("logs/\n", encoding="utf-8")
    ignored = repo / "logs" / "run.log"
    ignored.parent.mkdir()
    ignored.write_text(_ghp(24) + "\n", encoding="utf-8")
    _git(repo, "add", "--", "keep.txt", ".gitignore")
    snapshot = tmp_path / "tracked"
    _snapshot_tracked(repo, snapshot)
    assert ignored.is_file()
    assert not (snapshot / "logs" / "run.log").exists()
    _assert_clean(snapshot)

    assert index_path.read_bytes() == index_before
    assert ignore_path.read_bytes() == ignore_before


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_gitignored_package_files_absent_from_snapshot(tmp_path: Path) -> None:
    repo = tmp_path / "pkg"
    repo.mkdir()
    _git(repo, "init")
    (repo / "isa_core").mkdir()
    (repo / "platforms").mkdir()
    (repo / "isa_core" / "ok.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "platforms" / "ok.txt").write_text("ok\n", encoding="utf-8")
    (repo / ".gitignore").write_text("platforms/*.apk\nisa_core/*.log\n", encoding="utf-8")
    apk = repo / "platforms" / "debug.apk"
    log_file = repo / "isa_core" / "local.log"
    apk.write_bytes(b"apk " + _ghp(24).encode("ascii"))
    log_file.write_text(_ghp(24) + "\n", encoding="utf-8")
    _git(repo, "add", "--", "isa_core/ok.py", "platforms/ok.txt", ".gitignore")
    snapshot = tmp_path / "tracked"
    _snapshot_tracked(repo, snapshot)
    assert apk.is_file() and log_file.is_file()
    assert not (snapshot / "platforms" / "debug.apk").exists()
    assert not (snapshot / "isa_core" / "local.log").exists()
    for target in (snapshot, snapshot / "isa_core", snapshot / "platforms"):
        _assert_clean(target)
        assert "ghp_" not in _run(target).stdout


def test_n1_secret_patterns(tmp_path: Path) -> None:
    tokens = _n1_tokens()
    (tmp_path / "n1.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "n1.txt:1: secret_sk_ant: api token pattern",
        "n1.txt:2: secret_sk_proj: api token pattern",
        "n1.txt:3: secret_github_pat: api token pattern",
        "n1.txt:4: private_key: private key header",
    ]
    assert len(proc.stdout.splitlines()) == len(tokens)
    _assert_n1_output_clean(proc.stdout, tokens)


def test_n1_commit_msg_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "ok.txt").write_text("clean\n", encoding="utf-8")
    tokens = _n1_tokens()
    msg = tmp_path / "COMMIT_EDITMSG"
    msg.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    proc = _run(repo, "--commit-msg-file", str(msg))
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "../COMMIT_EDITMSG:1: secret_sk_ant: api token pattern",
        "../COMMIT_EDITMSG:2: secret_sk_proj: api token pattern",
        "../COMMIT_EDITMSG:3: secret_github_pat: api token pattern",
        "../COMMIT_EDITMSG:4: private_key: private key header",
    ]
    assert len(proc.stdout.splitlines()) == len(tokens)
    _assert_n1_output_clean(proc.stdout, tokens)


def test_n1_sk_shapes_do_not_double_fire(tmp_path: Path) -> None:
    classic = _sk()
    ant = _sk_ant()
    proj = _sk_proj()
    (tmp_path / "mixed.txt").write_text(
        "\n".join([classic, ant, proj]) + "\n",
        encoding="utf-8",
    )
    proc = _run(tmp_path)
    assert proc.returncode == 1
    assert proc.stdout.splitlines() == [
        "mixed.txt:1: secret_sk: api token pattern",
        "mixed.txt:2: secret_sk_ant: api token pattern",
        "mixed.txt:3: secret_sk_proj: api token pattern",
    ]
    assert classic not in proc.stdout
    assert ant not in proc.stdout
    assert proj not in proc.stdout
    assert "sk-" not in proc.stdout
