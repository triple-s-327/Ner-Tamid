#!/usr/bin/env python3
"""Read-only offline documentation and repository hygiene checker.

Walks a directory tree and reports text, Markdown, and public-repo hygiene
findings. The scan never modifies files and never uses the network. Binary
files, version-control metadata, virtualenvs, and caches are skipped.

This checker complements the public-repo scrub checker. It does not repeat
that tool's filename, token, or profile-path rules.

Exit 0 when nothing is found, exit 1 when one or more findings are printed,
and exit 2 on usage errors.

Leak patterns are assembled from pieces so this file does not contain the
contiguous text it is looking for.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "node_modules",
        ".buildozer",
        ".eggs",
        "dist",
        "build",
        ".idea",
        ".vscode",
    }
)

SKIP_FILE_SUFFIXES = frozenset(
    {
        ".bin",
        ".gguf",
        ".rkllm",
        ".apk",
        ".aab",
        ".so",
        ".dll",
        ".exe",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".zip",
        ".tgz",
        ".gz",
        ".tar",
        ".7z",
        ".whl",
        ".pyc",
        ".pyo",
        ".class",
        ".o",
        ".a",
        ".dylib",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".pdf",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".keystore",
        ".jks",
    }
)

MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdown"})

_UTF8_BOM = b"\xef\xbb\xbf"
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")

_CONFLICT_START = "<" * 7
_CONFLICT_MID = "=" * 7
_CONFLICT_END = ">" * 7

_WIN_DRIVE_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:"
    + r"[\\/]+"
    + r"(?!"
    + "Users"
    + r"[\\/])"
    + r"[A-Za-z0-9._$%-]{2,}",
    re.IGNORECASE,
)
_PROTON_RE = re.compile(
    "Proton" + r"[ -]?" + "Drive" + r"(?:-[^\s\\/]+)?",
    re.IGNORECASE,
)
_COORD_RE = re.compile(
    r"\b(?:"
    + "ASK"
    + r"[-_]"
    + r"[A-Za-z0-9]+"
    + r"|"
    + "COORD"
    + r"[-_]"
    + r"[A-Za-z0-9]+"
    + r"|"
    + "OPEN"
    + r"[-_]"
    + "ASKS?"
    + r"[-_]"
    + r"[A-Za-z0-9]+"
    + r")\b",
    re.IGNORECASE,
)
_SCRATCH_RE = re.compile(
    r"(?:"
    + "local"
    + r"[-_]"
    + "scratch"
    + r"|"
    + r"(?:/"
    + "tmp"
    + r"|/"
    + "var"
    + r"/"
    + "tmp"
    + r")/"
    + "scratch"
    + r"|"
    + r"~/"
    + "scratch"
    + r")",
    re.IGNORECASE,
)
_UNIX_HOME_RE = re.compile(
    r"(?:/" + "home" + r"/|/" + "Users" + r"/)" + r"[^/\s]+" + r"/",
)
_TMP_PATH_RE = re.compile(r"(?:/" + "tmp" + r"/|/" + "var" + r"/" + "tmp" + r"/)")

_LIST_FENCE_RE = re.compile(
    r"^[ \t]*(?:\d{1,9}[.)]|[-*+])[ \t]+(`{3,}|~{3,})",
)
_FENCE_LINE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True, order=True)
class Finding:
    """One deterministic hygiene finding."""

    relpath: str
    line: int
    rule_id: str
    summary: str

    def format(self) -> str:
        return f"{self.relpath}:{self.line}: {self.rule_id}: {self.summary}"

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.relpath,
            "line": self.line,
            "rule": self.rule_id,
            "summary": self.summary,
        }


def default_root() -> Path:
    """Return the repository root that contains this checker."""
    return Path(__file__).resolve().parents[1]


def _display(path: Path, root: Path) -> str:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return Path(os.path.relpath(resolved, root_resolved)).as_posix()


def _should_skip_dir(name: str) -> bool:
    return name in SKIP_DIR_NAMES


def _is_markdown(path: Path) -> bool:
    return path.suffix.lower() in MARKDOWN_SUFFIXES


def _looks_binary_name(path: Path) -> bool:
    return path.suffix.lower() in SKIP_FILE_SUFFIXES


@dataclass(frozen=True)
class LoadedText:
    """Decoded text payload, or a reason the file cannot be scanned."""

    raw: bytes = b""
    text: str = ""
    lines: tuple[str, ...] = ()
    blocked: str | None = None
    had_utf8_bom: bool = False
    had_crlf: bool = False
    missing_final_newline: bool = False


def _decode_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _load_text(path: Path) -> LoadedText:
    try:
        data = path.read_bytes()
    except OSError:
        return LoadedText(blocked="unreadable")
    if _looks_binary_name(path):
        return LoadedText(blocked="binary")
    had_utf8_bom = data.startswith(_UTF8_BOM)
    payload = data[len(_UTF8_BOM) :] if had_utf8_bom else data
    if payload.startswith(_UTF16_BOMS):
        try:
            text = payload.decode("utf-16")
        except UnicodeDecodeError:
            if b"\x00" in payload:
                return LoadedText(blocked="binary")
            text = _decode_bytes(payload)
        had_crlf = "\r\n" in text or ("\r" in text and "\n" not in text)
        missing = bool(text) and not text.endswith("\n") and not text.endswith("\r")
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = tuple(normalized.split("\n"))
        if lines and lines[-1] == "" and (text.endswith("\n") or text.endswith("\r")):
            lines = lines[:-1]
        return LoadedText(
            raw=data,
            text=normalized,
            lines=lines,
            had_utf8_bom=had_utf8_bom,
            had_crlf=had_crlf,
            missing_final_newline=missing,
        )
    head = payload[:8192]
    if b"\x00" in head or b"\x00" in payload:
        return LoadedText(blocked="binary")
    had_crlf = b"\r\n" in payload or (b"\r" in payload and b"\n" not in payload)
    missing = bool(payload) and not payload.endswith(b"\n")
    text = _decode_bytes(payload)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = tuple(normalized.split("\n"))
    if lines and lines[-1] == "" and payload.endswith((b"\n", b"\r")):
        lines = lines[:-1]
    return LoadedText(
        raw=data,
        text=normalized,
        lines=lines,
        had_utf8_bom=had_utf8_bom,
        had_crlf=had_crlf,
        missing_final_newline=missing,
    )


def _first_crlf_line(raw: bytes, had_utf8_bom: bool) -> int:
    payload = raw[len(_UTF8_BOM) :] if had_utf8_bom else raw
    if payload.startswith(_UTF16_BOMS):
        try:
            text = payload.decode("utf-16")
        except UnicodeDecodeError:
            text = _decode_bytes(payload)
        for index, line in enumerate(text.split("\n"), start=1):
            if "\r" in line:
                return index
        return 1
    line_no = 1
    i = 0
    while i < len(payload):
        byte = payload[i]
        if byte == 0x0D:
            return line_no
        if byte == 0x0A:
            line_no += 1
        i += 1
    return 1


def _fence_marker(line: str) -> tuple[str, int, str] | None:
    match = _FENCE_LINE_RE.match(line)
    if match is None:
        return None
    marker = match.group(2)
    info = match.group(3)
    return marker[0], len(marker), info


def _closing_fence(line: str, open_char: str, open_len: int) -> bool:
    stripped = line.lstrip(" \t")
    if not stripped.startswith(open_char):
        return False
    marker_len = len(stripped) - len(stripped.lstrip(open_char))
    rest = stripped[marker_len:]
    return marker_len >= open_len and rest.strip() == ""


def _scan_markdown_fences(relpath: str, lines: tuple[str, ...]) -> list[Finding]:
    findings: list[Finding] = []
    open_char: str | None = None
    open_len = 0
    open_line = 0
    for line_no, line in enumerate(lines, start=1):
        list_match = _LIST_FENCE_RE.match(line)
        if list_match is not None and open_char is None:
            findings.append(
                Finding(
                    relpath,
                    line_no,
                    "fence_on_list_item",
                    "code fence opened on a list-item line",
                )
            )
            marker = list_match.group(1)
            open_char = marker[0]
            open_len = len(marker)
            open_line = line_no
            continue
        if open_char is not None:
            if _closing_fence(line, open_char, open_len):
                open_char = None
                open_len = 0
                open_line = 0
            continue
        parsed = _fence_marker(line)
        if parsed is None:
            continue
        char, length, _info = parsed
        open_char = char
        open_len = length
        open_line = line_no
    if open_char is not None:
        findings.append(
            Finding(relpath, open_line, "unclosed_fence", "unclosed markdown code fence")
        )
    return findings


def _scan_line_content(
    relpath: str,
    line_no: int,
    line: str,
    *,
    strict: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    stripped = line.rstrip("\r")
    if stripped.endswith((" ", "\t")):
        findings.append(
            Finding(relpath, line_no, "trailing_whitespace", "trailing whitespace")
        )
    marker_line = stripped.lstrip()
    if marker_line.startswith(_CONFLICT_START) or marker_line.startswith(_CONFLICT_END):
        findings.append(
            Finding(relpath, line_no, "conflict_marker", "git conflict marker")
        )
    elif stripped == _CONFLICT_MID:
        findings.append(
            Finding(relpath, line_no, "conflict_marker", "git conflict marker")
        )
    if _WIN_DRIVE_RE.search(line):
        findings.append(
            Finding(relpath, line_no, "windows_drive_path", "local windows path")
        )
    if _PROTON_RE.search(line):
        findings.append(
            Finding(relpath, line_no, "proton_drive_path", "cloud folder path")
        )
    if _COORD_RE.search(line):
        findings.append(
            Finding(relpath, line_no, "coordination_id", "private coordination id")
        )
    if _SCRATCH_RE.search(line):
        findings.append(
            Finding(relpath, line_no, "scratch_ref", "stray local scratch reference")
        )
    if strict:
        if _UNIX_HOME_RE.search(line):
            findings.append(
                Finding(relpath, line_no, "unix_home_path", "local home path")
            )
        if _TMP_PATH_RE.search(line):
            findings.append(
                Finding(relpath, line_no, "tmp_path", "local temporary path")
            )
    return findings


def _scan_loaded(
    relpath: str,
    path: Path,
    loaded: LoadedText,
    *,
    strict: bool,
) -> list[Finding]:
    if loaded.blocked == "unreadable":
        return [Finding(relpath, 0, "unreadable_file", "unreadable file")]
    if loaded.blocked == "binary":
        return []
    findings: list[Finding] = []
    if loaded.had_utf8_bom:
        findings.append(Finding(relpath, 1, "utf8_bom", "utf-8 bom"))
    if loaded.had_crlf:
        findings.append(
            Finding(
                relpath,
                _first_crlf_line(loaded.raw, loaded.had_utf8_bom),
                "crlf",
                "crlf line endings",
            )
        )
    if loaded.missing_final_newline:
        last = len(loaded.lines) if loaded.lines else 1
        findings.append(
            Finding(relpath, last, "missing_final_newline", "missing final newline")
        )
    for line_no, line in enumerate(loaded.lines, start=1):
        findings.extend(_scan_line_content(relpath, line_no, line, strict=strict))
    if _is_markdown(path):
        findings.extend(_scan_markdown_fences(relpath, loaded.lines))
    return findings


def scan(root: Path, *, strict: bool = False) -> list[Finding]:
    """Scan ``root`` and return findings in deterministic order."""
    root = root.resolve()
    findings: list[Finding] = []

    def _on_walk_error(err: OSError) -> None:
        raw = err.filename
        if not raw:
            return
        candidate = Path(raw)
        findings.append(Finding(_display(candidate, root), 0, "unreadable_file", "unreadable file"))

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        dirnames[:] = sorted(name for name in dirnames if not _should_skip_dir(name))
        current = Path(dirpath)
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink():
                continue
            rel = _display(path, root)
            loaded = _load_text(path)
            findings.extend(_scan_loaded(rel, path, loaded, strict=strict))
    return sorted(set(findings))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only offline documentation and repository hygiene checker.",
    )
    parser.add_argument(
        "--root",
        default=None,
        metavar="PATH",
        help="directory to scan (default: repository root)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print findings as JSON",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also flag local home and temporary paths",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root = Path(args.root) if args.root is not None else default_root()
    if not root.is_dir():
        print("not a directory: " + str(root), file=sys.stderr)
        return 2
    findings = scan(root, strict=args.strict)
    if args.json:
        payload = {
            "ok": not findings,
            "findings": [item.as_dict() for item in findings],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for finding in findings:
            print(finding.format())
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
