#!/usr/bin/env python3
"""Read-only public repository scrub checker.

Walks a directory tree and reports hygiene findings for a public release:
forbidden tracking-doc and artifact names, Windows profile paths, container
session paths, and common token or private-key shapes. Optional deny terms
and a commit-message file use the same content checks.

The scan never modifies, deletes, or rewrites files and never uses the
network. Text is decoded as UTF-16 when a BOM is present, then UTF-8, then
latin-1 when the bytes contain no NUL. A NUL byte without a UTF-16 BOM is
treated as binary and skipped in the tree. Unreadable files, and a commit
message that is unreadable or binary, are findings. Deny-term findings cite
the 1-based flag position and do not repeat the term. File-level name
findings use line 0. Exit 0 when nothing is found, exit 1 when one or more
findings are printed, and exit 2 on usage errors.

Leak patterns are assembled from pieces so this file does not contain the
contiguous text it is looking for.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


FILENAME_RULES: tuple[tuple[str, str], ...] = (
    ("HANDOFF*.md", "forbidden_filename"),
    ("PROGRESS*.md", "forbidden_filename"),
    ("COORDINATION*.md", "forbidden_filename"),
    ("OPEN-ASKS*.md", "forbidden_filename"),
    ("BOARD*.md", "forbidden_filename"),
    ("PROJECT-INSTRUCTIONS*.md", "forbidden_filename"),
    ("*.apk", "forbidden_filename"),
    ("*.gguf", "forbidden_filename"),
    ("*.log", "forbidden_filename"),
    ("*.jsonl", "forbidden_filename"),
    ("*Edit conflict*", "forbidden_filename"),
    ("*Name clash*", "forbidden_filename"),
)

_WIN_USER_RE = re.compile(
    "[A-Za-z]:" + "[\\\\/]+" + "Users" + "[\\\\/]+" + r"[^\\/\r\n]+",
    re.IGNORECASE,
)
_UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")
_SESSION_RE = re.compile("/" + "sessions" + r"/\S+")
_SK_RE = re.compile("sk-" + r"[A-Za-z0-9]{16,}")
_SK_ANT_RE = re.compile("sk-" + "ant-" + r"[A-Za-z0-9_-]{16,}")
_SK_PROJ_RE = re.compile("sk-" + "proj-" + r"[A-Za-z0-9_-]{16,}")
_GHP_RE = re.compile("ghp_" + r"[A-Za-z0-9]{20,}")
_GITHUB_PAT_RE = re.compile("github" + "_pat_" + r"[A-Za-z0-9_]{20,}")
_XAI_RE = re.compile("xai-" + r"[A-Za-z0-9]{16,}")
_PRIVATE_KEY_RE = re.compile(
    "BEGIN " + "(?:(?:" + "RSA" + "|" + "OPENSSH" + "|" + "EC" + ") )?PRIVATE KEY"
)

_CONTENT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("windows_user_path", _WIN_USER_RE, "windows user path"),
    ("container_session_path", _SESSION_RE, "container session path"),
    ("secret_sk", _SK_RE, "api token pattern"),
    ("secret_sk_ant", _SK_ANT_RE, "api token pattern"),
    ("secret_sk_proj", _SK_PROJ_RE, "api token pattern"),
    ("secret_ghp", _GHP_RE, "api token pattern"),
    ("secret_github_pat", _GITHUB_PAT_RE, "api token pattern"),
    ("secret_xai", _XAI_RE, "api token pattern"),
    ("private_key", _PRIVATE_KEY_RE, "private key header"),
)


@dataclass(frozen=True, order=True)
class Finding:
    """One deterministic scrub finding."""

    relpath: str
    line: int
    rule_id: str
    summary: str

    def format(self) -> str:
        return f"{self.relpath}:{self.line}: {self.rule_id}: {self.summary}"


def compile_deny_terms(terms: list[str]) -> list[tuple[int, re.Pattern[str]]]:
    """Compile repeatable deny terms as case-insensitive regexes.

    A term that is not a valid regular expression is treated as a literal
    substring. Empty terms and terms that contain a newline are rejected so
    a finding line stays a single record. The returned index is 1-based and
    is what findings report; the term text is not kept for output.
    """
    compiled: list[tuple[int, re.Pattern[str]]] = []
    for index, term in enumerate(terms, start=1):
        if term == "" or "\n" in term or "\r" in term:
            raise ValueError("deny term must be a single non-empty line")
        try:
            pattern = re.compile(term, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
        compiled.append((index, pattern))
    return compiled


def _display(path: Path, root: Path) -> str:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return Path(os.path.relpath(resolved, root_resolved)).as_posix()


def _filename_findings(path: Path, root: Path) -> list[Finding]:
    name = path.name
    rel = path.relative_to(root).as_posix()
    findings: list[Finding] = []
    for pattern, rule_id in FILENAME_RULES:
        if fnmatch.fnmatchcase(name, pattern):
            findings.append(Finding(rel, 0, rule_id, f"matched {pattern}"))
    return findings


@dataclass(frozen=True)
class LoadedText:
    """Decoded lines, or a reason the payload cannot be scanned as text."""

    lines: list[str] | None = None
    blocked: str | None = None  # "unreadable" or "binary"


def _decode_bytes(data: bytes) -> str:
    """Decode UTF-8, or latin-1 when the bytes are not UTF-8."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _load_text(path: Path) -> LoadedText:
    """Read ``path`` as text.

    UTF-16 with a BOM is decoded even though the encoded bytes contain NULs.
    Other files that contain a NUL are binary. Non-UTF-8 files without a NUL
    (for example Windows-1252) are decoded as latin-1 and scanned. OSError on
    open or read is reported as unreadable rather than skipped.
    """
    try:
        with path.open("rb") as handle:
            prefix = handle.read(2)
            if prefix in _UTF16_BOMS:
                data = prefix + handle.read()
                try:
                    text = data.decode("utf-16")
                except UnicodeDecodeError:
                    if b"\x00" in data:
                        return LoadedText(blocked="binary")
                    text = _decode_bytes(data)
                return LoadedText(lines=text.splitlines())
            head = prefix + handle.read(8190)
            if b"\x00" in head:
                return LoadedText(blocked="binary")
            data = head + handle.read()
    except OSError:
        return LoadedText(blocked="unreadable")
    if not data:
        return LoadedText(lines=[])
    if b"\x00" in data:
        return LoadedText(blocked="binary")
    return LoadedText(lines=_decode_bytes(data).splitlines())


def _blocked_finding(relpath: str, blocked: str, *, report_binary: bool) -> Finding | None:
    if blocked == "unreadable":
        return Finding(relpath, 0, "unreadable_file", "unreadable file")
    if blocked == "binary" and report_binary:
        return Finding(relpath, 0, "binary_file", "binary file")
    return None


def _scan_lines(
    relpath: str,
    lines: list[str],
    deny_terms: list[tuple[int, re.Pattern[str]]],
) -> list[Finding]:
    findings: list[Finding] = []
    for line_no, line in enumerate(lines, start=1):
        for rule_id, pattern, summary in _CONTENT_RULES:
            if pattern.search(line):
                findings.append(Finding(relpath, line_no, rule_id, summary))
        for index, pattern in deny_terms:
            if pattern.search(line):
                findings.append(
                    Finding(relpath, line_no, "deny_term", f"denied term #{index} matched")
                )
    return findings


def _scan_path(
    path: Path,
    relpath: str,
    deny_terms: list[tuple[int, re.Pattern[str]]],
    *,
    report_binary: bool,
) -> list[Finding]:
    loaded = _load_text(path)
    if loaded.blocked:
        blocked = _blocked_finding(relpath, loaded.blocked, report_binary=report_binary)
        return [blocked] if blocked is not None else []
    return _scan_lines(relpath, loaded.lines or [], deny_terms)


def _scan_tree(root: Path, deny_terms: list[tuple[int, re.Pattern[str]]]) -> list[Finding]:
    findings: list[Finding] = []

    def _on_walk_error(err: OSError) -> None:
        raw = err.filename
        if not raw:
            return
        candidate = Path(raw)
        try:
            rel = candidate.relative_to(root).as_posix()
        except ValueError:
            rel = candidate.name or "unreadable"
        findings.append(Finding(rel, 0, "unreadable_file", "unreadable file"))

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        current = Path(dirpath)
        for dirname in dirnames:
            findings.extend(_filename_findings(current / dirname, root))
        for filename in sorted(filenames):
            if filename == ".git":
                continue
            path = current / filename
            findings.extend(_filename_findings(path, root))
            rel = path.relative_to(root).as_posix()
            findings.extend(_scan_path(path, rel, deny_terms, report_binary=False))
    return findings


def scan(
    root: Path,
    deny_terms: list[tuple[int, re.Pattern[str]]] | None = None,
    commit_msg_file: Path | None = None,
) -> list[Finding]:
    """Scan ``root`` and return findings in deterministic order."""
    terms = deny_terms or []
    root = root.resolve()
    findings = _scan_tree(root, terms)
    if commit_msg_file is not None:
        rel = _display(commit_msg_file, root)
        findings.extend(_scan_path(commit_msg_file, rel, terms, report_binary=True))
    return sorted(set(findings))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only public repository scrub checker.",
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=".",
        help="directory to scan (default: .)",
    )
    parser.add_argument(
        "--deny-term",
        action="append",
        default=[],
        metavar="TERM",
        help="case-insensitive substring or regex to reject (repeatable)",
    )
    parser.add_argument(
        "--commit-msg-file",
        metavar="PATH",
        help="also run content checks on a commit message file",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    root = Path(args.root)
    if not root.is_dir():
        print("not a directory: " + str(root), file=sys.stderr)
        return 2
    try:
        deny_terms = compile_deny_terms(list(args.deny_term))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    commit_msg: Path | None = None
    if args.commit_msg_file is not None:
        commit_msg = Path(args.commit_msg_file)
        if not commit_msg.is_file():
            print("commit message file not found: " + str(commit_msg), file=sys.stderr)
            return 2
    findings = scan(root, deny_terms, commit_msg)
    for finding in findings:
        print(finding.format())
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
