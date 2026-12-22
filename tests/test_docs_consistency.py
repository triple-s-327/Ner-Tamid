"""Offline documentation consistency checks for the public repository.

These tests read committed files only. They do not use the network, do not
start a model server, and do not assert exact lines in README.md or the
Android and ODROID platform guides.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRIBUTING = ROOT / "CONTRIBUTING.md"
INTEGRITY = ROOT / "isa_core" / "data" / "integrity.json"
PYPROJECT = ROOT / "pyproject.toml"
CHANGELOG = ROOT / "CHANGELOG.md"
PACKAGE_INIT = ROOT / "isa_core" / "__init__.py"

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_FENCE_RE = re.compile(r"^```")
_PATH_LIKE_RE = re.compile(
    r"^(?:\./)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_./-]*$"
    r"|^(?:\./)?[A-Za-z0-9_.-]+\.(?:md|py|toml|json|yaml|yml|txt|ps1|sh|kv)$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VERSION_RE = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)
_SKIP_PATHS = frozenset({".venv", "venv", ".venv/", "venv/"})
_LOCAL_PATH_MARKERS = (
    "/home/",
    "/Users/",
    "/agent/",
    "C:\\",
    "C:/",
)


def _read_bytes(path: Path) -> bytes:
    assert path.is_file(), f"missing file: {path.relative_to(ROOT).as_posix()}"
    return path.read_bytes()


def _read_text(path: Path) -> str:
    raw = _read_bytes(path)
    assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {path.name}"
    assert b"\r" not in raw, f"CR or CRLF line endings in {path.name}"
    return raw.decode("utf-8")


def _fence_balance(text: str) -> None:
    open_fence = False
    for line in text.splitlines():
        if _FENCE_RE.match(line.lstrip()):
            open_fence = not open_fence
    assert not open_fence, "CONTRIBUTING.md has an unclosed code fence"


def _is_external_target(target: str) -> bool:
    parsed = urlparse(target)
    return parsed.scheme in {"http", "https", "mailto"} or target.startswith("#")


def _normalize_repo_path(raw: str) -> str | None:
    target = unquote(raw.strip())
    if not target or target in _SKIP_PATHS:
        return None
    if _is_external_target(target):
        return None
    target = target.split("#", 1)[0].split("?", 1)[0]
    if target.startswith("./"):
        target = target[2:]
    if not target or target in _SKIP_PATHS:
        return None
    return target.rstrip("/") or None


def _resolve_repo_path(rel: str) -> Path:
    candidate = (ROOT / rel).resolve()
    try:
        candidate.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise AssertionError(f"path escapes the repository: {rel}") from exc
    return candidate


def _markdown_targets(text: str) -> list[str]:
    targets: list[str] = []
    for _label, raw in _MD_LINK_RE.findall(text):
        rel = _normalize_repo_path(raw)
        if rel is not None:
            targets.append(rel)
    return targets


def _looks_like_repo_path(token: str) -> bool:
    if token in _SKIP_PATHS or " " in token or token.startswith("-"):
        return False
    if _is_external_target(token):
        return False
    return bool(_PATH_LIKE_RE.match(token))


def _backtick_paths(text: str) -> list[str]:
    found: list[str] = []
    for token in _BACKTICK_RE.findall(text):
        rel = _normalize_repo_path(token)
        if rel is not None and _looks_like_repo_path(rel):
            found.append(rel)
    return found


def _command_lines(text: str) -> list[str]:
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE_RE.match(line.lstrip()):
            in_fence = not in_fence
            continue
        if in_fence:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                lines.append(stripped)
    for token in _BACKTICK_RE.findall(text):
        if token.startswith(("python ", "python3 ", "pip ", "pytest")):
            lines.append(token.strip())
    return lines


def _pyproject() -> dict:
    return tomllib.loads(_read_text(PYPROJECT))


def test_contributing_exists_and_is_well_formed():
    raw = _read_bytes(CONTRIBUTING)
    assert raw.strip(), "CONTRIBUTING.md is empty"
    text = _read_text(CONTRIBUTING)
    assert text.strip(), "CONTRIBUTING.md is empty"
    _fence_balance(text)
    lowered = text.lower()
    for marker in _LOCAL_PATH_MARKERS:
        assert marker not in text, f"CONTRIBUTING.md contains a local path marker: {marker}"
    assert "pytest" in lowered
    assert "integrity.json" in text
    assert "white-hat" in lowered
    assert "torah" in lowered
    assert "talmud" in lowered


def test_contributing_relative_links_resolve():
    text = _read_text(CONTRIBUTING)
    missing = []
    for rel in _markdown_targets(text):
        path = _resolve_repo_path(rel)
        if not path.exists():
            missing.append(rel)
    assert not missing, "CONTRIBUTING.md links to missing paths: " + ", ".join(missing)


def test_contributing_paths_and_commands_exist():
    text = _read_text(CONTRIBUTING)
    missing = []
    for rel in sorted(set(_markdown_targets(text) + _backtick_paths(text))):
        path = _resolve_repo_path(rel)
        if not path.exists():
            missing.append(rel)
    assert not missing, "CONTRIBUTING.md references missing paths: " + ", ".join(missing)

    project = _pyproject()
    extras = project.get("project", {}).get("optional-dependencies", {})
    commands = _command_lines(text)
    joined = "\n".join(commands)

    if "pytest" in joined or "python -m pytest" in text:
        dev = extras.get("dev", [])
        assert any(item.startswith("pytest") for item in dev), (
            "CONTRIBUTING.md documents pytest, but pyproject.toml has no pytest extra"
        )
        assert (ROOT / "tests").is_dir()

    if "python -m isa_core" in joined or "python -m isa_core" in text:
        assert (ROOT / "isa_core" / "__main__.py").is_file()
        assert (ROOT / "isa_core" / "cli.py").is_file()

    if "tools/scrub_check.py" in text:
        assert (ROOT / "tools" / "scrub_check.py").is_file()

    if 'pip install -e ".[dev,web]"' in text or "pip install -e '.[dev,web]'" in text:
        assert "dev" in extras and "web" in extras

    for line in commands:
        parts = line.split()
        if len(parts) >= 2 and parts[0] in {"python", "python3"} and parts[1].endswith(".py"):
            script = _normalize_repo_path(parts[1])
            assert script is not None
            assert _resolve_repo_path(script).is_file(), f"documented command script is missing: {script}"


def test_repo_metadata_consistency():
    project = _pyproject()["project"]
    version = project["version"]
    name = project["name"]
    assert name == "isa-core"
    assert version
    assert project.get("requires-python")

    init_text = _read_text(PACKAGE_INIT)
    match = _VERSION_RE.search(init_text)
    assert match, "isa_core/__init__.py does not declare __version__"
    assert match.group(1) == version, (
        f"isa_core.__version__ {match.group(1)!r} != pyproject.toml version {version!r}"
    )

    changelog = _read_text(CHANGELOG)
    heading = re.compile(rf"^## {re.escape(version)}(?:\s|$)", re.MULTILINE)
    assert heading.search(changelog), f"CHANGELOG.md has no release heading for {version}"

    readme = ROOT / "README.md"
    assert readme.is_file()
    assert _read_bytes(readme).strip()
    license_file = ROOT / "LICENSE"
    assert license_file.is_file()
    assert _read_bytes(license_file).strip()


@pytest.mark.skipif(not INTEGRITY.is_file(), reason="integrity.json is not present")
def test_integrity_manifest_is_valid_and_paths_exist():
    raw = _read_bytes(INTEGRITY)
    assert b"\r" not in raw
    payload = json.loads(raw.decode("utf-8"))
    assert isinstance(payload, dict)
    assert payload.get("algorithm") == "sha256"
    files = payload.get("files")
    assert isinstance(files, dict) and files, "integrity.json lists no files"

    missing = []
    bad_hashes = []
    pkg = ROOT / "isa_core"
    for rel, digest in files.items():
        assert isinstance(rel, str) and rel, "integrity.json has an empty path"
        assert not Path(rel).is_absolute(), f"integrity.json path is absolute: {rel}"
        target = (pkg / rel).resolve()
        try:
            target.relative_to(pkg.resolve())
        except ValueError:
            missing.append(rel)
            continue
        if not target.is_file():
            missing.append(rel)
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            bad_hashes.append(rel)
    assert not missing, "integrity.json lists missing paths: " + ", ".join(missing)
    assert not bad_hashes, "integrity.json has non-SHA-256 hashes: " + ", ".join(bad_hashes)
