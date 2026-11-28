"""Immutability guard for the evaluation machinery (instruction #9).

Protected set = eval suites, the fixed meta-optimizer prompt, and the code that
scores, gates and rolls back. Two checks:

1. Release manifest (data/integrity.json, produced by `python -m isa_core manifest`
   — a deliberate human step). Verified at loop start. A missing .py file is
   tolerated only when the matching compiled module ships instead (Android APKs
   strip sources), and is reported as "compiled-only".
2. Runtime snapshot: hashes taken at loop start are re-verified before every
   cycle. Any mismatch raises IntegrityError and the loop halts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import DATA_DIR

PKG_DIR = Path(__file__).resolve().parent
MANIFEST = DATA_DIR / "integrity.json"

PROTECTED = (
    "data/evals/train.yaml",
    "data/evals/holdout.yaml",
    "data/prompts/meta_optimizer.yaml",
    "evaluator.py",
    "loop.py",
    "meta.py",
    "integrity.py",
    "prompts.py",
)


class IntegrityError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compiled_present(rel: str) -> bool:
    p = PKG_DIR / rel
    if p.suffix != ".py":
        return False
    return p.with_suffix(".pyc").exists() or any(
        (p.parent / "__pycache__").glob(f"{p.stem}.*.pyc"))


def current_hashes() -> dict[str, str]:
    out = {}
    for rel in PROTECTED:
        p = PKG_DIR / rel
        out[rel] = _sha256(p) if p.exists() else "absent"
    return out


def write_manifest() -> Path:
    """Human-run release step: record the approved hashes."""
    hashes = current_hashes()
    missing = [k for k, v in hashes.items() if v == "absent"]
    if missing:
        raise IntegrityError(f"cannot write manifest; missing: {missing}")
    MANIFEST.write_text(json.dumps({"algorithm": "sha256", "files": hashes}, indent=2) + "\n",
                        encoding="utf-8")
    return MANIFEST


def verify_manifest() -> list[str]:
    """Compare files against the release manifest. Returns notes; raises on mismatch."""
    if not MANIFEST.exists():
        raise IntegrityError("data/integrity.json missing — run `python -m isa_core manifest`")
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    notes, bad = [], []
    actual = current_hashes()
    for rel, want in expected.items():
        got = actual.get(rel, "absent")
        if got == want:
            continue
        if got == "absent" and _compiled_present(rel):
            notes.append(f"{rel}: compiled-only (source stripped), not hash-checked")
            continue
        bad.append(f"{rel}: expected {want[:12]}…, got {got[:12]}")
    if set(PROTECTED) - set(expected):
        bad.append(f"manifest lacks entries: {sorted(set(PROTECTED) - set(expected))}")
    if bad:
        raise IntegrityError("Protected files changed:\n  " + "\n  ".join(bad))
    return notes


class RuntimeGuard:
    """Snapshot at start; verify before each cycle."""

    def __init__(self):
        self.baseline = current_hashes()

    def verify(self) -> None:
        now = current_hashes()
        changed = [k for k in self.baseline if now.get(k) != self.baseline[k]]
        if changed:
            raise IntegrityError(f"Protected files modified during run: {changed}")
