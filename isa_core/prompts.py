"""Versioned prompt store with an explicit *active* pointer.

Layout (per kind: "task" = agent system prompt, "meta" = refinement prompt):
    <state>/prompts/<kind>/v0001.yaml ...
    <state>/prompts/<kind>/index.json   {"active": 3, "versions": {"1": {...}, ...}}

New versions are saved as *candidates*. Only `promote()` moves the active pointer,
so a rejected candidate can never become live (rollback = pointer stays put).
Writes are atomic (temp file + os.replace).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from .config import DATA_DIR

KINDS = ("task", "meta")


def replace_with_retry(src: Path | str, dst: Path | str, attempts: int = 8) -> None:
    """os.replace, retried briefly: on Windows, antivirus/indexers can hold a file for a moment."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.05 * (i + 1))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        replace_with_retry(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class PromptStore:
    def __init__(self, prompts_root: Path, kind: str, keep: int = 30):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        self.dir = Path(prompts_root) / kind
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.keep = keep
        if not self.index_path.exists():
            self._seed()

    # -- index ------------------------------------------------------------
    def _load_index(self) -> dict:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, idx: dict) -> None:
        _atomic_write(self.index_path, json.dumps(idx, indent=2))

    def _seed(self) -> None:
        src = DATA_DIR / "prompts" / f"{self.kind}_v1.yaml"
        data = yaml.safe_load(src.read_text(encoding="utf-8"))
        data.update({"version": 1, "parent": None,
                     "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        _atomic_write(self._path(1), yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        self._save_index({"active": 1, "versions": {"1": {"status": "active", "score": None,
                                                          "parent": None}}})

    def _path(self, v: int) -> Path:
        return self.dir / f"v{v:04d}.yaml"

    # -- read -------------------------------------------------------------
    @property
    def active_version(self) -> int:
        return int(self._load_index()["active"])

    def load(self, version: Optional[int] = None) -> dict:
        v = version or self.active_version
        p = self._path(v)
        if not p.exists():
            raise FileNotFoundError(f"{self.kind} prompt v{v} not found")
        return yaml.safe_load(p.read_text(encoding="utf-8"))

    def history(self) -> list[dict]:
        idx = self._load_index()
        return [{"version": int(k), **meta} for k, meta in
                sorted(idx["versions"].items(), key=lambda kv: int(kv[0]))]

    # -- write ------------------------------------------------------------
    def save_candidate(self, fields: dict, parent: int, notes: str = "") -> int:
        idx = self._load_index()
        v = max(int(k) for k in idx["versions"]) + 1
        data = dict(fields)
        data.update({"version": v, "parent": parent, "notes": notes,
                     "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        _atomic_write(self._path(v), yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        idx["versions"][str(v)] = {"status": "candidate", "score": None, "parent": parent}
        self._save_index(idx)
        return v

    def set_score(self, v: int, score: float) -> None:
        idx = self._load_index()
        idx["versions"][str(v)]["score"] = round(float(score), 4)
        self._save_index(idx)

    def promote(self, v: int, score: Optional[float] = None) -> None:
        idx = self._load_index()
        old = str(idx["active"])
        if old in idx["versions"] and idx["versions"][old]["status"] == "active":
            idx["versions"][old]["status"] = "retired"
        idx["versions"][str(v)]["status"] = "active"
        if score is not None:
            idx["versions"][str(v)]["score"] = round(float(score), 4)
        idx["active"] = v
        self._save_index(idx)
        self._prune()

    def reject(self, v: int, reason: str) -> None:
        idx = self._load_index()
        idx["versions"][str(v)]["status"] = "rejected"
        idx["versions"][str(v)]["reason"] = reason[:300]
        self._save_index(idx)
        self._prune()

    # -- run history (v2.3 gate) --------------------------------------------
    def add_runs(self, v: int, suite: str, passes: dict, runs: int, code: str) -> dict:
        """Pool per-task pass counts of `runs` evaluations of version v on `suite`.
        History recorded under another code version is discarded (tools/agent may differ)."""
        idx = self._load_index()
        entry = idx["versions"][str(v)].setdefault("history", {})
        h = entry.get(suite)
        if not h or h.get("code") != code:
            h = {"code": code, "runs": 0, "passes": {}}
        h["runs"] += int(runs)
        for tid, k in passes.items():
            h["passes"][tid] = h["passes"].get(tid, 0) + int(k)
        entry[suite] = h
        self._save_index(idx)
        return h

    def run_history(self, v: int, suite: str, code: str) -> dict:
        h = self._load_index()["versions"].get(str(v), {}).get("history", {}).get(suite)
        if not h or h.get("code") != code:
            return {"code": code, "runs": 0, "passes": {}}
        return h

    def rollback_to(self, v: int) -> None:
        """Explicit rollback (e.g. meta-prompt auto-rollback). v must exist on disk."""
        if not self._path(v).exists():
            raise FileNotFoundError(f"cannot roll back: v{v} missing")
        idx = self._load_index()
        cur = str(idx["active"])
        idx["versions"][cur]["status"] = "rolled_back"
        idx["versions"][str(v)]["status"] = "active"
        idx["active"] = v
        self._save_index(idx)

    def _prune(self) -> None:
        """Delete oldest non-active YAML files beyond `keep` (index entries are kept)."""
        idx = self._load_index()
        files = sorted(self.dir.glob("v*.yaml"))
        protect = {self._path(int(idx["active"]))}
        # keep the parent chain of the active version for rollback
        parent = idx["versions"].get(str(idx["active"]), {}).get("parent")
        if parent:
            protect.add(self._path(int(parent)))
        excess = len(files) - self.keep
        for p in files:
            if excess <= 0:
                break
            if p not in protect:
                p.unlink(missing_ok=True)
                excess -= 1
