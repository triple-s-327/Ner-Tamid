"""Structured JSONL session logging + ZIP export."""

from __future__ import annotations

import json
import platform as _platform
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ISALogger:
    LEVELS = {"DEBUG": 10, "INFO": 20, "METRIC": 25, "WARN": 30, "ERROR": 40}

    def __init__(self, log_dir: Path, platform: str = "", min_level: str = "DEBUG",
                 echo=None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = uuid.uuid4().hex[:12]
        self.path = self.log_dir / f"session_{self.session_id}.jsonl"
        self._min = self.LEVELS.get(min_level.upper(), 10)
        self._lock = threading.Lock()
        self._echo = echo  # optional callable(str) for console/UI mirroring
        self._write({"event": "session_start", "platform": platform,
                     "python": _platform.python_version(), "host": _platform.node()})

    # -- core -------------------------------------------------------------
    def _write(self, entry: dict) -> None:
        entry = {"ts": _now(), "session": self.session_id, **entry}
        line = json.dumps(entry, default=str, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log(self, level: str, event: str, **data) -> None:
        if self.LEVELS.get(level, 0) < self._min:
            return
        self._write({"level": level, "event": event, **data})
        if self._echo and level in ("INFO", "METRIC", "WARN", "ERROR"):
            brief = ", ".join(f"{k}={v}" for k, v in data.items()
                              if isinstance(v, (int, float, str)) and len(str(v)) < 80)
            self._echo(f"[{event}] {brief}")

    def info(self, event: str, **d): self.log("INFO", event, **d)
    def warn(self, event: str, **d): self.log("WARN", event, **d)
    def error(self, event: str, **d): self.log("ERROR", event, **d)
    def debug(self, event: str, **d): self.log("DEBUG", event, **d)
    def metric(self, event: str, **d): self.log("METRIC", event, **d)

    def close(self) -> None:
        self._write({"event": "session_end"})

    # -- export -----------------------------------------------------------
    def list_sessions(self) -> list[dict]:
        rows = []
        for p in sorted(self.log_dir.glob("session_*.jsonl")):
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            first, last = {}, {}
            try:
                first = json.loads(lines[0]) if lines else {}
                last = json.loads(lines[-1]) if lines else {}
            except json.JSONDecodeError:
                pass
            rows.append({"session": first.get("session", p.stem[8:]),
                         "started": first.get("ts", "?"),
                         "ended": last.get("ts", "?") if last.get("event") == "session_end" else "open",
                         "entries": len(lines), "kb": round(p.stat().st_size / 1024, 1)})
        return rows

    def export_zip(self, out_path: Path, state_root: Optional[Path] = None) -> Path:
        """Bundle all session logs, prompt versions and status into one ZIP."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.log_dir.glob("*.jsonl")):
                zf.write(p, f"logs/{p.name}")
            if state_root:
                for p in sorted((state_root / "prompts").rglob("*")):
                    if p.is_file():
                        zf.write(p, f"prompts/{p.relative_to(state_root / 'prompts').as_posix()}")
                status = state_root / "status.json"
                if status.exists():
                    zf.write(status, "status.json")
            zf.writestr("manifest.json", json.dumps({
                "exported_at": _now(), "sessions": len(list(self.log_dir.glob("session_*.jsonl"))),
            }, indent=2))
        return out_path
