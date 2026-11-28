"""Configuration: packaged base.yaml + platform overlay + optional user file."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import yaml

DATA_DIR = Path(__file__).resolve().parent / "data"
PLATFORMS = ("windows-testbed", "windows-p4200", "android", "odroid-m1s", "odroid-m2", "linux")


def deep_merge(base: dict, overlay: dict) -> dict:
    """Return base with overlay merged in (dicts recurse, everything else replaces)."""
    out = copy.deepcopy(base)
    for key, value in (overlay or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_config(platform: str, user_file: Optional[str] = None,
                state_dir: Optional[str] = None) -> dict:
    """Build the effective config for a platform.

    Order: data/config/base.yaml < data/config/<platform>.yaml < user_file.
    `state_dir` (if given) overrides paths.state_dir.
    """
    if platform not in PLATFORMS:
        raise ValueError(f"Unknown platform '{platform}'. Choose from: {', '.join(PLATFORMS)}")
    cfg = _read_yaml(DATA_DIR / "config" / "base.yaml")
    cfg = deep_merge(cfg, _read_yaml(DATA_DIR / "config" / f"{platform}.yaml"))
    if user_file:
        cfg = deep_merge(cfg, _read_yaml(Path(user_file)))
    if state_dir:
        cfg["paths"]["state_dir"] = state_dir
    cfg["platform"] = platform
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    required = {
        "backend": ["type"],
        "agent": ["max_steps"],
        "tools": ["python"],
        "evaluator": ["judge_weight"],
        "promotion": ["min_delta", "max_task_regressions"],
        "loop": ["patience", "target_score"],
        "phase2": ["enabled", "unlock_after_clean_cycles"],
        "paths": ["state_dir"],
    }
    for section, keys in required.items():
        if section not in cfg:
            raise ValueError(f"config: missing section '{section}'")
        for k in keys:
            if k not in cfg[section]:
                raise ValueError(f"config: missing '{section}.{k}'")
    if cfg["tools"]["python"] not in ("subprocess", "inprocess", "off"):
        raise ValueError("config: tools.python must be subprocess | inprocess | off")
    md = cfg["promotion"]["min_delta"]
    if not (md == "auto" or isinstance(md, (int, float))):
        raise ValueError("config: promotion.min_delta must be a number or 'auto'")
    if int(cfg["promotion"].get("repeats", 1)) < 1:
        raise ValueError("config: promotion.repeats must be >= 1")
    if not 0.0 <= float(cfg["evaluator"]["judge_weight"]) <= 1.0:
        raise ValueError("config: evaluator.judge_weight must be within [0, 1]")


def state_paths(cfg: dict) -> dict[str, Path]:
    """Resolve and create the runtime state directories."""
    root = Path(cfg["paths"]["state_dir"]).expanduser().resolve()
    exports = cfg["paths"].get("exports_dir") or (root / "exports")
    paths = {
        "root": root,
        "prompts": root / "prompts",
        "logs": root / "logs",
        "workspace": root / "workspace",
        "exports": Path(exports).expanduser().resolve(),
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    """cfg lookup by 'a.b.c'."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
