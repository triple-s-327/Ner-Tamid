"""In-process Python runner for platforms without subprocess (GrapheneOS APK).

Honest scope: this is a *guard rail*, not a security boundary. CPython cannot be
reliably sandboxed in-process; a determined payload can escape via object
introspection. The real boundary on Android is the OS app sandbox (app-private
storage, no shell). What this module does guarantee:
  - only allow-listed, side-effect-light modules can be imported (no os, sys,
    subprocess, socket, pathlib, importlib, ctypes ...);
  - `open` is confined to the workspace directory;
  - print() output is captured (sys is not importable) and size-limited;
  - a wall-clock timeout is reported (the worker thread cannot be force-killed).
"""

from __future__ import annotations

import builtins
import io
import threading
from pathlib import Path

ALLOWED_MODULES = frozenset({
    "math", "cmath", "json", "re", "datetime", "collections", "itertools",
    "functools", "string", "random", "statistics", "fractions", "decimal",
    "typing", "dataclasses", "heapq", "bisect", "textwrap", "operator",
    "copy", "enum", "time", "hashlib", "base64", "unicodedata",
})

_BLOCKED_BUILTINS = {"exec", "eval", "compile", "exit", "quit", "input",
                     "breakpoint", "help", "__import__", "open", "globals",
                     "locals", "vars", "memoryview"}


def _make_open(workspace: Path):
    root = workspace.resolve()

    def _open(file, mode="r", *args, **kwargs):
        target = (root / str(file)).resolve()
        if not target.is_relative_to(root):
            raise PermissionError(f"Path outside workspace: {file}")
        if any(c in mode for c in "wax+"):
            target.parent.mkdir(parents=True, exist_ok=True)
        return builtins.open(target, mode, *args, **kwargs)

    return _open


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are not allowed in the sandbox")
    if name not in ALLOWED_MODULES:
        raise ImportError(f"Module '{name}' is not allowed in the sandbox")
    return builtins.__import__(name, globals, locals, fromlist, level)


def run_inprocess(code: str, workspace: Path, timeout_s: float = 30.0,
                  max_output: int = 8000) -> str:
    safe = {k: getattr(builtins, k) for k in dir(builtins)
            if not k.startswith("_") and k not in _BLOCKED_BUILTINS}
    safe["__import__"] = _safe_import
    safe["open"] = _make_open(workspace)
    safe["__build_class__"] = builtins.__build_class__  # needed for `class` statements
    out = io.StringIO()

    # A private print() instead of redirecting sys.stdout: redirection is process-wide
    # and would leak if a timed-out worker thread never finishes.
    def _print(*args, sep=" ", end="\n", file=None, flush=False):
        out.write(sep.join(str(a) for a in args) + end)

    safe["print"] = _print
    namespace = {"__builtins__": safe, "__name__": "__sandbox__"}
    state = {"error": None}

    def _worker():
        try:
            exec(compile(code, "<isa-sandbox>", "exec"), namespace)
        except BaseException as e:  # report everything, including SystemExit
            state["error"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout_s)
    result = out.getvalue()
    if t.is_alive():
        result += f"\n[TIMEOUT after {timeout_s:.0f}s; worker abandoned]"
    if state["error"]:
        result += f"\n[ERROR] {state['error']}"
    result = result.strip() or "(no output)"
    return result if len(result) <= max_output else result[:max_output] + "\n[output truncated]"
