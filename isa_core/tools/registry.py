"""Tool registry with a per-platform policy.

Policy (config `tools`):
  python:  subprocess | inprocess | off
  shell:   true | false          (never available on Android)
  web:     true | false
  timeout_s, max_output

All file tools are confined to the workspace (path traversal blocked on every platform).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import web as webtools
from .sandbox import run_inprocess


@dataclass
class Tool:
    name: str
    fn: Callable[..., str]
    signature: str
    description: str


class ToolFailure(Exception):
    """Raised by a tool when it ran but failed (non-zero exit, timeout, exception in code)."""


@dataclass
class ToolResult:
    success: bool
    output: str
    duration_ms: int = 0


@dataclass
class ToolRegistry:
    workspace: Path
    policy: dict
    _tools: dict = field(default_factory=dict)

    def __post_init__(self):
        self.workspace = Path(self.workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout_s = float(self.policy.get("timeout_s", 30))
        self.max_output = int(self.policy.get("max_output", 8000))
        mode = self.policy.get("python", "subprocess")
        if mode != "off":
            self.register(Tool("run_python", self._run_python, '{"code": "<python source>"}',
                               "Run Python code; print() results you need to see."))
        if self.policy.get("shell", False):
            self.register(Tool("run_shell", self._run_shell, '{"command": "<shell command>"}',
                               "Run a shell command in the workspace."))
        self.register(Tool("read_file", self._read_file, '{"path": "<relative path>"}',
                           "Read a text file from the workspace."))
        self.register(Tool("write_file", self._write_file,
                           '{"path": "<relative path>", "content": "<text>"}',
                           "Write a text file in the workspace (overwrites)."))
        self.register(Tool("list_files", self._list_files, '{"path": "."}',
                           "List a workspace directory."))
        if self.policy.get("web", False):
            self.register(Tool("web_fetch", self._web_fetch, '{"url": "https://...", "max_chars": 8000}',
                               "Fetch a web page as text."))
            self.register(Tool("web_search", self._web_search, '{"query": "...", "max_results": 5}',
                               "Search the web (DuckDuckGo)."))

    # -- registry API -----------------------------------------------------
    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        """Rendered tool list appended to every system prompt (platform-specific)."""
        lines = ["Available tools (use exactly these names and input keys):"]
        for t in self._tools.values():
            lines.append(f"- {t.name}: {t.description} Input: {t.signature}")
        return "\n".join(lines)

    def with_workspace(self, workspace: Path) -> "ToolRegistry":
        """Same policy, different (isolated) workspace — used per eval task."""
        return ToolRegistry(workspace=workspace, policy=self.policy)

    def execute(self, name: str, inputs) -> ToolResult:
        t0 = time.monotonic()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"Unknown tool '{name}'. Available: {', '.join(self._tools)}")
        if not isinstance(inputs, dict):
            return ToolResult(False, "action_input must be a JSON object")
        try:
            out = tool.fn(**inputs)
            ok = True
        except ToolFailure as e:
            out, ok = str(e), False
        except TypeError as e:
            out, ok = f"Bad input for {name}: {e}. Expected {tool.signature}", False
        except Exception as e:
            out = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"
            ok = False
        out = str(out)
        if len(out) > self.max_output:
            out = out[:self.max_output] + "\n[output truncated]"
        return ToolResult(ok, out, int((time.monotonic() - t0) * 1000))

    # -- path guard -------------------------------------------------------
    def _resolve(self, path: str) -> Path:
        target = (self.workspace / str(path)).resolve()
        if not target.is_relative_to(self.workspace):
            raise PermissionError(f"Path outside workspace blocked: {path}")
        return target

    # -- tools ------------------------------------------------------------
    def _run_python(self, code: str) -> str:
        if self.policy.get("python") == "inprocess":
            out = run_inprocess(code, self.workspace, self.timeout_s, self.max_output)
            if "\n[ERROR] " in "\n" + out or "[TIMEOUT after" in out:
                raise ToolFailure(out)
            return out
        script = self.workspace / "_isa_exec.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = run_child(
                # -E -s: ignore PYTHON* env vars and the user site; unlike -I the script's folder
                # (the workspace) stays on sys.path, so modules the agent wrote can be imported.
                # v2.8.6 -X utf8: UTF-8 mode, so open() and print() use UTF-8 on every platform. On Windows
                # the default was cp1252: agent code could neither open() a UTF-8 file with Hebrew text nor
                # print() it (pilot 173: UnicodeDecodeError / UnicodeEncodeError on the Hebrew tasks). Linux
                # and Android already default to UTF-8, so only Windows behaviour changes.
                [sys.executable, "-X", "utf8", "-E", "-s", str(script)],
                timeout=self.timeout_s, cwd=str(self.workspace), env=_child_env(),
            )
        except subprocess.TimeoutExpired:
            raise ToolFailure(f"[TIMEOUT after {self.timeout_s:.0f}s]")
        finally:
            script.unlink(missing_ok=True)
        out = proc.stdout
        if proc.returncode != 0:
            raise ToolFailure((out + f"\n[exit {proc.returncode}]\n{proc.stderr}").strip())
        return out.strip() or "(no output)"

    def _run_shell(self, command: str) -> str:
        try:
            proc = run_child(command, shell=True, timeout=self.timeout_s, cwd=str(self.workspace),
                             env=_child_env())
        except subprocess.TimeoutExpired:
            raise ToolFailure(f"[TIMEOUT after {self.timeout_s:.0f}s]")
        out = proc.stdout
        if proc.returncode != 0:
            raise ToolFailure((out + f"\n[exit {proc.returncode}]\n{proc.stderr}").strip())
        return out.strip() or "(no output)"

    def _read_file(self, path: str) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def _write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return f"Wrote {len(str(content))} chars to {path}"

    def _list_files(self, path: str = ".") -> str:
        target = self._resolve(path)
        if not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {path}")
        entries = sorted(target.iterdir(), key=lambda p: p.name)
        return "\n".join(("[DIR] " if e.is_dir() else "") + e.name for e in entries) or "(empty)"

    def _web_fetch(self, url: str, max_chars: int = 8000) -> str:
        return webtools.web_fetch(url, max_chars=min(int(max_chars), self.max_output),
                                  timeout=self.timeout_s)

    def _web_search(self, query: str, max_results: int = 5) -> str:
        return webtools.web_search(query, max_results=min(int(max_results), 10),
                                   timeout=self.timeout_s)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill a child and everything it started (best effort)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:   # noqa: BLE001 - already gone / no permission: fall through to kill()
        pass
    try:
        proc.kill()
    except OSError:
        pass


def run_child(args, *, timeout: float, cwd: str, env: dict, shell: bool = False,
              grace_s: float = 5.0) -> subprocess.CompletedProcess:
    """v2.6.1: subprocess.run(capture_output=True, text=True, timeout=...) that cannot hang.

    subprocess.run kills only the direct child on timeout and then waits for its pipes to close; a
    grandchild that inherited them (10-26: agent code `os.system('run.sh')` on Windows) keeps them
    open forever, and iterate 005 hung for 4 h with no log line. Here stdin is DEVNULL (nothing can
    wait for keyboard input), the child gets its own process group / session, a timeout kills the
    whole tree, and if the pipes are still held after `grace_s` they are abandoned and the call returns.
    Raises subprocess.TimeoutExpired exactly like subprocess.run."""
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    proc = subprocess.Popen(args, shell=shell, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",   # v2.8.6: was the locale (cp1252)
                            cwd=cwd, env=env, **kw)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            proc.communicate(timeout=grace_s)
        except subprocess.TimeoutExpired:
            # pipes still held by a process outside the tree: abandon them. The reader threads stay
            # blocked (daemon, leaked); closing the files here could deadlock on their buffer lock.
            pass
        raise subprocess.TimeoutExpired(args, timeout)
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


def _child_env() -> dict:
    """Minimal environment for child processes (drops tokens/keys from the parent env)."""
    keep = ("PATH", "SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR",
            "HOME", "USERPROFILE", "LANG", "LC_ALL", "COMSPEC", "PATHEXT",
            # v2.6.1: without these a Windows child expands "%SystemDrive%" literally (10-26: a
            # "%SystemDrive%\\ProgramData\\..." folder appeared in an eval workspace)
            "SYSTEMDRIVE", "SystemDrive", "PROGRAMDATA", "ProgramData")
    return {k: v for k, v in os.environ.items() if k in keep}
