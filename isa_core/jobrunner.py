"""In-process job runner (v2.4) for devices without PowerShell (Android APK; usable on Linux/ODroid).

Same contract as platforms/windows/isa-runner.ps1 1.6.1, so check-ins read every device the same way:
  <root>/queue/*.job      JSON {"id", "cmd", "args": []} (write .tmp, then rename)
  <root>/running/, done/<id>.json + done/<id>.log, heartbeat.json, digest.json, auto-state.json
  controls in <root>: HOLD (start nothing new), CANCEL (stop the current iterate after its cycle),
                      STOP (exit after the current job), AUTO (JSON {"n": 1..30, "max_runs": 1..100})
Differences from the Windows runner (documented, deliberate):
  - Jobs run in this process (GrapheneOS: no subprocess Python). CANCEL is cooperative: an iterate stops
    after its current cycle; other commands finish.
  - A power policy (isa_core.power) gates every job: in "pause" nothing starts and an iterate stops after
    its current cycle; a change of power mode also ends an iterate after its cycle so the next job starts
    with the matching inference profile (`on_profile` callback).
  - Three interrupted jobs in a row (process killed) pause autopilot.
  - v2.5.2: an interrupted drill is re-queued (up to MAX_RESUMES times per id); its baseline top-up runs
    are pooled as they finish, so each attempt continues where the last one stopped.
  - v2.5.4: an interrupted iterate is re-queued the same way (the loop records candidate runs one by one
    and resumes the candidate under evaluation), and a re-queued job does not count towards the
    three-strike autopilot pause; `interrupt_note` (e.g. the Android exit reason) goes into the event.
The allow-list is the Windows one; manifest, adopt-seed, --config and --state stay human-only.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .power import FULL, PAUSE, Decision, PowerPolicy, PowerSnapshot

RUNNER_VERSION = "py-1.3.1"
RESUME_CMDS = ("drill", "iterate")   # re-queued after an interruption (their runs are recorded as they finish)
MAX_RESUMES = 4                      # per drill id; then it stays interrupted
MAX_RESUMES_BY_CMD = {"iterate": 12}  # v2.5.4: an iterate of n cycles spans many phone kills (~2 h each)
DRILL_STOPPED_RC = 3          # = cli.DRILL_STOPPED_RC (drill stopped between runs on a power change)
SUMMARY_RE = re.compile(r"^\[(cycle \d+|meta|loop|halt|drill)\]|^clean cycles:|^Answer: |^steps=")
EVENT_RE = re.compile(r"^\[cycle \d+\] promoted:|^\[meta\] PROMOTED|rolled back|^\[halt\]|^\[drill\] result: FAIL")
RUN_TEXT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ,.':;?=()_+*/-]{0,299}$")
ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
NO_ARG_CMDS = ("health", "status", "logs", "drill", "export", "adopt-clean")


def rss_mb() -> Optional[int]:
    """Resident memory of this process in MB (Linux/Android /proc), else None."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def job_args(job: dict) -> list:
    a = job.get("args")
    if a is None:
        return []
    if not isinstance(a, list):
        return [str(a)]
    return [str(x) for x in a if x is not None]


def validate_job(job: dict) -> str:
    """'' if the job is allowed, else why it is rejected (port of Test-Job, isa-runner.ps1 1.8.0)."""
    if not isinstance(job, dict):
        return "job is not an object"
    jid = str(job.get("id") or "")
    if not ID_RE.match(jid):
        return "bad id"
    if not isinstance(job.get("args", []), (list, type(None))):
        return "args must be a list"
    cmd, a = str(job.get("cmd") or ""), job_args(job)
    if cmd in NO_ARG_CMDS:
        return "" if not a else f"{cmd} takes no arguments"
    if cmd == "eval":   # 1.8.0: [--suite train|holdout] [-n 1..10] [--probe NAME] (2.6.2), any order
        rest, ok = list(a), True
        suite = n = probe = None
        while rest and ok:
            if len(rest) >= 2 and rest[0] == "--suite" and rest[1] in ("train", "holdout") and suite is None:
                suite, rest = rest[1], rest[2:]
            elif len(rest) >= 2 and rest[0] == "--probe" and re.match(r"^[A-Za-z0-9_-]{1,40}$", rest[1]) \
                    and probe is None:
                probe, rest = rest[1], rest[2:]
            elif len(rest) >= 2 and rest[0] == "-n" and re.match(r"^\d{1,2}$", rest[1]) \
                    and 1 <= int(rest[1]) <= 10 and n is None:
                n, rest = rest[1], rest[2:]
            else:
                ok = False
        if ok:
            return ""
        return "eval accepts only --suite train|holdout, -n 1..10 and --probe NAME"
    if cmd == "history":
        if not a or (len(a) == 2 and a[0] == "--kind" and a[1] in ("task", "meta")):
            return ""
        return "history accepts only --kind task|meta"
    if cmd == "reset-status":
        if not a or (len(a) == 2 and a[0] == "--reason" and re.match(r"^[A-Za-z0-9._-]{1,60}$", a[1])):
            return ""
        return "reset-status accepts only --reason WORD (letters, digits, . _ -)"
    if cmd == "run":
        if (len(a) == 1 or (len(a) == 2 and a[1] == "-v")) and RUN_TEXT_RE.match(a[0]):
            return ""
        return "run accepts one task string (1..300 chars) and optional -v"
    if cmd == "seed-candidate":   # 2.6.3 / runner 1.9.2: --probe NAME (human seed, gated by the next iterate)
        if len(a) == 2 and a[0] == "--probe" and re.match(r"^[A-Za-z0-9_-]{1,40}$", a[1]):
            return ""
        return "seed-candidate requires --probe NAME"
    if cmd == "rollback-to":
        if len(a) == 1 and re.match(r"^\d{1,5}$", a[0]):
            return ""
        return "rollback-to requires one version number"
    if cmd in ("iterate", "bench"):
        hi = 30 if cmd == "iterate" else 10
        if len(a) == 2 and a[0] == "-n" and re.match(r"^\d{1,2}$", a[1]) and 1 <= int(a[1]) <= hi:
            return ""
        return f"{cmd} requires -n 1..{hi}"
    return f"command '{cmd}' is not allowed for the runner"


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


# Executor: (job, log_path, should_stop) -> (rc, note). The default runs isa_core.cli in this process.
Executor = Callable[[dict, Path, Callable[[], bool]], "tuple[int, str]"]


def cli_executor(base_argv: list) -> Executor:
    """Run `isa <base_argv> <cmd> <args>` in-process, output to the job log."""
    def run(job: dict, log_path: Path, should_stop) -> tuple:
        from . import cli
        argv = list(base_argv) + [str(job["cmd"])] + job_args(job)
        cli.STOP_HOOK = should_stop
        with open(log_path, "w", encoding="utf-8", buffering=1) as fh, \
                contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            try:
                rc = cli.main(argv)
            except SystemExit as e:          # argparse errors
                rc = e.code if isinstance(e.code, int) else 2
            except Exception as e:           # a crash is a job result, not a runner crash
                import traceback
                traceback.print_exc()
                rc, _ = -3, e
            finally:
                cli.STOP_HOOK = None
        return int(rc or 0), ""
    return run


class JobRunner:
    def __init__(self, root: Path, execute: Executor, *, policy: Optional[PowerPolicy] = None,
                 power_probe: Optional[Callable[[], Optional[PowerSnapshot]]] = None,
                 on_profile: Optional[Callable[[Decision], None]] = None,
                 on_pause: Optional[Callable[[Decision], None]] = None,
                 poll_s: float = 20.0, heartbeat_s: float = 30.0, host: str = "android",
                 interrupt_note: str = "", on_heartbeat: Optional[Callable[[dict], Optional[dict]]] = None):
        self.root = Path(root)
        self.interrupt_note = str(interrupt_note or "")[:200]   # v2.5.4: why the last process died, if known
        self.queue, self.running, self.done = self.root / "queue", self.root / "running", self.root / "done"
        for d in (self.root, self.queue, self.running, self.done):
            d.mkdir(parents=True, exist_ok=True)
        self.execute = execute
        self.policy = policy or PowerPolicy()
        self.power_probe = power_probe or (lambda: None)
        self.on_profile = on_profile      # called before every job; must be idempotent (ensure server/profile)
        self.on_pause = on_pause          # called once when the policy enters "pause" (free RAM / battery)
        self.on_heartbeat = on_heartbeat  # v2.5.6: called with each heartbeat; a returned dict is merged in
        self._paused = False
        self.poll_s, self.heartbeat_s, self.host = poll_s, heartbeat_s, host
        self.decision: Decision = self.policy.decide(None)
        self._lock = threading.Lock()
        self._stopped = False
        self.started = now_utc()
        self.recover_interrupted()

    # -- files ------------------------------------------------------------
    def control(self, name: str) -> Path:
        return self.root / name

    def heartbeat(self, state: str, job_id: str = "") -> None:
        try:
            hb = {"runner_version": RUNNER_VERSION, "pid": os.getpid(), "state": state, "job": job_id,
                  "at": now_utc(), "host": self.host, "power": self.decision.as_dict(),
                  "runner_started": self.started}
            rss = rss_mb()
            if rss is not None:
                hb["rss_mb"] = rss          # v2.5.2: diagnose the ~2.4 h process kills (memory growth?)
            if self.on_heartbeat:
                try:
                    extra = self.on_heartbeat(dict(hb))
                    if isinstance(extra, dict):
                        hb.update(extra)
                except Exception:           # telemetry must never stop the runner
                    pass
            write_json(self.root / "heartbeat.json", hb)
        except OSError:
            pass

    def complete(self, jid: str, job: dict, rc: int, started: str, note: str) -> None:
        write_json(self.done / f"{jid}.json", {
            "id": jid, "cmd": str(job.get("cmd", "?")), "args": job_args(job), "rc": rc, "started": started,
            "ended": now_utc(), "note": note, "log": f"{jid}.log", "runner_version": RUNNER_VERSION})

    def get_auto(self) -> Optional[dict]:
        f = self.control("AUTO")
        if not f.exists():
            return None
        n, mx = 10, 24
        j = read_json(f, {}) or {}
        if isinstance(j, dict):
            if re.match(r"^\d{1,2}$", str(j.get("n", ""))) and 1 <= int(j["n"]) <= 30:
                n = int(j["n"])
            if re.match(r"^\d{1,3}$", str(j.get("max_runs", ""))) and 1 <= int(j["max_runs"]) <= 100:
                mx = int(j["max_runs"])
        stamp = f"t{f.stat().st_mtime_ns}"
        st = read_json(self.root / "auto-state.json", {}) or {}
        runs = int(st.get("runs", 0)) if st.get("auto_stamp") == stamp else 0
        return {"n": n, "max": mx, "runs": runs, "stamp": stamp}

    def add_auto_jobs(self, auto: dict) -> None:
        t = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{auto['runs'] + 1:03d}"
        for jid, cmd, args in ((f"{t}-a-iterate", "iterate", ["-n", str(auto["n"])]),
                               (f"{t}-b-export", "export", [])):
            write_json(self.queue / f"{jid}.job", {"id": jid, "cmd": cmd, "args": args, "auto": True})
        write_json(self.root / "auto-state.json", {"auto_stamp": auto["stamp"], "runs": auto["runs"] + 1,
                                                   "max_runs": auto["max"], "updated": now_utc()})

    def pause_auto(self) -> bool:
        f = self.control("AUTO")
        if f.exists():
            os.replace(f, self.control("AUTO.paused"))
            return True
        return False

    def update_digest(self, jid: str, job: dict, rc: int, note: str, log: Optional[Path],
                      extra_events: Optional[list] = None) -> None:
        d = read_json(self.root / "digest.json", {}) or {}
        jobs, events = list(d.get("jobs") or []), list(d.get("events") or [])
        lines = []
        if log and log.exists():
            lines = [ln.rstrip("\n") for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()
                     if SUMMARY_RE.search(ln)]
        for ln in lines:
            if EVENT_RE.search(ln):
                events.append({"at": now_utc(), "job": jid, "text": ln[:300]})
        failed = (rc != 0 or bool(note)) and not (job.get("cmd") == "run" and rc == 1 and not note)
        if failed:
            events.append({"at": now_utc(), "job": jid, "text": f"job error: rc={rc} {note}".strip()})
            if self.pause_auto():
                events.append({"at": now_utc(), "job": jid, "text": "autopilot paused (AUTO -> AUTO.paused)"})
        events += extra_events or []
        jobs.append({"id": jid, "cmd": str(job.get("cmd", "?")), "args": " ".join(job_args(job)), "rc": rc,
                     "note": note, "ended": now_utc(), "lines": [ln[:240] for ln in lines[-14:]]})
        self.write_digest(jobs[-10:], events[-30:])

    def write_digest(self, jobs=None, events=None) -> None:
        d = read_json(self.root / "digest.json", {}) or {}
        a = self.get_auto()
        auto_txt = (f"on ({a['runs']}/{a['max']} runs, n={a['n']})" if a else
                    "paused" if self.control("AUTO.paused").exists() else "off")
        write_json(self.root / "digest.json", {
            "updated": now_utc(), "runner_version": RUNNER_VERSION, "autopilot": auto_txt,
            "power": self.decision.as_dict(),
            "jobs": d.get("jobs", []) if jobs is None else jobs,
            "events": d.get("events", []) if events is None else events})

    def recover_interrupted(self) -> None:
        for f in sorted(self.running.glob("*.job")):
            job = read_json(f, {"cmd": "?", "args": []}) or {"cmd": "?", "args": []}
            jid = f.stem
            self.complete(jid, job, -1, "", "interrupted (runner restarted)")
            st = read_json(self.root / "auto-state.json", {}) or {}
            why = f" [{self.interrupt_note}]" if self.interrupt_note else ""
            ev = [{"at": now_utc(), "job": jid, "text": "job interrupted (process killed or device restarted)" + why}]
            resumes = st.get("resumes") or {}
            n = int(resumes.get(jid, 0))
            cmd = str(job.get("cmd"))
            limit = MAX_RESUMES_BY_CMD.get(cmd, MAX_RESUMES)
            if cmd in RESUME_CMDS and n < limit and not (self.queue / f.name).exists():
                st["resumes"] = {jid: n + 1}          # only the latest resumed job id is tracked
                write_json(self.queue / f.name, {"id": jid, "cmd": cmd, "args": job_args(job)})
                ev.append({"at": now_utc(), "job": jid, "text": f"re-queued to resume ({n + 1}/{limit})"})
            else:
                # v2.5.4: only an interruption that is NOT resumed counts towards the autopilot pause
                streak = int(st.get("interrupted_streak", 0)) + 1
                st["interrupted_streak"] = streak
                if streak >= 3 and self.pause_auto():
                    ev.append({"at": now_utc(), "job": jid, "text": "autopilot paused: 3 interrupted jobs in a row"})
            write_json(self.root / "auto-state.json", st)
            # interrupted is not a job error by itself (rc/note handled here, not in update_digest)
            d = read_json(self.root / "digest.json", {}) or {}
            self.write_digest(d.get("jobs", []), (d.get("events", []) + ev)[-30:])
            f.unlink()

    # -- power ------------------------------------------------------------
    def refresh_power(self) -> Decision:
        try:
            snap = self.power_probe()
        except Exception:                    # a broken probe must not stop the runner: treat as no data
            snap = None
        self.decision = self.policy.decide(snap)
        return self.decision

    def _apply_profile(self) -> None:
        if self.on_profile:
            self.on_profile(self.decision)

    # -- main step ----------------------------------------------------------
    def tick(self) -> str:
        """One scheduling step. Returns what happened (for tests and the UI)."""
        if self.control("STOP").exists():
            self.control("STOP").unlink()
            self.heartbeat("stopped")
            self._stopped = True
            return "stopped"
        if self.control("HOLD").exists():
            self.heartbeat("hold")
            return "hold"
        dec = self.refresh_power()
        if dec.mode == PAUSE:
            if not self._paused and self.on_pause:
                try:
                    self.on_pause(dec)
                except Exception:
                    pass
            self._paused = True
            self.heartbeat(f"paused: {dec.reason}")
            return "paused"
        self._paused = False
        nxt = sorted(self.queue.glob("*.job"))
        if not nxt:
            auto = self.get_auto()
            if auto and auto["runs"] < auto["max"]:
                self.add_auto_jobs(auto)
                return "auto"
            self.heartbeat("idle")
            return "idle"
        return self.run_file(nxt[0])

    def run_file(self, path: Path) -> str:
        jid, started = path.stem, now_utc()
        job = read_json(path)
        if not isinstance(job, dict):
            self.complete(jid, {"cmd": "?"}, -2, started, "unreadable job file")
            path.unlink(missing_ok=True)
            return "rejected"
        job["id"] = jid
        why = validate_job(job)
        if why:
            self.complete(jid, job, -2, started, f"rejected: {why}")
            self.update_digest(jid, job, -2, f"rejected: {why}", None)
            path.unlink(missing_ok=True)
            return "rejected"
        run_file = self.running / path.name
        os.replace(path, run_file)
        start_mode = self.decision.mode
        try:
            self._apply_profile()
        except Exception as e:              # inference server could not start with this profile
            note = f"profile failed: {type(e).__name__}: {e}"[:200]
            self.complete(jid, job, -3, started, note)
            self.update_digest(jid, job, -3, note, None)
            run_file.unlink(missing_ok=True)
            return "error"
        log = self.done / f"{jid}.log"
        stop_reason: list = []

        def should_stop() -> bool:
            if self.control("CANCEL").exists():
                self.control("CANCEL").unlink(missing_ok=True)
                stop_reason.append("cancelled")
            elif self.refresh_power().mode != start_mode:
                stop_reason.append(f"power: {self.decision.mode} ({self.decision.reason})")
            return bool(stop_reason)

        beat = threading.Event()

        def beater():
            while not beat.wait(self.heartbeat_s):
                self.heartbeat("running", jid)
        self.heartbeat("running", jid)
        th = threading.Thread(target=beater, daemon=True)
        th.start()
        try:
            rc, note = self.execute(job, log, should_stop)
        except Exception as e:
            rc, note = -3, f"failed: {type(e).__name__}: {e}"[:200]
        finally:
            beat.set()
        # A power-mode stop is a clean early end (the engine stopped between cycles), not an error.
        extra = []
        if stop_reason and stop_reason[0] != "cancelled":
            extra.append({"at": now_utc(), "job": jid, "text": f"stopped after cycle: {stop_reason[0]}"})
        elif stop_reason:
            note = note or "cancelled"
        st = read_json(self.root / "auto-state.json", {}) or {}
        if st.get("interrupted_streak"):
            st["interrupted_streak"] = 0
            write_json(self.root / "auto-state.json", st)
        if (str(job.get("cmd")) in RESUME_CMDS and rc == DRILL_STOPPED_RC and stop_reason
                and stop_reason[0] != "cancelled"):
            # v2.5.3: a drill stopped by a power change (e.g. unplugged) waits in the queue for the next
            # charging window; its finished runs are already pooled. Not a job error.
            write_json(self.queue / path.name, {"id": jid, "cmd": job.get("cmd"), "args": job_args(job)})
            extra = [{"at": now_utc(), "job": jid, "text": f"drill paused ({stop_reason[0]}); re-queued"}]
            self.write_digest(None, ((read_json(self.root / "digest.json", {}) or {}).get("events", []) + extra)[-30:])
            run_file.unlink(missing_ok=True)
            self.heartbeat("idle")
            return "requeued"
        self.complete(jid, job, rc, started, note)
        self.update_digest(jid, job, rc, note, log, extra)
        run_file.unlink(missing_ok=True)
        self.heartbeat("idle")
        return "ran"

    def loop(self, stop_event: Optional[threading.Event] = None) -> None:
        stop_event = stop_event or threading.Event()
        while not stop_event.is_set() and not self._stopped:
            try:
                what = self.tick()
            except Exception as e:           # keep running; record the error like the Windows runner
                what = "error"
                try:
                    with open(self.root / "runner-errors.log", "a", encoding="utf-8") as fh:
                        fh.write(f"{now_utc()} {type(e).__name__}: {e}\n")
                except OSError:
                    pass
            if what in ("idle", "hold", "paused", "error"):
                stop_event.wait(self.poll_s)


__all__ = ["JobRunner", "validate_job", "cli_executor", "RUNNER_VERSION", "FULL"]
