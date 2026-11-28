"""LAN link (v2.4): a device runner's status and queue over home Wi-Fi, HMAC-signed both ways. Stdlib only.

Device side (Android APK service):  LinkServer(runner_dir, exports_dir, code).start()
PC side (Windows runner spawns it): python -m isa_core.link mirror --dir <AI4AI>\\android --loop 300

Security (instruction #7: defensive only, the owner's own devices):
  - Pairing code: 60 random bits shown in the app (XXXX-XXXX-XXXX); HMAC-SHA256 key on both ends.
  - Every request is signed over method, path, timestamp and body hash; +-300 s window; replays rejected.
    Every response is signed too, so a spoofed device cannot feed false status into check-ins.
  - Only private / loopback source addresses are served; 10 bad signatures in 60 s blocks an address 5 min.
  - Writes are limited to the runner's allow-listed job queue (isa_core.jobrunner.validate_job) and the
    HOLD / CANCEL / STOP / AUTO controls. No file uploads, no other commands.
  - Plain HTTP on the LAN: contents are readable by anyone on that network (status, logs, exports); the
    code itself never crosses the wire.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from .jobrunner import ID_RE, read_json, validate_job, write_json

PORT = 8765
WINDOW_S = 300
LINK_VERSION = 2                  # v2.5.4: 2 = per-request nonce in the signature (v1 clients still accepted)
EXPORT_RE = re.compile(r"^isa_export_\d{8}_\d{6}\.zip$")
CONTROL_NAMES = ("HOLD", "CANCEL", "STOP", "AUTO")


# -- pairing code / signatures -------------------------------------------------------
def new_code() -> str:
    raw = base64.b32encode(secrets.token_bytes(8)).decode()[:12]
    return "-".join(raw[i:i + 4] for i in range(0, 12, 4))


def norm_code(code: str) -> bytes:
    c = re.sub(r"[^A-Z2-7]", "", str(code).upper())
    if len(c) != 12:
        raise ValueError("pairing code must be 12 characters (A-Z, 2-7), e.g. ABCD-EFGH-JK23")
    return c.encode()


def sign(key: bytes, method: str, path: str, ts: str, body: bytes, nonce: str = "") -> str:
    parts = [method.upper(), path, ts, hashlib.sha256(body or b"").hexdigest()]
    if nonce:                                  # v2.5.4: unique per request -> no same-second "replay"
        parts.append(nonce)
    msg = "\n".join(parts).encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


# -- device side -----------------------------------------------------------------------
class _Guard:
    def __init__(self):
        self.lock = threading.Lock()
        self.seen: dict = {}            # signature -> expiry
        self.bad: dict = {}             # ip -> [timestamps]
        self.blocked: dict = {}         # ip -> until

    def blocked_now(self, ip: str) -> bool:
        with self.lock:
            return self.blocked.get(ip, 0) > time.time()

    def fail(self, ip: str) -> None:
        now = time.time()
        with self.lock:
            hits = [t for t in self.bad.get(ip, []) if now - t < 60] + [now]
            self.bad[ip] = hits
            if len(hits) >= 10:
                self.blocked[ip] = now + 300
                self.bad[ip] = []

    def fresh(self, sig: str) -> bool:
        now = time.time()
        with self.lock:
            for s, exp in list(self.seen.items()):
                if exp < now:
                    del self.seen[s]
            if sig in self.seen:
                return False
            self.seen[sig] = now + 2 * WINDOW_S
            return True


class LinkServer:
    def __init__(self, runner_dir: Path, exports_dir: Path, code: str, port: int = PORT,
                 host: str = "0.0.0.0", device_name: str = "android", files: Optional[dict] = None):
        self.runner_dir, self.exports_dir = Path(runner_dir), Path(exports_dir)
        # read-only extras, e.g. {"/service": service-status.json, "/accel": accel.json, "/server-log": log}
        self.files = {k: Path(v) for k, v in (files or {}).items()}
        self.key = norm_code(code)
        self.port, self.bind, self.device_name = port, host, device_name
        self.guard = _Guard()
        self.httpd: Optional[ThreadingHTTPServer] = None

    # request handling, kept on the server object so it is testable without sockets
    def handle(self, method: str, path: str, headers: dict, body: bytes, ip: str) -> tuple:
        """Returns (status, content_type, payload_bytes)."""
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return 403, "text/plain", b"forbidden"
        if not (addr.is_private or addr.is_loopback):
            return 403, "text/plain", b"forbidden"
        if self.guard.blocked_now(ip):
            return 429, "text/plain", b"blocked"
        if method == "GET" and path == "/hello":
            return 200, "application/json", json.dumps({"isa": "link", "v": LINK_VERSION}).encode()
        ts, sig = headers.get("x-isa-time", ""), headers.get("x-isa-sig", "")
        nonce = headers.get("x-isa-nonce", "")
        ok = bool(re.match(r"^\d{9,11}$", ts)) and abs(time.time() - int(ts)) <= WINDOW_S
        ok = ok and (not nonce or bool(re.match(r"^[0-9a-f]{16}$", nonce)))
        ok = ok and hmac.compare_digest(sign(self.key, method, path, ts, body, nonce), sig)
        if not ok:
            self.guard.fail(ip)
            return 401, "text/plain", b"unauthorized"
        if not self.guard.fresh(sig):
            return 409, "text/plain", b"replay"
        try:
            return self._route(method, path, body)
        except Exception as e:                       # never leak a traceback over the network
            return 500, "text/plain", f"error: {type(e).__name__}".encode()

    def _json(self, obj, status=200) -> tuple:
        return status, "application/json", json.dumps(obj).encode()

    def _route(self, method: str, path: str, body: bytes) -> tuple:
        r = self.runner_dir
        if method == "GET":
            if path in ("/heartbeat", "/digest", "/auto-state"):
                f = r / f"{path[1:]}.json"
                return self._json(read_json(f, {}) if f.exists() else {})
            m = re.match(r"^/done/([A-Za-z0-9_.-]{1,80})\.(log|json)$", path)
            if m and ID_RE.match(m.group(1)):
                f = r / "done" / f"{m.group(1)}.{m.group(2)}"
                if not f.exists():
                    return 404, "text/plain", b"not found"
                return 200, "text/plain; charset=utf-8", f.read_bytes()
            if path == "/exports":
                items = []
                if self.exports_dir.is_dir():
                    for f in sorted(self.exports_dir.glob("isa_export_*.zip")):
                        if EXPORT_RE.match(f.name):
                            items.append({"name": f.name, "bytes": f.stat().st_size})
                return self._json({"exports": items[-20:]})
            m = re.match(r"^/exports/(isa_export_\d{8}_\d{6}\.zip)$", path)
            if m:
                f = self.exports_dir / m.group(1)
                if not f.exists():
                    return 404, "text/plain", b"not found"
                return 200, "application/zip", f.read_bytes()
            if path in self.files:
                f = self.files[path]
                if not f.exists():
                    return 404, "text/plain", b"not found"
                if f.suffix == ".json":
                    return self._json(read_json(f, {}))
                data = f.read_bytes()[-32768:]                 # logs: tail only
                return 200, "text/plain; charset=utf-8", data
            if path == "/controls":
                return self._json({n: (r / n).exists() for n in CONTROL_NAMES + ("AUTO.paused",)})
            return 404, "text/plain", b"not found"
        if method == "POST":
            try:
                obj = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return 400, "text/plain", b"bad json"
            if path == "/queue":
                why = validate_job(obj)
                if why:
                    return self._json({"ok": False, "error": why}, 400)
                dest = r / "queue" / f"{obj['id']}.job"
                if dest.exists() or (r / "done" / f"{obj['id']}.json").exists():
                    return self._json({"ok": False, "error": "duplicate id"}, 409)
                (r / "queue").mkdir(parents=True, exist_ok=True)
                write_json(dest, {"id": obj["id"], "cmd": obj["cmd"], "args": list(obj.get("args") or [])})
                return self._json({"ok": True})
            if path == "/control":
                name, on = obj.get("name"), bool(obj.get("on", True))
                if name not in CONTROL_NAMES:
                    return self._json({"ok": False, "error": "unknown control"}, 400)
                f = r / name
                if name == "AUTO":
                    if on:
                        a = obj.get("auto") or {}
                        n, mx = int(a.get("n", 10)), int(a.get("max_runs", 24))
                        if not (1 <= n <= 30 and 1 <= mx <= 100):
                            return self._json({"ok": False, "error": "n 1..30, max_runs 1..100"}, 400)
                        write_json(f, {"n": n, "max_runs": mx})
                        (r / "AUTO.paused").unlink(missing_ok=True)
                    else:
                        f.unlink(missing_ok=True)
                        (r / "AUTO.paused").unlink(missing_ok=True)
                elif on:
                    f.write_text(datetime.now(timezone.utc).isoformat(timespec="seconds"), encoding="utf-8")
                else:
                    f.unlink(missing_ok=True)
                return self._json({"ok": True})
        return 404, "text/plain", b"not found"

    def start(self) -> "LinkServer":
        srv = self

        class H(BaseHTTPRequestHandler):
            server_version = "isa-link"
            sys_version = ""

            def _do(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(min(n, 65536)) if n > 0 else b""
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                status, ctype, payload = srv.handle(self.command, self.path, hdrs, body, self.client_address[0])
                ts = str(int(time.time()))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("X-ISA-Time", ts)
                self.send_header("X-ISA-Sig", sign(srv.key, "RESP", self.path, ts, payload))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = _do
            do_POST = _do

            def log_message(self, *a):        # quiet: no stderr noise in job logs
                pass

        self.httpd = ThreadingHTTPServer((self.bind, self.port), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="isa-link").start()
        return self

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


# -- PC side -------------------------------------------------------------------------------
class LinkError(RuntimeError):
    pass


class LinkClient:
    def __init__(self, host: str, code: str, port: int = PORT, timeout: float = 15.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.key = norm_code(code)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._last_ts: dict = {}                 # v2.5.4: (method, path) -> last timestamp signed
        self._nonce: Optional[bool] = None       # v2.5.4: None = not asked yet; True = server takes nonces

    def _use_nonce(self) -> bool:
        """Once per client: GET /hello (unsigned) -> link version >= 2 signs with a nonce. A v1 device
        (older APK) is still talked to the old way, so the two sides can be upgraded in either order."""
        if self._nonce is None:
            try:
                req = urllib.request.Request(f"http://{self.host}:{self.port}/hello", method="GET")
                with self._opener.open(req, timeout=self.timeout) as resp:
                    self._nonce = int(json.loads(resp.read().decode("utf-8")).get("v", 1)) >= 2
            except (urllib.error.URLError, OSError, ValueError, AttributeError):
                self._nonce = False
        return bool(self._nonce)

    def _stamp(self, method: str, path: str, bump: int = 0) -> str:
        """A timestamp this client has not yet signed for (method, path): two identical requests in one
        second would sign identically and the device would reject the second as a replay (409)."""
        ts = max(int(time.time()) + bump, self._last_ts.get((method, path), 0) + 1)
        self._last_ts[(method, path)] = ts
        return str(ts)

    def request(self, method: str, path: str, obj=None, _retry: bool = True) -> bytes:
        body = json.dumps(obj).encode() if obj is not None else b""
        ts = self._stamp(method, path, 0 if _retry else 1)
        nonce = secrets.token_hex(8) if self._use_nonce() else ""
        req = urllib.request.Request(f"http://{self.host}:{self.port}{path}", data=body or None, method=method)
        req.add_header("X-ISA-Time", ts)
        if nonce:
            req.add_header("X-ISA-Nonce", nonce)
        req.add_header("X-ISA-Sig", sign(self.key, method, path, ts, body, nonce))
        if body:
            req.add_header("Content-Type", "application/json")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data, h = resp.read(), resp.headers
        except urllib.error.HTTPError as e:
            data, h = e.read(), e.headers
            self._verify(path, data, h)
            if e.code == 409 and method == "GET" and _retry and data[:6] == b"replay":
                # v2.5.4: an identical GET within the same second signs identically and the device
                # rejects it as a replay; one retry with the next second's timestamp is a new signature.
                return self.request(method, path, obj, _retry=False)
            raise LinkError(f"HTTP {e.code}: {data[:200].decode('utf-8', 'replace')}") from None
        except (urllib.error.URLError, OSError) as e:
            raise LinkError(f"unreachable: {e}") from None
        self._verify(path, data, h)
        return data

    def _verify(self, path: str, data: bytes, h) -> None:
        ts, sig = h.get("X-ISA-Time", ""), h.get("X-ISA-Sig", "")
        if not ts.isdigit() or not hmac.compare_digest(sign(self.key, "RESP", path, ts, data), sig):
            raise LinkError("response signature invalid (wrong pairing code or not the ISA device)")

    def get_json(self, path: str):
        return json.loads(self.request("GET", path).decode("utf-8"))

    def post_json(self, path: str, obj):
        return json.loads(self.request("POST", path, obj).decode("utf-8"))


def local_ipv4() -> Optional[str]:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))      # no packet is sent; picks the LAN interface
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def discover(code: str, port: int = PORT, subnet: Optional[str] = None, timeout: float = 0.6) -> Optional[tuple]:
    """Scan the local /24 for an ISA link that answers a signed request with this pairing code.
    Returns (host, its /heartbeat reply) or None (v2.5.4: the reply is reused, not fetched again)."""
    if subnet is None:
        ip = local_ipv4()
        if not ip:
            return None
        subnet = str(ipaddress.ip_network(f"{ip}/24", strict=False))
    hosts = [str(h) for h in ipaddress.ip_network(subnet, strict=False).hosts()]

    def probe(h):
        try:
            with socket.create_connection((h, port), timeout=timeout):
                pass
        except OSError:
            return None
        try:
            return h, LinkClient(h, code, port, timeout=5).get_json("/heartbeat")
        except LinkError:
            return None

    with ThreadPoolExecutor(max_workers=64) as ex:
        for found in ex.map(probe, hosts):
            if found:
                return found
    return None


def mirror_once(local: Path, log=print) -> dict:
    """One pass: pull heartbeat/digest/new logs/newest export, push outbox jobs and controls."""
    local = Path(local)
    cfg = read_json(local / "link.json", None)
    if not cfg or not cfg.get("code"):
        raise LinkError(f"{local / 'link.json'} missing or has no pairing code")
    port = int(cfg.get("port") or PORT)
    host = cfg.get("host") or ""
    client = LinkClient(host, cfg["code"], port) if host else None
    try:
        if client is None:
            raise LinkError("no host yet")
        hb = client.get_json("/heartbeat")
    except LinkError:
        found = discover(cfg["code"], port, cfg.get("subnet"))
        if not found:
            raise LinkError("device not found on the LAN (phone asleep, off Wi-Fi, or app not running)")
        host, hb = found                        # v2.5.4: reuse the probe's reply (a second signed GET
        cfg["host"] = host                      # in the same second was a replay -> HTTP 409)
        write_json(local / "link.json", cfg)
        client = LinkClient(host, cfg["code"], port)
    write_json(local / "heartbeat.json", hb)
    digest = client.get_json("/digest")
    write_json(local / "digest.json", digest)
    for path, name in (("/service", "service-status.json"), ("/accel", "accel.json"),
                       ("/exit-reasons", "exit-reasons.json"),       # v2.5.4: Android exit reasons
                       ("/mem-log", "mem-log.json")):                # v2.5.6: memory samples before a kill
        try:
            write_json(local / name, client.get_json(path))
        except LinkError:
            pass                                      # optional extras (404 until the service writes them)
    done = local / "done"
    done.mkdir(exist_ok=True)
    pulled = 0
    for j in digest.get("jobs", []):
        jid = str(j.get("id", ""))
        if not ID_RE.match(jid) or (done / f"{jid}.json").exists():
            continue
        for ext in ("log", "json"):
            try:
                (done / f"{jid}.{ext}").write_bytes(client.request("GET", f"/done/{jid}.{ext}"))
                pulled += 1
            except LinkError:
                pass
    exp = local / "exports"
    exp.mkdir(exist_ok=True)
    got_export = ""
    items = client.get_json("/exports").get("exports", [])
    if items and EXPORT_RE.match(items[-1]["name"]) and not (exp / items[-1]["name"]).exists():
        name = items[-1]["name"]
        (exp / (name + ".part")).write_bytes(client.request("GET", f"/exports/{name}"))
        os.replace(exp / (name + ".part"), exp / name)
        got_export = name
    out, sent = local / "outbox", 0
    (out / "sent").mkdir(parents=True, exist_ok=True)
    for f in sorted(out.glob("*.json")) + sorted(out.glob("*.job")):
        obj = read_json(f, None)
        path = "/control" if f.name.startswith("control-") else "/queue"
        try:
            res = client.post_json(path, obj)
            note = "ok"
        except LinkError as e:
            res, note = {}, str(e)
        if note == "ok" or "HTTP 4" in note:       # 4xx = rejected for good; keep only on network errors
            write_json(out / "sent" / (f.name + ".result.json"), {"result": res, "note": note, "at": _now()})
            os.replace(f, out / "sent" / f.name)
            sent += 1
    status = {"at": _now(), "ok": True, "host": host, "device_state": hb.get("state"), "pulled_files": pulled,
              "export": got_export, "sent": sent}
    write_json(local / "link-status.json", status)
    return status


def source_stamp() -> str:
    """v2.5.5: size + mtime of this module's source file, '' when unknown (compiled-only install)."""
    try:
        st = os.stat(__file__)
        return f"{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return ""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m isa_core.link")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mirror", help="mirror a device runner into a local folder")
    m.add_argument("--dir", required=True)
    m.add_argument("--loop", type=int, default=0, help="repeat every N seconds (0 = once)")
    sub.add_parser("new-code", help="print a fresh pairing code")
    a = ap.parse_args(argv)
    if a.cmd == "new-code":
        print(new_code())
        return 0
    local = Path(a.dir)
    guard = None
    if a.loop > 0:                     # single instance per PC: a runner RESTART must not start a second mirror
        guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            guard.bind(("127.0.0.1", PORT + 1))
        except OSError:
            print("mirror already running")
            return 0
    src_stamp = source_stamp()
    while True:
        if a.loop > 0 and source_stamp() != src_stamp:
            # v2.5.5: this module changed on disk (a deploy) -> exit; the Windows runner's Confirm-Mirror starts
            # a fresh mirror within 10 min. Before, the mirror kept the old code for as long as the PC was up.
            print(json.dumps({"at": _now(), "restart": "link.py changed on disk; exiting for the runner to restart"}))
            return 0
        try:
            st = mirror_once(local)
            print(json.dumps(st))
        except Exception as e:
            st = {"at": _now(), "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
            prev = read_json(local / "link-status.json", {}) or {}
            st["last_ok"] = prev.get("at") if prev.get("ok") else prev.get("last_ok")
            try:
                write_json(local / "link-status.json", st)
            except OSError:
                pass
            print(json.dumps(st))
        if a.loop <= 0:
            return 0 if st.get("ok") else 1
        time.sleep(max(30, a.loop))


if __name__ == "__main__":
    raise SystemExit(main())
