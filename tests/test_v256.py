"""v2.5.6: memory telemetry on Android (why LOW_MEMORY kills the service): /proc parsing, the rolling
mem-log, the runner's heartbeat hook, the link's /mem-log mirror, the exit note and the UI row."""
import json
import sys
import time
from pathlib import Path

import pytest

from isa_core import link as L
from isa_core.jobrunner import JobRunner, read_json, write_json

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "platforms" / "android"))
import droid  # noqa: E402

CODE = "ABCD-EFGH-JKLM"


def fake_proc(root: Path, uid: int, procs: dict, avail_kb: int = 400000, swap_free_kb: int = 0) -> Path:
    (root / "meminfo").write_text(
        f"MemTotal:        7600000 kB\nMemFree:          120000 kB\nMemAvailable:    {avail_kb} kB\n"
        f"Cached:           900000 kB\nSwapTotal:       4000000 kB\nSwapFree:        {swap_free_kb} kB\n"
        f"Shmem:             40000 kB\nUnevictable:      300000 kB\nMlocked:               0 kB\n")
    for pid, (name, puid, rss_kb, swap_kb) in procs.items():
        d = root / str(pid)
        d.mkdir()
        (d / "status").write_text(f"Name:\t{name}\nUmask:\t0077\nUid:\t{puid}\t{puid}\t{puid}\t{puid}\n"
                                  f"VmHWM:\t{rss_kb + 1024} kB\nVmRSS:\t{rss_kb} kB\nRssAnon:\t{rss_kb - 512} kB\n"
                                  f"RssFile:\t512 kB\nRssShmem:\t0 kB\nVmSwap:\t{swap_kb} kB\n")
    (root / "self").mkdir()                     # non-numeric entries are skipped
    return root


def test_meminfo_and_own_processes_parse_proc(tmp_path):
    root = fake_proc(tmp_path, 10234, {4321: ("llama-server", 10234, 2_800_000, 0),
                                       4300: ("python", 10234, 56_000, 30_000),
                                       1: ("init", 0, 2000, 0)})
    mi = droid.meminfo(str(root))
    assert mi["MemAvailable"] == 390 and mi["SwapTotal"] == 3906 and mi["Unevictable"] == 292
    procs = droid.own_processes(str(root), uid=10234)
    assert [p["name"] for p in procs] == ["llama-server", "python"]        # largest first, other uids out
    assert procs[0]["rss_mb"] == 2734 and procs[1]["swap_mb"] == 29 and procs[1]["hwm_mb"] == 55
    assert droid.proc_mem(999, str(root)) == {}


def test_mem_snapshot_and_brief(tmp_path, monkeypatch):
    monkeypatch.setattr(droid.os, "getuid", lambda: 10234)
    root = fake_proc(tmp_path, 10234, {4321: ("llama-server", 10234, 2_800_000, 100_000)}, swap_free_kb=10_240)
    snap = droid.mem_snapshot(4321, str(root), with_am=False)
    assert snap["llama_mb"] == 2734 and snap["llama_swap_mb"] == 97 and "am" not in snap
    assert droid.mem_snapshot(None, str(root), with_am=True).get("am") is None   # no jnius here: not fatal
    b = droid.mem_brief(snap)
    assert b == {"avail_mb": 390, "swap_free_mb": 10, "llama_mb": 2734, "procs_mb": 2734}
    b2 = droid.mem_brief(dict(snap, am={"avail_mb": 350, "threshold_mb": 216, "low": True}))
    assert b2["avail_mb"] == 350 and b2["threshold_mb"] == 216 and b2["low"] is True


def test_memlog_rolls_and_throttles(tmp_path):
    p = tmp_path / "mem-log.json"
    ml = droid.MemLog(p, keep=3, interval_s=60)
    assert ml.add({"at": "t1", "sys": {}}, job="j1") is True
    assert ml.add({"at": "t2", "sys": {}}) is False                     # within the interval
    assert ml.add({"at": "t2", "sys": {}}, force=True) is True
    for i in range(3, 7):
        assert ml.add({"at": f"t{i}", "sys": {}}, force=True)
    d = json.loads(p.read_text())
    assert [s["at"] for s in d["samples"]] == ["t4", "t5", "t6"] and d["keep"] == 3
    assert droid.MemLog(p, keep=3).last()["at"] == "t6"                 # reloads the previous process's log
    assert droid.MemLog(p, keep=2).samples == d["samples"][-2:]


def test_last_mem_note_from_previous_log(tmp_path):
    p = tmp_path / "mem-log.json"
    assert droid.last_mem_note(p) == ""
    p.write_text(json.dumps({"samples": [{"at": "2026-10-21T12:46:30Z", "sys": {"MemAvailable": 412, "SwapFree": 0},
                                          "llama_mb": 2730, "procs": []}]}))
    assert droid.last_mem_note(p) == "mem before exit: avail 412MB, llama 2730MB, swap free 0MB at 12:46Z"
    p.write_text("{broken")
    assert droid.last_mem_note(p) == ""


class _NoExec:
    def __call__(self, job, log, should_stop):
        return 0, ""


def test_runner_heartbeat_hook_merges_and_never_breaks(tmp_path):
    calls = []

    def hook(hb):
        calls.append(hb["state"])
        return {"mem": {"avail_mb": 400}}
    r = JobRunner(tmp_path, _NoExec(), on_heartbeat=hook)
    r.heartbeat("idle")
    hb = read_json(tmp_path / "heartbeat.json")
    assert hb["mem"] == {"avail_mb": 400} and hb["runner_version"] == "py-1.3.1" and calls == ["idle"]
    r2 = JobRunner(tmp_path, _NoExec(), on_heartbeat=lambda hb: 1 / 0)
    r2.heartbeat("hold")
    assert read_json(tmp_path / "heartbeat.json")["state"] == "hold"    # the hook's error is swallowed
    r3 = JobRunner(tmp_path, _NoExec(), on_heartbeat=lambda hb: None)
    r3.heartbeat("idle")
    assert "mem" not in read_json(tmp_path / "heartbeat.json")


def test_mirror_pulls_mem_log(tmp_path):
    dev, exp, pc = tmp_path / "dev", tmp_path / "exp", tmp_path / "pc"
    dev.mkdir(); exp.mkdir(); pc.mkdir()
    JobRunner(dev, _NoExec())
    write_json(dev / "mem-log.json", {"samples": [{"at": "t1", "llama_mb": 2700}]})
    srv = L.LinkServer(dev, exp, CODE, port=0, host="127.0.0.1",
                       files={"/mem-log": dev / "mem-log.json"}).start()
    try:
        port = srv.httpd.server_address[1]
        (pc / "link.json").write_text(json.dumps({"code": CODE, "host": "127.0.0.1", "port": port}))
        L.mirror_once(pc)
        assert read_json(pc / "mem-log.json")["samples"][0]["llama_mb"] == 2700
    finally:
        srv.stop()


def test_ui_inference_row_shows_memory(monkeypatch, tmp_path):
    import importlib
    from test_android_droid import _stub_kivy
    _stub_kivy(monkeypatch)
    monkeypatch.syspath_prepend(str(REPO / "platforms" / "android"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    try:
        (tmp_path / "runner").mkdir()
        (tmp_path / "service-status.json").write_text(json.dumps(
            {"state": "running", "server_profile": {"threads": 4, "gpu_layers": 99}, "mode": "full",
             "mode_reason": "charging", "error": "", "model_total": 2000, "model_bytes": 2000,
             "mem": {"avail_mb": 412, "swap_free_mb": 0, "llama_mb": 2730, "procs_mb": 2790, "low": True}}))
        s = main.status(tmp_path)
        assert s["inference"].startswith("Vulkan GPU (99 layers)") and s["inference"].endswith(
            "  mem: avail 412 MB, llama 2730 MB (LOW)")
        assert main.mem_text(None) == "" and main.mem_text({"llama_mb": 5}) == ""
    finally:
        sys.modules.pop("main", None)


def test_service_wires_memlog_without_android(tmp_path, monkeypatch):
    """service.main() reads the previous mem-log before overwriting it and serves /mem-log (source check)."""
    src = (REPO / "platforms" / "android" / "service.py").read_text(encoding="utf-8")
    assert 'droid.last_mem_note(memlog_path)' in src and '"/mem-log": memlog_path' in src
    assert src.index("droid.last_mem_note(memlog_path)") < src.index("droid.MemLog(memlog_path)")
    assert "on_heartbeat=on_heartbeat" in src
