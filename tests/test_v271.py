"""v2.7.1 (APK 2.7.1): boot start receiver (binary-manifest patch), reboot detection, wlan0 link address."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platforms" / "android"))

import axml_patch as ax  # noqa: E402
import droid  # noqa: E402

MAN = (Path(__file__).parent / "data" / "manifest-apk-2.6.0.bin").read_bytes()
RX = "org.isa.isa_agent.BootReceiver"
BOOT = "android.intent.action.BOOT_COMPLETED"
PERM = "android.permission.RECEIVE_BOOT_COMPLETED"


def _patched():
    return ax.add_receiver(ax.add_uses_permission(MAN, PERM), RX, [BOOT])


def test_manifest_roundtrip_is_byte_identical():
    assert ax.Manifest(MAN).build() == MAN


def test_boot_receiver_and_permission_added():
    els = ax.elements(_patched())
    tags = [t for t, _ in els]
    perms = [a["name"] for t, a in els if t == "uses-permission"]
    assert perms[-1] == PERM and len(perms) == 7
    i = tags.index("receiver")
    assert tags[i - 1] == "service" or "service" in tags[:i]
    assert tags[i:i + 3] == ["receiver", "intent-filter", "action"]
    rx = els[i][1]
    assert rx["name"] == RX and rx["exported"] == (ax.TYPE_BOOLEAN, 0xFFFFFFFF)
    assert els[i + 2][1]["name"] == BOOT
    # the receiver sits inside <application>: application's end tag comes after it
    m = ax.Manifest(_patched())
    ends = [m.strings[struct.unpack_from("<I", c, 20)[0]] for ct, c in m.chunks if ct == ax.END_EL]
    assert ends.index("receiver") < ends.index("application") < ends.index("manifest")


def test_patch_is_idempotent_and_keeps_existing_entries():
    once = _patched()
    assert ax.add_receiver(ax.add_uses_permission(once, PERM), RX, [BOOT]) == once
    before = ax.elements(MAN)
    added = list(ax.elements(once))
    for e in before:                                      # every original element, same order and attrs
        added.remove(e)
    assert [t for t, _ in added] == ["uses-permission", "receiver", "intent-filter", "action"]


def test_resource_map_unchanged_and_attr_names_mapped():
    m0, m1 = ax.Manifest(MAN), ax.Manifest(_patched())
    rm0 = [c for t, c in m0.chunks if t == ax.RESOURCE_MAP][0]
    rm1 = [c for t, c in m1.chunks if t == ax.RESOURCE_MAP][0]
    assert rm0 == rm1
    assert m1.strings[:len(m0.strings)] == m0.strings          # new strings only appended


def test_exit_summary_reboot_after_last_sample():
    rec = [{"pid": 1, "process": "org.isa.isa_agent:service_Isaworker", "reason": "LOW_MEMORY", "status": 0,
            "rss_mb": 11, "at": "2026-10-28T04:02:26Z", "description": ""}]
    s = droid.exit_summary(rec, after="2026-10-29T11:06:26Z", boot="2026-10-29T11:07:40Z")
    assert s.startswith("device rebooted at 11:07Z (last sample 11:06Z)") and "previous record LOW_MEMORY" in s
    # booted before the last sample: the process died later without a record -> unchanged wording
    s = droid.exit_summary(rec, after="2026-10-29T11:06:26Z", boot="2026-10-28T20:00:00Z")
    assert s.startswith("no OS exit record for the last death")
    # a fresh record wins over the boot time
    fresh = [dict(rec[0], at="2026-10-29T11:06:50Z")]
    assert droid.exit_summary(fresh, after="2026-10-29T11:06:26Z", boot="2026-10-29T11:07:40Z").startswith(
        "last exit LOW_MEMORY")
    assert droid.exit_summary([], after="2026-10-29T11:06:26Z", boot="2026-10-29T11:07:40Z").startswith(
        "device rebooted")
    assert droid.exit_summary([]) == ""


def test_boot_at_and_wifi_ip_are_safe_off_android():
    assert droid.boot_at() == ""
    src = (ROOT / "platforms" / "android" / "service.py").read_text(encoding="utf-8")
    assert 'link=f"{wifi_ip() or lan_ip()}:{link.port}"' in src
    assert "boot = droid.boot_at()" in src and "boot=boot)" in src


def test_boot_receiver_source_guards_action():
    j = (ROOT / "platforms" / "android" / "java" / "org" / "isa" / "isa_agent" / "BootReceiver.java").read_text()
    assert "Intent.ACTION_BOOT_COMPLETED.equals(intent.getAction())" in j
    assert 'ServiceIsaworker.getDefaultIntent(context, "", "ISA Agent", "Isaworker", "boot")' in j
    assert "startForegroundService" in j
