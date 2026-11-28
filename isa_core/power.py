"""Power policy (v2.4): decide whether unattended work may run, and with which inference profile.

Platform-agnostic: adapters supply a PowerSnapshot (Android reads it through pyjnius; desktops have none,
so the policy is off and every decision is "full"). Configured by the `power:` block (base.yaml).

Modes
  full        charging: unrestricted (paused only at a thermal emergency, see charging.max_thermal)
  permissive  on battery, battery runs allowed (battery.allowed) and every battery condition holds: smaller inference profile, re-checked after
              every cycle
  pause       otherwise: no new job starts; a running iterate stops after its current cycle

Android thermal status (PowerManager.getCurrentThermalStatus): 0 none, 1 light, 2 moderate, 3 severe,
4 critical, 5 emergency, 6 shutdown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

FULL, PERMISSIVE, PAUSE = "full", "permissive", "pause"


@dataclass
class PowerSnapshot:
    charging: bool
    level: int                      # battery percent 0..100
    power_saver: bool = False
    thermal: int = 0                # Android thermal status 0..6
    screen_on: bool = False


@dataclass
class Decision:
    mode: str
    reason: str
    profile: dict = field(default_factory=dict)   # inference profile for this mode (threads, gpu_layers, ...)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "reason": self.reason, "profile": dict(self.profile)}


DEFAULTS = {
    "enabled": False,
    "charging": {"max_thermal": 4, "profile": {"threads": 4, "gpu_layers": "auto"}},
    "battery": {"allowed": True, "min_level": 50, "resume_level": 55, "require_idle": True, "allow_power_saver": False,
                "max_thermal": 2, "profile": {"threads": 2, "gpu_layers": 0}},
}


def _merged(cfg: Optional[dict]) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


class PowerPolicy:
    """Stateful only for battery hysteresis: after a low-battery pause, resume at `resume_level`."""

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = _merged(cfg)
        self._low_battery = False

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    def decide(self, snap: Optional[PowerSnapshot]) -> Decision:
        if not self.enabled or snap is None:
            return Decision(FULL, "power policy off" if not self.enabled else "no power data",
                            dict(self.cfg["charging"].get("profile", {})))
        ch, bt = self.cfg["charging"], self.cfg["battery"]
        if snap.charging:
            self._low_battery = False
            if snap.thermal >= int(ch["max_thermal"]):
                return Decision(PAUSE, f"charging but thermal status {snap.thermal} >= {ch['max_thermal']}")
            return Decision(FULL, "charging", dict(ch.get("profile", {})))
        # on battery
        if not bt.get("allowed", True):     # v2.5.3: charging-only device (the owner, 2026-10-20)
            return Decision(PAUSE, "on battery: runs only while charging")
        floor = int(bt["resume_level"]) if self._low_battery else int(bt["min_level"])
        if snap.level < floor:
            self._low_battery = True
            return Decision(PAUSE, f"on battery {snap.level}% < {floor}%")
        self._low_battery = False
        if snap.power_saver and not bt.get("allow_power_saver", False):
            return Decision(PAUSE, "on battery, Battery Saver on")
        if snap.thermal > int(bt["max_thermal"]):
            return Decision(PAUSE, f"on battery, thermal status {snap.thermal} > {bt['max_thermal']}")
        if bt.get("require_idle", True) and snap.screen_on:
            return Decision(PAUSE, "on battery, screen on")
        return Decision(PERMISSIVE, f"on battery {snap.level}%, idle", dict(bt.get("profile", {})))
