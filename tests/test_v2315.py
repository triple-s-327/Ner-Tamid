"""v2.3.15: Phase 2 unlock requires >= N clean cycles that EVALUATED a candidate (instruction #6)."""
from __future__ import annotations

import json

from isa_core.loop import load_status, save_status, unlock_needs, update_unlock
from isa_core.config import load_config


def _st(clean, cand, drill=True):
    return {"clean_cycles": clean, "candidate_cycles": cand, "rollback_drill_passed": drill,
            "phase2_unlocked": False}


def test_unlock_needs_candidate_cycles():
    st = _st(10, 5); update_unlock(st, 10); assert st["phase2_unlocked"] is False      # the #16 situation
    st = _st(12, 10); update_unlock(st, 10); assert st["phase2_unlocked"] is True
    st = _st(12, 10, drill=False); update_unlock(st, 10); assert st["phase2_unlocked"] is False
    st = _st(10, 3); update_unlock(st, 10, 3); assert st["phase2_unlocked"] is True       # explicit lower bar


def test_unlock_needs_from_config():
    cfg = load_config("windows-testbed")
    assert unlock_needs(cfg) == (10, 10)
    cfg["phase2"]["unlock_after_candidate_cycles"] = 7
    assert unlock_needs(cfg) == (10, 7)


def test_status_migration_counts_evaluated_events(tmp_path):
    raw = {"clean_cycles": 10, "rollback_drill_passed": True, "phase2_unlocked": True,
           "refiner_events": [{"outcome": o} for o in
                              ["no_candidate", "rejected", "rejected", "no_candidate", "promoted",
                               "rejected", "no_candidate", "no_candidate"]]}
    (tmp_path / "status.json").write_text(json.dumps(raw))
    st = load_status(tmp_path)
    assert st["candidate_cycles"] == 4
    update_unlock(st, 10)
    assert st["phase2_unlocked"] is False          # relocked under the corrected rule
    save_status(tmp_path, st)
    assert load_status(tmp_path)["candidate_cycles"] == 4     # stored now; no re-migration


def test_loop_counts_candidate_cycles_and_relocks(cfg, no_manifest):
    from conftest import SimModel
    from isa_core.runtime import build_runtime
    cfg["loop"]["patience"] = 2
    cfg["phase2"].update(enabled=True, every=1, unlock_after_clean_cycles=1)
    rt = build_runtime(cfg, backend=SimModel())
    root = rt.paths["root"]
    save_status(root, {"clean_cycles": 5, "candidate_cycles": 0, "rollback_drill_passed": True,
                       "phase2_unlocked": True})
    rt.engine(echo=lambda *_: None).run(2)
    st = load_status(root)
    assert st["clean_cycles"] >= 6
    assert st["candidate_cycles"] == sum(1 for e in st["refiner_events"] if e["outcome"] in ("rejected", "promoted"))
    assert st["phase2_unlocked"] == (st["candidate_cycles"] >= 1)
