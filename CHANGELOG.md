# Changelog

Release notes for Ner Tamid (ISA core). This is a summary of shipped versions.

## 2.9.0 — 2026-11-18

Eval **suite v5**: the train and holdout suites gain Hebrew and Hebrew/English tasks on Genesis 1–4 (public-domain Tanach and JPS 1917). History key, pooled history and the promotion-count restart (suite change). Gate and scoring unchanged. The baseline top-up honours the iterate time budget and STOP-ITERATE so a long suite top-up can span jobs.

## 2.8.x — 2026-11

- **2.8.11** — Windows testbed task model 7B → 14B. History key changes; pooled history restarts. Gate, suites and scoring unchanged. The phone remains on 3B.
- **2.8.10** — STOP-ITERATE control file ends an iterate cleanly (open candidate kept, job exits 0, the next iterate continues). Empty `system_prompt` outcomes report field sizes only, not reply text.
- **2.8.9** — Per-task harm veto at promotion: a train-suite promotion is rejected if any task is significantly worse than its pooled history. Promotion-count restarts.
- **2.8.8** — Iterate time budget (`loop.max_hours`) replaces cap-kills; resumable meta step; smaller meta reply cap.
- **2.8.7** — Eval **suite v4** (train 22 tasks / 6 groups, holdout 15 / 6). History key changes; pooled history and the promotion-count restart.
- **2.8.6** — `run_python` in UTF-8 mode; file checks cannot raise. History key changes.
- **2.8.5** — Refiner yield; target compared to pooled history.
- **2.8.4** — Windows task-model quantisation change; an earlier forced-final experiment reverted. History key changes.
- **2.8.3–2.8.2** — A repeat of a successful tool call, and the last step, require the final answer. History key changes.
- **2.8.1** — Seeded-probe path: a probe's `eval --probe` runs become the seeded candidate's first runs.
- **2.8.0** — Group route of the gate extension (`extend_group`). Promotion-count restarts on Windows (gate change).

## 2.7.x — 2026-10

- **2.7.2** (APK) — Live charger state with hysteresis; a running job is held on unplug and resumes on the charger. The APK's isa_core remains 2.6.0.
- **2.7.1** (APK) — Start after reboot; reboot detection; prefer the wlan0 link address.
- **2.7.0** — Sequential extension of the promotion gate; `regate:` seed. Promotion-count restarts on Windows (gate change).

## 2.6.x — 2026-10

- **2.6.3** — `seed-candidate` command; optional larger reflection model for the refiner.
- **2.6.2** — `eval --probe` for diagnostic evaluation of a hand-written prompt.
- **2.6.1** — Refiner tool notes and worked examples; `run_python` hang fix.
- **2.6.0** — Reflection model, rewrite mode and pool feedback for the Windows refiner.

## 2.5.x — 2026-10

- **2.5.7** — llama-server host prompt cache off.
- **2.5.6** — Android memory telemetry.
- **2.5.5** — The Windows device-link mirror restarts itself after a deploy.
- **2.5.4** — Resumable candidate evaluation; Android exit reasons; link nonce.
- **2.5.3** — Optional charging-only runs; the drill pauses at unplug and resumes on the charger.
- **2.5.2** — A token-repeat abort is a failed reply; resumable drill top-up; phone service auto-start.
- **2.5.1** — Android UI crash fix.
- **2.5.0** — Eval **suite v3**, workspace file seeding, `eval -n`, `harm_min_runs`. Promotion-count restarts on every platform.

## 2.4.x — 2026-10

- **2.4.2** — Android APK packaging fix.
- **2.4.1** — Android model-download fix and status-card UI.
- **2.4.0** — Unattended Android APK: power-gated foreground service and LAN link to the Windows runner.

## 2.3.x — 2026-10

- **2.3.22–2.3.21** — Health context-note guard; pooled gate route, refiner diversity and pooled meta reference (2.3.21 restarts the promotion-count).
- **2.3.20** — Train suite v2 and a grouped gate. Promotion-count restarts.
- **2.3.19–2.3.12** — Unattended Windows job runner (allow-list, heartbeat, HOLD/CANCEL/STOP/RESTART) and related operator controls.
- **2.3.11–2.3.1** — Random seed in the history key; refiner focus and feedback; `adopt-clean` and `rollback-to` human overrides; finish-reason diagnostics.
- **2.3.0** — Binomial promotion gate: a candidate is promoted only on a significant per-task-group gain with no significant regression; otherwise the active prompt is untouched.

## 2.2.x – 2.0.0 — 2026-10-15

Shared `isa_core`, integrity checks, Phase 2 meta-prompt optimisation (depth 1, holdout-gated), the rollback drill, and the first Windows, Android and ODROID platform adapters. 2.1.0 introduced the score-difference gate later replaced by 2.3.0.
