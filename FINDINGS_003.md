# Afferent — Experimental Commission 003: The Living Environment

**Status:** Complete (frozen v0.3 parameters). No neural models, no dashboards, no orchestration frameworks, and no autonomous corrective actions. Kilburn `v0.1.0-alpha.1` remains unmodified.

## 1. Adaptive Sensory Background (Robust Statistics)

To address the live Python interpreter noise observed in Commission 002 (`~9–12` dirty pages/frame during idle loops), v0.3 replaces fixed burst thresholds with a rolling non-burst-gated robust background estimator:

- Short window (`bg_window=45`): computes `median + 3.5 * MAD` to separate sustained runtime noise from genuine bursts without workload-specific thresholds.
- Long window (`long_window=180`): tracks slow background evolution and emits `DRIFT` so gradual growth is not silently absorbed by adaptation.

## 2. Competing Expectations

To avoid prematurely classifying a single skipped beat as a period change (or vice versa), v0.3 maintains explicit competing hypotheses:

- When an overdue burst exceeds the timing window, Afferent emits `MISSING_BEAT` with `hypotheses: ["missing_beat", "period_change", "cessation"]`.
- When the next beat arrives at a departed interval, Afferent emits `AMBIGUOUS_GAP` holding competing hypotheses (e.g., `["temporary_interruption", "period_doubling"]`).
- Only the subsequent beat resolves the ambiguity into `RECOVERY` or `RHYTHM_BREAK` (`period_doubling`, `period_halving`, or `period_shift`).
- Three or more consecutive missed beats emit `PERMANENT_CESSATION`.

## 3. Independent Verification (Frozen Parameters, Fresh Corpus)

`eval_independent.py` evaluates frozen v0.3 against an unseen 11-scenario corpus generated independently (`exp003_independent.json`), including three adversarial cases designed to defeat the detector:

| Scenario | Afferent Events | Suppressed / Raw | Rate Alerts | Naive Periodicity | Result / Notes |
| --- | --- | --- | --- | --- | --- |
| `regular_periodic` | 12 | 16 / 22 | 13 | locked, 0 breaks | Clean lock; 16 bursts suppressed |
| `missing_single_beat` | 15 | 13 / 21 | 13 | locked, 1 break | `PERIODIC_LOCK -> MISSING_BEAT -> AMBIGUOUS_GAP -> RECOVERY` |
| `period_doubling` (`0.40s -> 0.80s`) | 15 | 8 / 16 | 10 | locked, **8 breaks** | Resolved to `RHYTHM_BREAK(period_doubling)` |
| `period_halving` (`0.80s -> 0.40s`) | 15 | 10 / 18 | 9 | locked, **10 breaks** | Resolved to `RHYTHM_BREAK(period_halving)` |
| `gradual_drift_period` | 17 | 8 / 18 | 15 | locked, 5 breaks | Tracked drift, then `RHYTHM_BREAK(period_shift)` |
| `gradual_drift_bg` (`5 -> 30 pg`) | 1 (`DRIFT`) | 0 / 160 | **0** | unlocked, 0 | Only detector to surface gradual background growth |
| `temp_interruption_2` | 15 | 12 / 20 | 12 | locked, 1 break | Resolved to `RECOVERY` |
| `permanent_cessation` | 14 | 2 / 8 | 5 | locked, **0 breaks** | `MISSING_BEAT -> PERMANENT_CESSATION` |
| `adv_jitter_cv25` | 23 | 10 / 22 | 18 | locked, 1 break | **Adversarial miss:** one lucky 5-interval uniform window had `cv <= 0.18` and locked |
| `adv_spatial_const` | **0** | 0 / 100 | 0 | unlocked, 0 | **Adversarial miss:** constant `64 pg` from frame 0 seeded `bg_window` at `64`, gating off `SPATIAL_SHIFT` |
| `adv_noisy_interp` (`10 pg` noise + `48 pg` beats) | 16 | 9 / 151 | 8 | unlocked, **0 breaks** | `PERIODIC_LOCK -> MISSING_BEAT -> AMBIGUOUS_GAP -> RECOVERY` (naive blind) |

### Key Architectural Defect Found
In `adv_spatial_const`, gating spatial turnover (`SPATIAL_SHIFT`) behind the burst threshold caused 0 events on a constant-rate workload that changed which pages it touched. **Fix for v0.4:** decouple spatial turnover evaluation from `is_burst_now`.

## 4. Real Environmental Perception & Concurrent Observation

Two simultaneous live Python worker processes (`worker1`, `worker2`) were observed concurrently with `--live-pid`:

- Both achieved `PERIODIC_LOCK -> MISSING_BEAT -> AMBIGUOUS_GAP -> RECOVERY` despite live interpreter background noise.
- Scan overhead: **`0.97 ms` average** (`1.28–1.35 ms` max) per sweep.
- Advisory lock verification (`fcntl.flock` at `/tmp/afferent-clear_refs-<pid>.lock`): a duplicate Afferent sampler targeting the same PID was cleanly blocked (`lock_blocked` recorded in `exp003_independent.json`).
- **Kernel limitation:** `clear_refs` is process-global on Linux. The advisory lock prevents Afferent-to-Afferent collisions, but cannot prevent unrelated external tools from writing `"4"` to `/proc/<pid>/clear_refs`.

## 5. Agent Utility Replication (24 Randomized Cases, 3 Conditions)

`eval_agent_24.py` generated 24 randomized blind diagnostic cases across 6 classes (`regular_periodic`, `missing_single_beat`, `period_doubling`, `period_halving`, `permanent_cessation`, `gradual_drift_bg`) and compared three conditions (`exp003_agent24.json`):

| Condition | Accuracy | Total Payload | Avg Chars / Case |
| --- | --- | --- | --- |
| `A_telemetry` (conventional stats) | **50.0%** (12/24) | 1,427 | 59.5 |
| `B_raw_features` (spatial + temporal, no habituation) | **100.0%** (24/24) | 7,480 | 311.7 |
| `C_afferent` (full v0.3 event stream) | **100.0%** (24/24) | 11,887 | 495.3 |

### Honest Assessment
On clean, bounded diagnostic traces without background noise or long-running clutter, **raw features (`B`) already achieve 100% accuracy in fewer characters than Afferent's structured JSON (`C`).**

Afferent's distinct value does **not** come from beating raw features on clean short traces. It comes from:
1. Separating signal from noisy runtimes where naive detectors go blind (`adv_noisy_interp`, live Python).
2. Detecting gradual background growth (`gradual_drift_bg`) that flat rate thresholds miss.
3. Explicitly holding competing hypotheses (`AMBIGUOUS_GAP`) and uncertainty rather than emitting premature `RHYTHM_BREAK` alerts (`0` vs `8–10` naive breaks on doubling/halving).
4. Compressing long continuous streams through habituation and periodic suppression.

## Verification
- Unit tests (`tests/test_afferent.py`): `3/3 ok` (`python3 -m unittest discover -s tests -v`).
- Evaluation artifacts: `exp003_independent.json`, `exp003_agent24.json`.
