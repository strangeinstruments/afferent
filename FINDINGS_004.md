# Afferent — Experimental Commission 004: Less Is More

**Release:** `v0.1.0-alpha.1` (frozen parameters, `config_hash: 6a7a5f434aeda3a4`)  
**Positioning:** Experimental computational sensory transducer — **not** a proven artificial nervous system, and **not** a replacement for conventional monitoring or direct feature inspection.

---

## 1. Defects Corrected & Regression Tests

1. **Decoupled spatial turnover (`adv_spatial_const` fix):**  
   In v0.3, `SPATIAL_SHIFT` was gated behind `is_burst_now`, causing 0 events when a process wrote 64 pages every frame from frame 0. In v0.4, `_check_spatial_turnover()` runs whenever `dirty_pages >= 4` with its own EWMA baseline (`sp_ewma_turnover`, `sp_ewma_centroid`, `sp_ewma_log_rate`), independent of `burst_thr`.  
   - Verified by `test_constant_rate_spatial_shift_decoupled`.

2. **Provisional → established periodic locking (`adv_jitter_cv25` fix):**  
   In v0.3, a single lucky 5-interval window with `cv <= 0.18` triggered `PERIODIC_LOCK` immediately. In v0.4, 5 intervals with `cv <= 0.16` enter a silent `provisional` stage that requires 3 additional consecutive matching beats before emitting `PERIODIC_LOCK` or suppressing bursts. Mismatched provisional candidates are discarded silently.  
   - Verified by `test_high_jitter_does_not_false_lock` (**0/10** spurious locks on 20 s high-jitter trials).

## 2. Progressive Perceptual Disclosure (3 Levels)

Default CLI output now uses compact **Level-1** JSONL signals with no verbose prose:

- **Level 1 — `signal`** (`--format signal`, default): `{"id","src","t","k","c","s"}` (identifier, source, timestamp, kind, confidence, salience).
- **Level 2 — `evidence`** (`--evidence <EV_ID>`): structured supporting measurements, baseline state, and split `m_unc` / `i_unc`.
- **Level 3 — `examination`** (`--examine <EV_ID>`): bounded ring-buffer window (up to 12 frames) with per-frame metrics and sample page indices.
- Full debug JSONL remains available via `--format full`.

Verified by `test_progressive_disclosure_three_levels` (**6/6** unit tests passing in `0.096 s`).

## 3. Frozen Long-Duration Evaluation (180 s × 12 Episodes)

Configuration and corpus were frozen before running `eval_long_duration.py` (`exp004_long_duration.json`):

- **Version:** `0.1.0-alpha.1`
- **Config hash:** `6a7a5f434aeda3a4`
- **Corpus seed:** `202604`
- **Corpus hash:** `21bca59f2e26030e`
- **Episodes:** 12 × 180 s (~2,727 sweeps/ep at 15 Hz) across 6 classes (`silent_failure`, `period_doubling`, `spatial_shift_const`, `gradual_bg_drift`, `temp_interruption`, `steady_irregular_noise`).
- **Peak RSS (eval harness):** `407.0 MiB` (includes in-memory synthetic 180 s episode frames; standalone transducer holds only bounded ring buffers).

> **Methodology clarification (important):**
> - The `Invocations` column counts **simulated deterministic decision opportunities** (polling windows for Conditions A/B; actionable event emissions for Conditions C/D) — **not** actual LLM inference calls.
> - The `Total Est. Tokens` and `Avg Tokens / Ep` columns are **character-length proxies** (`ceil(len(text) / 4.0)`) — **not** measured tokenizer or inference-engine consumption.

| Condition | Accuracy | False Alarms | Missed | Avg Latency | Est. Tokens (len/4) | Avg Est. Tokens / Ep | Sim. Invocations | Evidence Fetches | Avg CPU / Ep |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A.** Conventional telemetry (30 s buckets) | **50.0%** (6/12) | 0 | 6 | 38.69 s | **966** | 80.5 | 72 | 0 | 0.74 ms |
| **B.** Raw features (1 Hz, 30 s batched) | **50.0%** (6/12) | 0 | 6 | 9.63 s | **12,464** | 1,038.7 | 72 | 0 | 1.57 ms |
| **C.** Full Afferent debug events | **91.7%** (11/12) | 1 | 0 | **5.51 s** | 58,304 | 4,858.7 | 161 | 0 | 55.79 ms |
| **D.** Compact Afferent signals + on-demand evidence | **91.7%** (11/12) | 1 | 0 | **5.51 s** | **14,695** | 1,224.6 | 161 | 96 | 55.79 ms |

### All Failures Reported
- **`A_telemetry` (6 missed):** missed `period_doubling`, `spatial_shift_const`, and `temp_interruption` (2 each).
- **`B_raw_batched` (6 missed):** missed `silent_failure`, `period_doubling`, and `temp_interruption` (2 each) because 1 Hz polling aliased the `0.65–0.90 s` bursts.
- **`C_afferent_full` & `D_afferent_signal` (1 false alarm):** Episode `5` (`steady_irregular_noise`) accidentally satisfied provisional+confirm lock criteria over a 180 s horizon, locked, and cascaded `AMBIGUOUS_GAP` / `RHYTHM_BREAK` / `MISSING_BEAT` / `RECOVERY` events. (Also inflated total `invocations` and `evidence_fetches` across the run.)

## 4. Honest Verdict: Is Cognitive Economy Proven?

**No — cognitive economy relative to well-batched raw features remains unproven.**

- **What improved dramatically:** Progressive disclosure cut Afferent's own token footprint by **74.8%** (`58,304` → `14,695` est. tokens, ~**3.97×** smaller) with identical `91.7%` accuracy and `5.51 s` detection latency.
- **What matched or beat Afferent on cost:** Batched 1 Hz raw features (`B`) used slightly *fewer* estimated tokens (`1,038.7 / ep` vs `1,224.6 / ep`) and fewer invocations (`72` vs `161`), though `B` suffered 6 misses due to burst aliasing at 1 Hz.
- **Prior negative finding retained (Exp. 003):** On clean, bounded 24-case traces, raw features achieved **100% accuracy** with fewer characters than full Afferent JSON (`7,480` vs `11,887`).
- **Root cause of excess cost in Exp. 004:** Once an established lock is acquired accidentally on a very long irregular stream (`ep 5`), v0.1.0-alpha.1 has **no automatic de-lock / confidence decay** after repeated contradictory `RHYTHM_BREAK` / `MISSING_BEAT` events. That single episode accounted for a disproportionate share of invocations and evidence fetches.

## 5. Why Release `v0.1.0-alpha.1` Now?

Even without claiming universal cognitive economy, Afferent ships useful, standalone, zero-dependency mechanisms:
- Robust adaptive background estimation (`median + 3.5 * MAD`) + long-window `DRIFT`.
- Decoupled constant-rate `SPATIAL_SHIFT` detection.
- Competing-hypothesis temporal state (`MISSING_BEAT` / `AMBIGUOUS_GAP` → `RECOVERY` vs `RHYTHM_BREAK`).
- Three-level progressive disclosure (`signal` / `evidence` / `examination`).
- Safe advisory `clear_refs` lockfile for concurrent headless `/proc/<pid>/pagemap` observation.

No further architectural expansion before release.
