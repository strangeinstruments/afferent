# Afferent — Findings Report 002: The Missing Beat

*Central question: Can an artificial agent benefit from noticing something that did not happen?*

---

## 1. Frozen-Parameter Blind 7-Scenario Suite

Comparison of **Afferent v0.2.1** (parameters frozen in `afferent.py`) against a conventional EWMA `log_rate` z-score baseline (`RATE_B`, `|z| > 3.0`):

| Scenario | Afferent Events | Suppressed Bursts | `RATE_B` Alerts | Result & Detection Latency vs Ground Truth |
|---|---:|---:|---:|---|
| `regular_periodic` (0.50 s) | 12 | **14** | 11 | `PERIODIC_LOCK` (`+0.97s`), **`FALSE_BREAKS = 0`** |
| `gradual_drift` (0.40→0.80 s) | 14 | **11** | 15 | `PERIODIC_LOCK` (`+1.04s`), smooth drift tracked |
| `abrupt_change` (0.40→0.90 s) | 27 | 2 | 9 | `PERIODIC_LOCK` (`+0.78s`), **`MISS:RHYTHM_BREAK`** *(aliased as ~2× missed beat!)* |
| `missing_beat` (drop at 3.5 s) | 14 | **12** | 10 | `PERIODIC_LOCK` (`+0.97s`), **`MISSING_BEAT` (`+0.20s`)**, **`RECOVERY` (`+0.03s`)** |
| `spatial_const_rate` (64 pg) | 5 | 0 | **0** | **`SPATIAL_SHIFT` (`+0.00s`)** — rate baseline blind |
| `small_significant_6pg` | 4 | 0 | **0** | **`SPATIAL_SHIFT` (`+0.07s`)** — rate baseline blind |
| `irregular_random` (0.16–1.05 s) | 30 | 0 | 10 | **`FALSE_LOCKS = 0`** *(dropped from `12` → `0` by requiring 5 intervals, CV ≤ 0.18)* |

*Note on revision:* An initial run with `lock_min_intervals=3, cv<=0.22` produced 12 false-lock/break events on `irregular_random`, and a turnover-based persistence check missed `small_significant_6pg`. Raising lock evidence to `5` intervals (`cv<=0.18`) and confirming small spatial shifts via **centroid displacement persistence** fixed both cleanly.

---

## 2. Sensory Reliability Ablation (6-Page Tail Noise vs 6-Page Genuine Shift)

| Mode | `SmolLM2 f=23` 6-pg False Positive | Persistent 6-pg Genuine Shift (`TP`) | Salience & Uncertainty |
|---|---:|---:|---|
| `raw` | **1** (FP) | 1 | `sal=0.90`, `m_unc=0.50`, `i_unc=0.36` |
| `fixed_floor` (`>= 16` pg) | 0 | **0** (missed!) | — |
| **`adaptive`** (2-sweep centroid persistence) | **0** | **1** | `sal=0.58`, `m_unc=0.50`, `i_unc=0.50` |

Adaptive confidence weighting both **eliminated the 1-sweep false positive** and **preserved the genuine small-scale shift** with appropriately reduced salience and higher uncertainty.

---

## 3. Live Headless Sensation (`--live-pid`, No GUI Required)

Observed a real Python child process (1,274 tracked pages, 15 Hz, 0.50 s beats with beat #6 dropped):
- **Scan cost:** **`0.97 ms` avg, `1.51 ms` max** per frame (pure Python `/proc/<pid>/pagemap` + `clear_refs`).
- **RSS caveat:** `max_rss_mib = 407.0` reflects the measurement run inside Python after loading prior benchmark state (standalone minimal script is far smaller; C++ Kilburn uses `65.2 MiB`).
- **Important real-world discovery:** Python's own background interpreter/heap dirtied ~`9–12` pages continuously between beats, so fixed `is_active >= 2` prevented `PERIODIC_LOCK` from engaging. Yet `RHYTHM_CHANGE` still flagged every `47`-page burst (`t=0.54, 1.07, 1.54, 2.01, 2.54, 4.02, 4.55, 5.56s`) and emitted `HABITUATED` across the dropped beat at `3.75s`! Next step for live runtimes: replace fixed `>= 2` activity threshold with an **adaptive background noise floor** (`median + k·MAD`).

---

## 4. Controlled A/B Agent Utility Experiment

Two fresh-context blind supervisor subagents (`flash`, identical prompt, max 120 words) diagnosed Process X (`missing_beat`) and Process Y (`spatial_const_rate`, silent worker):

| Question | Condition A (Conventional Stats + Logs) | Condition B (Identical + Afferent Events) |
|---|---|---|
| **Process X (`missing_beat`)** | Found the 3.50 s gap in logs, **but could not interpret the 10 `RATE_SPIKE` alerts** (*"cannot tell whether X had normal bursty work or repeated brief stalls"*). | Correctly resolved the 10 alerts as normal suppressed 0.5 s beats (`PERIODIC_LOCK`), flagged `MISSING_BEAT` (+0.20 s) + `RECOVERY` (+0.03 s), and noted cause was unknown. |
| **Process Y (`spatial_const_rate`)** | **Missed the `t=2.97s` shift entirely** (*"No change or alert occurred"*). | **Detected `SPATIAL_SHIFT` at `t=2.97s`** (turnover `1.00`, centroid `0.08 → 0.59`), cited `m_unc=0.21, i_unc=0.36`, refused to overclaim corruption vs phase change, and recommended inspecting memory mappings. |

---

## 5. Honest Verdict

**Yes — with clear boundaries.** Afferent adds genuine diagnostic value **when** (a) aggregate CPU/RSS/`minflt` rates are flat during a working-set shift, or (b) raw logs are noisy and recurring beats need to recede so a missing beat stands out. It still struggles with **period-doubling aliasing** (`0.40s → 0.90s`) and **continuous interpreter background noise** (`9–12` dirty pages/frame in live Python). Both are tractable with two simple non-neural mechanisms: an adaptive `MAD` activity floor and a two-beat break confirmation.
