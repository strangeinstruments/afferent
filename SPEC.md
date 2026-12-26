# Afferent JSONL Event Specification (v0.3)

Afferent emits one JSON object per line (`JSONL`) on `stdout`. Each line represents a sparse perceptual event derived from 4 KiB page-write observations (`soft-dirty` via `/proc/<pid>/pagemap` or recorded Kilburn `.kbtape` files).

No LLM or neural model is required. Every event separates **measurement uncertainty** from **interpretation uncertainty**, and includes the raw evidence and adapted baseline at the moment of emission.

## Envelope Schema

| Field | Type | Description |
| --- | --- | --- |
| `seq` | `int` | Monotonic 1-based event sequence number within the stream. |
| `t_sec` | `float` | Elapsed observation time in seconds. |
| `frame` | `int` | Sweep/frame index from the sampler or tape. |
| `kind` | `string` | One of the event kinds listed below. |
| `salience` | `float` | Priority score in `[0.0, 1.0]` combining novelty and adapted gain. |
| `measurement_uncertainty` | `float` | Uncertainty in the underlying page-write sample (e.g., low counts, quiet sweeps, or short baseline history). |
| `interpretation_uncertainty` | `float` | Uncertainty in the assigned event classification (elevated while hypotheses compete). |
| `evidence` | `object` | Raw measured quantities justifying the event (e.g., `dirty_pages`, `rate_pg_s`, `seq_frac`, `entropy_norm`, `observed_ioi_s`, `hypotheses`). |
| `baseline` | `object` | Current adapted baseline state (`log_rate`, `seq_frac`, `entropy_norm`, `turnover`, `bg_median_pg`, `bg_mad_pg`, `burst_thr_pg`, and optional `expected_period_s` / `period_std_s`). |
| `note` | `string` | Short, non-causal human-readable summary. |

## Event Kinds

### First-Order Transitions & Habituation
- `ONSET` — Activity burst emerged above the adaptive robust background threshold (`median + 3.5 * MAD`).
- `CESSATION` — Activity burst returned to the adaptive background across consecutive sweeps.
- `HABITUATED` — Familiar sustained activity matched the adapted expectation; gain attenuated and subsequent steady frames recede.
- `RHYTHM_CHANGE` — Shift in sequentiality (`seq_frac`) or spatial entropy while write rate may remain comparable.
- `SPATIAL_SHIFT` — Working-set turnover (`1 - Jaccard`) exceeded the active confidence threshold (`--spatial-mode`).
- `NOVELTY` — Sustained cumulative residual departure from the adapted baseline (CUSUM).
- `DRIFT` — Slow, sustained upward shift in the long-window background (`long_window=180` sweeps) that would otherwise be absorbed by short-window adaptation.

### Second-Order Temporal Expectations & Competing Hypotheses
- `PERIODIC_LOCK` — Recurring inter-burst interval established with bounded timing variability (`cv`). Matching bursts are suppressed thereafter.
- `MISSING_BEAT` — An expected burst failed to arrive within its predicted timing window (`expected_period_s ± timing_std_s`). This is an **absence event**; its cause remains ambiguous.
- `AMBIGUOUS_GAP` — Observed inter-burst interval departed from the locked rhythm. Holds competing `hypotheses` (e.g., `["temporary_interruption", "period_doubling"]` or `["period_halving"]`) until a subsequent beat resolves them.
- `RHYTHM_BREAK` — Competing hypotheses resolved into a sustained period change (`period_doubling`, `period_halving`, or `period_shift`).
- `RECOVERY` — Competing hypotheses resolved back to the original locked rhythm after a temporary interruption.
- `PERMANENT_CESSATION` — Locked rhythm missed `>= 3` consecutive expected beats with no resumption observed.

## Concurrency & Safety
When invoked with `--live-pid <PID>`, Afferent acquires a non-blocking advisory lock at `/tmp/afferent-clear_refs-<pid>.lock` (`fcntl.flock`) before writing to `/proc/<pid>/clear_refs`. If another Afferent instance holds the lock, the second sampler exits immediately rather than corrupting observations.

> **Linux kernel caveat:** `clear_refs` is **process-global**. This lock prevents Afferent-to-Afferent collisions, but an unrelated external sampler writing `"4"` to `/proc/<pid>/clear_refs` will still invalidate both observers' dirty-page windows.

## Limitations
- Observes **4 KiB page writes**, not reads, instructions, function calls, or semantic intent.
- Spatial turnover in v0.3 is gated behind the burst detector (`adv_spatial_const` miss; see `FINDINGS_003.md`).
- High-jitter random intervals can occasionally produce a lucky low-CV window and emit a transient `PERIODIC_LOCK`.
