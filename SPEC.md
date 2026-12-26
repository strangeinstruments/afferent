# Afferent JSONL Event Specification (`v0.1.0-alpha.1`)

Afferent emits one JSON object per line (`JSONL`) on `stdout` derived from 4 KiB page-write observations (`soft-dirty` via `/proc/<pid>/pagemap` or recorded Kilburn `.kbtape` files). No LLM or neural model is required.

## Progressive Perceptual Disclosure (3 Levels)

### Level 1 — Signal (`--format signal`, default)
Minimal notification with no verbose prose:
```json
{"id":"ev-0001","src":"ep0","t":6.138,"k":"PERIODIC_LOCK","c":0.92,"s":0.95}
```
| Field | Type | Description |
| --- | --- | --- |
| `id` | `string` | Event/evidence identifier (`ev-0001`). |
| `src` | `string` | Source target name or `pid:<PID>`. |
| `t` | `float` | Elapsed observation time in seconds. |
| `k` | `string` | Event kind. |
| `c` | `float` | Confidence in `[0.0, 1.0]`: `1 - max(m_unc, i_unc)`. |
| `s` | `float` | Salience in `[0.0, 1.0]`. |

### Level 2 — Evidence (`--evidence <EV_ID>`)
Structured supporting measurements retrieved on demand:
`id`, `src`, `t`, `frame`, `k`, `m_unc` (measurement uncertainty), `i_unc` (interpretation uncertainty), `evidence`, and `baseline`.

### Level 3 — Examination (`--examine <EV_ID>`)
Bounded ring-buffer window (up to 12 frames) preceding/at the event: per-frame `t`, `f`, `nd`, `rate`, `seq`, `ent`, `to`, `ctr`, and up to 24 sorted dirty page indices (`pages`).

### Full Debug Format (`--format full`)
Retains the complete v0.3 event envelope (`seq`, `t_sec`, `frame`, `kind`, `salience`, `measurement_uncertainty`, `interpretation_uncertainty`, `evidence`, `baseline`, `note`, `ev_id`, `source`) for debugging and reproducibility.

## Event Kinds

### First-Order Transitions, Spatial & Drift
- `ONSET` / `CESSATION` — Burst emerged above / returned to adaptive robust background (`median + 3.5 * MAD`).
- `HABITUATED` — Familiar sustained activity matched expectation; gain attenuated.
- `RHYTHM_CHANGE` — Shift in sequentiality (`seq_frac`) or spatial entropy.
- `SPATIAL_SHIFT` — Working-set turnover (`1 - Jaccard`) exceeded threshold (decoupled from burst detection in `v0.1.0-alpha.1`).
- `NOVELTY` — Sustained cumulative residual departure (CUSUM).
- `DRIFT` — Slow, sustained upward shift in the long-window background (`long_window=180`).

### Second-Order Temporal Expectations (Provisional → Established)
- `PERIODIC_LOCK` — Emitted only after a provisional candidate (`5` intervals, `cv <= 0.16`) is confirmed by `3` additional consecutive matching beats.
- `MISSING_BEAT` — Expected burst failed to arrive within predicted timing window (absence event; cause ambiguous).
- `AMBIGUOUS_GAP` — Observed inter-burst interval departed from locked rhythm; holds competing `hypotheses`.
- `RHYTHM_BREAK` — Competing hypotheses resolved into a sustained period change (`period_doubling`, `period_halving`, `period_shift`).
- `RECOVERY` — Competing hypotheses resolved back to the original rhythm after a temporary interruption.
- `PERMANENT_CESSATION` — Locked rhythm missed `>= 3` consecutive expected beats.

## Reproducibility & Concurrency
- `--config-hash` prints `version`, `config_hash` (SHA-256 prefix of frozen parameters), and the full `FROZEN` table.
- `--live-pid <PID>` acquires a non-blocking advisory lock at `/tmp/afferent-clear_refs-<pid>.lock` (`fcntl.flock`) before writing to `/proc/<pid>/clear_refs`.

> **Linux kernel caveat:** `clear_refs` is **process-global**. The lock prevents Afferent-to-Afferent collisions, but an unrelated external sampler writing `"4"` to `/proc/<pid>/clear_refs` will still invalidate both observers' windows.

## Known Limitations
- Observes **4 KiB page writes**, not reads, instructions, function calls, or semantic intent.
- No automatic de-lock after an established lock encounters repeated contradictory intervals on very long irregular streams (see `FINDINGS_004.md`).
- Cognitive economy relative to well-batched raw features is **not proven** in general.
