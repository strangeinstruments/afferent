# Afferent

*Towards artificial sensation.*

**Strange Instruments — Experimental Commissions 001–003**

A minimal, zero-dependency, non-neural perceptual transducer that turns Linux 4 KiB page-write observations (Kilburn `.kbtape` recordings or live `/proc/<pid>/pagemap`) into a sparse, uncertainty-aware JSONL event stream using robust adaptive background estimation (`median + 3.5 * MAD`), biological habituation, spatial turnover, competing temporal hypotheses, and drift detection.

Does **not** modify Kilburn. Does **not** require an LLM or neural model.

## Run

```bash
python3 afferent.py <path/to/file.kbtape>              # stream JSONL events from recording
python3 afferent.py <file.kbtape> --summary            # compact summary JSON
python3 afferent.py --live-pid <PID> --duration 8 --hz 15
python3 afferent.py <file.kbtape> --spatial-mode adaptive
```

### Options
- `--live-pid <PID>` — observe a live PID headlessly via `/proc/<pid>/pagemap` (protected by advisory `/tmp/afferent-clear_refs-<pid>.lock`).
- `--duration <sec>` — live observation duration (default: `8.0`).
- `--hz <rate>` — live sweep rate (default: `15.0`).
- `--spatial-mode {adaptive,fixed_floor,raw}` — spatial-shift gating mode (default: `adaptive`).
- `--summary` — emit a compact summary JSON instead of streaming JSONL lines.

## Tests & Evaluations

```bash
python3 -m unittest discover -s tests -v
python3 eval_independent.py
python3 eval_agent_24.py
```

## Documentation

- [`SPEC.md`](SPEC.md) — JSONL event envelope, event kinds, concurrency lock, and kernel caveats.
- [`FINDINGS.md`](FINDINGS.md) — Commission 001 (first-order habituation & prior art).
- [`FINDINGS_002.md`](FINDINGS_002.md) — Commission 002 (The Missing Beat).
- [`FINDINGS_003.md`](FINDINGS_003.md) — Commission 003 (The Living Environment: robust background, competing hypotheses, adversarial misses, and 3-condition replication).
