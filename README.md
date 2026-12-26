# Afferent

*Towards artificial sensation.*

**Strange Instruments — `v0.1.0-alpha.1`**

An experimental sensory transducer for computational environments. Converts 4 KiB memory-write observations (Kilburn `.kbtape` recordings or live `/proc/<pid>/pagemap`) into sparse, adaptive, machine-readable signals with progressive disclosure (`signal` → `evidence` → `examination`).

It is **not** a proven artificial nervous system, and it does **not** require an LLM or neural model. Does **not** modify Kilburn.

## Minimal Working Example

```python
from afferent import AfferentTransducer, EvidenceStore

store = EvidenceStore()
tr = AfferentTransducer("worker", store=store)

for fi in range(60):
    dirty = list(range(100, 164)) if fi < 30 else list(range(2000, 2064))
    for ev in tr.observe(fi * 0.066, dirty, n_addr=4096):
        sig = ev.to_signal()                  # Level 1: compact signal
        print(sig)
        print(store.get_evidence(sig["id"]))  # Level 2: supporting evidence
```

## CLI (Separate Invocations)

```bash
python3 afferent.py <path/to/file.kbtape>                 # Level-1 compact JSONL signals (default)
python3 afferent.py <file.kbtape> --evidence ev-0001      # Level-2 supporting evidence
python3 afferent.py <file.kbtape> --examine ev-0001       # Level-3 observation window (<=12 frames)
python3 afferent.py <file.kbtape> --format full           # full debug JSONL envelope
python3 afferent.py <file.kbtape> --summary               # compact summary JSON
python3 afferent.py --live-pid <PID> --duration 8 --hz 15 # headless live observation
python3 afferent.py --config-hash                         # print frozen parameters & SHA-256 prefix
```

## Tests & Reproducible Evaluations

```bash
python3 -m unittest discover -s tests -v   # 6/6 regression & disclosure tests
python3 eval_independent.py                # Exp. 003 frozen 11-scenario corpus
python3 eval_agent_24.py                   # Exp. 003 24-case 3-condition replication
python3 eval_long_duration.py              # Exp. 004 frozen 180 s × 12 evaluation
```

## Positive Results, Negative Findings & Known Failure Modes

- **Useful perceptual mechanisms:** robust `median + 3.5 * MAD` background estimation, long-window `DRIFT`, decoupled constant-rate `SPATIAL_SHIFT`, competing-hypothesis `AMBIGUOUS_GAP` (`RECOVERY` vs `RHYTHM_BREAK`), and 3-level progressive disclosure (**74.8%** fewer estimated tokens than full Afferent debug JSON).
- **Negative finding (Exp. 003):** on clean bounded traces, raw spatial/temporal features matched Afferent's **100%** accuracy in fewer characters (`7,480` vs `11,887`).
- **Negative finding (Exp. 004):** on 180 s long-duration episodes, compact Afferent signals achieved **91.7%** accuracy (vs **50.0%** for 1 Hz batched raw features and 30 s telemetry), but **cognitive economy vs. batched raw features remains unproven** (`1,224.6` vs `1,038.7` estimated tokens/episode; `161` vs `72` simulated decision opportunities).
- **Evaluation methodology:** `eval_long_duration.py` measures **simulated deterministic decision opportunities** (not actual LLM inference calls) and **estimated tokens** (`ceil(len(text) / 4.0)`, not measured tokenizer output).
- **Known failure mode — accidental periodic lock & no auto de-lock:** over a 180 s irregular stream (`ep 5` in Exp. 004), provisional+confirm criteria can still lock by chance. Because `v0.1.0-alpha.1` has **no automatic de-lock** after repeated contradictory `RHYTHM_BREAK` / `MISSING_BEAT` events, one accidental lock can cascade alerts and inflate downstream event volume.

## Documentation

- [`SPEC.md`](SPEC.md) — 3-level JSONL specification, event kinds, concurrency lock, and kernel caveats.
- [`FINDINGS.md`](FINDINGS.md) — Commission 001 (first-order habituation & prior art).
- [`FINDINGS_002.md`](FINDINGS_002.md) — Commission 002 (The Missing Beat).
- [`FINDINGS_003.md`](FINDINGS_003.md) — Commission 003 (The Living Environment, including negative findings).
- [`FINDINGS_004.md`](FINDINGS_004.md) — Commission 004 (Less Is More, frozen 180 s evaluation, `v0.1.0-alpha.1` release rationale).

## License

MIT — see [`LICENSE`](LICENSE).
