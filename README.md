# Afferent

*Towards artificial sensation.*

**Strange Instruments — Experimental Commission 001**

A minimal, zero-dependency, non-neural perceptual transducer that turns Kilburn's 4 KiB page-write observations (`.kbtape`) into a sparse, uncertainty-aware JSONL event stream using biological habituation, spatial turnover, structural rhythm shifts, and CUSUM novelty detection.

Does **not** modify Kilburn. Does **not** require an LLM or neural model.

## Run

```bash
python3 run_demo.py                         # compare 5 real/controlled workloads
python3 afferent.py <path/to/file.kbtape>   # stream sparse JSONL events
python3 afferent.py <file.kbtape> --summary # compact summary JSON
```

## Event Types

- `ONSET` / `CESSATION` — hysteretic transitions between quiescence and active writing
- `HABITUATED` — familiar steady activity matches prediction; gain attenuates and stream recedes
- `RHYTHM_CHANGE` — shift in sequentiality (`seq_frac`) or spatial entropy, even when write rate stays flat
- `SPATIAL_SHIFT` — sharp working-set turnover (`1 - Jaccard`) at comparable write rate
- `NOVELTY` — sustained cumulative residual departure from adapted baseline (CUSUM)

Every event emits `salience`, explicit `uncertainty`, raw `evidence`, adapted `baseline`, and a non-causal `note`.

See [`FINDINGS.md`](FINDINGS.md) for prior art, quantitative results, limitations, and the comparison against CPU/RSS/`minflt` statistics.
