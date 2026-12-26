# Afferent — Findings Report (Experimental Commission 001)

*Towards artificial sensation: transforming Kilburn's 4 KiB page-write observations into a minimal, zero-LLM perceptual stream for agents.*

---

## 1. Prior Art (What We Did *Not* Reinvent)

| Domain | Existing Work | What Afferent Borrows vs Adds |
|---|---|---|
| **Event-based sensing** | Dynamic Vision Sensors (DVS / neuromorphic retinas), delta-modulated telemetry | Borrows *sparse change-only emission* (silence when state matches expectation) applied to kernel page-write geometry. |
| **Streaming change-point detection** | EWMA, Welford online z-score, CUSUM, Adams & MacKay (2007) BOCPD | Uses standard EWMA + variance + CUSUM directly — zero claim of inventing new statistical theory. |
| **Cybernetics & proprioception** | Ashby's *Homeostat* / ultrastability, predictive coding (prediction error up, baseline adapted) | Frames page-write geometry as *proprioceptive essential variables* with non-associative habituation gain attenuation. |
| **Linux working-set tracking** | `PAGEMAP_SCAN`, CRIU, DAMON, WSS | Consumes Kilburn's existing `.kbtape` / `PAGEMAP_SCAN` observations without modifying kernel or Kilburn code. |

---

## 2. Prototype Results (Zero Neural Models, Python 3 Stdlib Only)

| Workload | Raw Frames | Afferent Events | Reduction | CPU Time | Event Breakdown |
|---|---:|---:|---:|---:|---|
| **Constant / Repetitive** (`constant.kbtape`) | 265 | **3** | **98.9%** | `24.2 ms` | `ONSET:1`, `RHYTHM_CHANGE:1`, `HABITUATED:1` |
| **Editor (`nvim`)** | 104 | **4** | **96.2%** | `9.5 ms` | `ONSET:1`, `RHYTHM_CHANGE:1`, `SPATIAL_SHIFT:2` |
| **Compiler (`g++ cc1plus`)** | 112 | **7** | **93.8%** | `646.5 ms` | `ONSET:1`, `HABITUATED:1`, `RHYTHM_CHANGE:3`, `SPATIAL_SHIFT:2` |
| **Persistent LLM (`SmolLM2-135M`)** | 98 | **8** | **91.8%** | `43.1 ms` | `ONSET:3`, `CESSATION:2`, `HABITUATED:1`, `RHYTHM_CHANGE:1`, `SPATIAL_SHIFT:1` |
| **Controlled (4-phase)** | 145 | **20** | **86.2%** | `5.1 ms` | `ONSET:7`, `CESSATION:7`, `HABITUATED:2`, `RHYTHM_CHANGE:3`, `NOVELTY:1` |

*Source:* `python3 run_demo.py` (full JSONL output saved to `demo_events.json`).

---

## 3. Distinctions Conventional CPU / RSS / `minflt` Miss

### A. Same write rate, completely different access geometry (`Controlled`, `f=23 → f=35`)
- **Conventional `minflt/s`:** `1,909` (linear sweep) → `1,984` (random scatter) → `1,821` (steady scatter) — **virtually indistinguishable (~4% drift).**
- **Afferent:**
  - `f=23`: `HABITUATED (sal=0.10)` — steady sequential sweep (`seq_frac=0.99, entropy=0.014`) recedes from attention.
  - `f=34`: `RHYTHM_CHANGE (sal=1.00, unc=0.12)` — `seq_frac` collapses **`0.99 → 0.00`** (`d_seq = -0.987`), `entropy` jumps **`+0.674`**.
  - `f=35`: `NOVELTY (sal=0.94, unc=0.12)` — **`z_rate = 0.53`** (flat to a rate monitor!), yet **`z_seq = 1.71, z_ent = 1.61`**.

### B. Token-generation lock-on & habituation (`SmolLM2-135M`)
Afferent separates the entire 10-second inference into **8 events**:
- `f=17` `ONSET` (`1,136` pg) → `f=21` `RHYTHM_CHANGE` (`72,600` pg weight load, `seq=1.00`) → `f=27` `CESSATION` (post-load idle) → `f=40` `ONSET` (prefill/inference, `1,504` pg) → **`f=54` `HABITUATED` (`turnover=0.019`, 98.1% working-set reuse over 14 frames — then silence for 24 frames!)** → `f=78` `CESSATION`.

### C. Repetitive stasis (`Constant/Repetitive`)
265 identical frames compress to **3 events (98.9% reduction)** — total quiet thereafter unless behaviour genuinely changes.

---

## 4. Honest Limitations & Next Sensory Mechanism

1. **Duty-cycle chatter (burst habituation needed):** In `Controlled` Phase 3 (periodic 240 ms ping-pong), Afferent emitted `ONSET`/`CESSATION` on every single pulse (`f=78, 85, 92, 99, 106, 113`). Biological sensory systems habituate to *regular pulse trains* too. Adding a second-order **inter-onset interval tracker** (emitting one `PERIODIC_BURST` event, then receding until the cadence breaks) is the clearest next improvement.
2. **Low-page tail noise:** At `SmolLM2 f=23`, `SPATIAL_SHIFT` fired on `6` trailing pages right before cessation (`turnover=1.0`). A small minimum dirty-page floor (`>= 16` pages) for `SPATIAL_SHIFT` would suppress tail chatter.
3. **Pure Python cost on 97k-page compilers:** `cc1plus` took `646 ms` for 112 frames (~`5.8 ms/frame`) due to Python set sorting over 12k+ dirty pages per frame; still fast enough for 15 Hz, and trivially 20× faster in C++ if ever embedded in Kilburn.
4. **No semantic claims:** Events describe *page-write geometry and timing*, never intent, cause, intelligence, or memory contents. Uncertainty is explicitly attached to every event (`0.85` at cold start, falling with `1/√n`).
