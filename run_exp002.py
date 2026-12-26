#!/usr/bin/env python3
"""Afferent Exp. 002 — Blind 7-Scenario Suite, Ablation, Real Tapes & Live Test."""
import json
import math
import random
import subprocess
import sys
import time
from dataclasses import asdict
from typing import List, Tuple

from afferent import AfferentTransducer, process_tape, live_observe

N_ADDR = 4096
DT = 0.066  # ~15 Hz


def make_frames(burst_times: List[float], duration: float = 12.0, pages_fn=None) -> List[Tuple[float, List[int]]]:
    frames = []
    n_f = int(duration / DT)
    burst_idx = 0
    for fi in range(n_f):
        t = fi * DT
        dirty: List[int] = []
        while burst_idx < len(burst_times) and burst_times[burst_idx] < t - DT:
            burst_idx += 1
        if burst_idx < len(burst_times) and abs(burst_times[burst_idx] - t) <= DT * 0.55:
            dirty = pages_fn(burst_idx, t) if pages_fn else list(range(200, 264))
            burst_idx += 1
        frames.append((t, dirty))
    return frames


def rate_baseline(frames: List[Tuple[float, List[int]]]) -> List[dict]:
    """Simple rate-based EWMA z-score detector (conventional baseline)."""
    ew = 0.0
    ev = 0.5
    evs = []
    last_f = -99
    for fi, (t, dirty) in enumerate(frames):
        lr = math.log1p(len(dirty) / DT)
        if fi >= 6:
            std = max(0.35, math.sqrt(ev))
            if abs(lr - ew) / std > 3.0 and (fi - last_f >= 8):
                evs.append({"frame": fi, "t": round(t, 2), "kind": "RATE_SPIKE", "dirty": len(dirty)})
                last_f = fi
        a = 0.14
        d = lr - ew
        ew += a * d
        ev = (1.0 - a) * (ev + a * d * d)
    return evs


def build_blind_suite():
    rng = random.Random(20261225)
    suite = []

    # 1. Regular periodic (0.50s bursts, 0..10s)
    bt1 = [0.5 + i * 0.50 for i in range(20)]
    suite.append(("regular_periodic", make_frames(bt1, 10.6), {"PERIODIC_LOCK": 2.0}, "no false breaks or misses"))

    # 2. Gradual rhythm drift (0.40s -> 0.80s, +0.025s/beat)
    bt2, t = [], 0.4
    for i in range(18):
        bt2.append(t)
        t += 0.40 + i * 0.025
    suite.append(("gradual_drift", make_frames(bt2, t + 0.5), {"PERIODIC_LOCK": 1.6}, "drift tracked smoothly"))

    # 3. Abrupt rhythm change (0.40s -> 0.90s at t=3.2s)
    bt3 = [0.4 + i * 0.40 for i in range(8)] + [4.1 + i * 0.90 for i in range(7)]
    suite.append(("abrupt_change", make_frames(bt3, 10.2), {"PERIODIC_LOCK": 1.6, "RHYTHM_BREAK": 4.1}, "abrupt jump detected"))

    # 4. Missing beats (0.50s steady, drops beat at t=3.5s, resumes at t=4.0s!)
    bt4 = [0.5 + i * 0.50 for i in range(20) if i != 6]  # skips t=3.50s
    suite.append(("missing_beat", make_frames(bt4, 10.5),
                  {"PERIODIC_LOCK": 2.0, "MISSING_BEAT": 3.5, "RECOVERY": 4.0},
                  "notices absent beat + recovery"))

    # 5. Spatial shift at CONSTANT activity rate (64 pg/frame continuous; jumps at f=45)
    fr5 = []
    for fi in range(90):
        t = fi * DT
        dirty = list(range(300, 364)) if fi < 45 else list(range(2400, 2464))
        fr5.append((t, dirty))
    suite.append(("spatial_const_rate", fr5, {"SPATIAL_SHIFT": 45 * DT}, "catches disjoint jump at constant rate"))

    # 6. Small but significant persistent shift (6 pages steady -> 6 disjoint pages at f=40)
    fr6 = []
    for fi in range(80):
        t = fi * DT
        dirty = list(range(100, 106)) if fi < 40 else list(range(1800, 1806))
        fr6.append((t, dirty))
    suite.append(("small_significant_6pg", fr6, {"SPATIAL_SHIFT": 40 * DT}, "catches persistent 6-pg shift"))

    # 7. Irregular random bursts (0.16s..1.05s uniform — must NOT lock or hallucinate missing beats!)
    bt7, t = [], 0.3
    while t < 11.0:
        bt7.append(t)
        t += rng.uniform(0.16, 1.05)
    suite.append(("irregular_random", make_frames(bt7, 11.5), {}, "must emit 0 PERIODIC_LOCK & 0 MISSING_BEAT"))

    return suite


def eval_suite():
    print("=== 1. BLIND 7-SCENARIO SUITE (FROZEN PARAMETERS) ===")
    print(f"{'SCENARIO':<23} {'EVENTS':>6} {'SUPPR':>5} {'RATE_B':>6}  KEY AFFERENT EVENTS (latency vs GT)")
    print("-" * 102)
    suite = build_blind_suite()
    results = {}
    for name, frames, gt, note in suite:
        tr = AfferentTransducer(name, spatial_mode="adaptive")
        evs = []
        for t, dirty in frames:
            evs.extend(tr.observe(t, dirty, N_ADDR))
        base_evs = rate_baseline(frames)

        found_bits = []
        for ek, gt_t in gt.items():
            hits = [e for e in evs if e.kind == ek]
            if hits:
                lat = hits[0].t_sec - gt_t
                found_bits.append(f"{ek}({lat:+.2f}s)")
            else:
                found_bits.append(f"MISS:{ek}")
        if name == "irregular_random":
            bad = [e.kind for e in evs if e.kind in ("PERIODIC_LOCK", "MISSING_BEAT", "RHYTHM_BREAK")]
            found_bits.append(f"FALSE_LOCKS={len(bad)}")
        if name == "regular_periodic":
            bad = [e.kind for e in evs if e.kind in ("MISSING_BEAT", "RHYTHM_BREAK")]
            found_bits.append(f"FALSE_BREAKS={len(bad)}")

        print(f"{name:<23} {len(evs):>6} {tr.last_burst_suppressed:>5} {len(base_evs):>6}  {', '.join(found_bits)}")
        results[name] = {
            "events": [asdict(e) for e in evs],
            "rate_baseline": base_evs,
            "suppressed_bursts": tr.last_burst_suppressed,
            "ground_truth": gt,
        }
    return results


def eval_spatial_ablation():
    print("\n=== 2. SPATIAL RELIABILITY ABLATION (6-pg tail noise vs 6-pg genuine shift) ===")
    KILBURN = "/home/brack/.gemini/antigravity/scratch/kilburn"
    llm_path = f"{KILBURN}/docs/release/llm_smollm2.kbtape"
    # Genuine persistent 6-pg shift
    fr6 = [(fi * DT, list(range(100, 106)) if fi < 40 else list(range(1800, 1806))) for fi in range(80)]
    for mode in ("raw", "fixed_floor", "adaptive"):
        _, llm_evs = process_tape(llm_path, spatial_mode=mode)
        fp_6pg = [e for e in llm_evs if e.kind == "SPATIAL_SHIFT" and e.evidence.get("dirty_pages", 99) < 16]
        tr = AfferentTransducer("small_6pg", spatial_mode=mode)
        small_evs = []
        for t, d in fr6:
            small_evs.extend(tr.observe(t, d, N_ADDR))
        tp_6pg = [e for e in small_evs if e.kind == "SPATIAL_SHIFT"]
        print(f"  mode={mode:<12}  SmolLM2_6pg_FP={len(fp_6pg)}  Genuine_6pg_TP={len(tp_6pg)}"
              + (f" (sal={tp_6pg[0].salience:.2f}, m_unc={tp_6pg[0].measurement_uncertainty:.2f}, i_unc={tp_6pg[0].interpretation_uncertainty:.2f})" if tp_6pg else ""))


def eval_real_tapes():
    print("\n=== 3. REAL KILBURN TAPES (v0.2 Second-Order Habituation) ===")
    KILBURN = "/home/brack/.gemini/antigravity/scratch/kilburn"
    for label, p in [
        ("Controlled (4-phase)", f"{KILBURN}/docs/reality/workloads/controlled.kbtape"),
        ("Editor (nvim)", f"{KILBURN}/docs/reality/workloads/editor.kbtape"),
        ("Compiler (cc1plus)", f"{KILBURN}/docs/reality/workloads/compiler.kbtape"),
        ("LLM (SmolLM2-135M)", f"{KILBURN}/docs/release/llm_smollm2.kbtape"),
    ]:
        s, evs = process_tape(p, spatial_mode="adaptive")
        bd = ", ".join(f"{k}:{v}" for k, v in sorted(s["event_counts"].items()))
        print(f"  {label:<22} f={s['frames']:>3} ev={s['events']:>2} suppr={s['suppressed_bursts']:>2} "
              f"reduc={s['reduction_pct']:>5.1f}%  {bd}")


def eval_live():
    print("\n=== 4. LIVE HEADLESS SENSATION TEST (real child process with dropped beat!) ===")
    code = r"""
import mmap, time, os
N = 64 * 4096
buf = mmap.mmap(-1, N)
buf[0] = 1
print("READY", os.getpid(), flush=True)
t0 = time.monotonic()
val = 2
# Beats every 0.50s, intentionally DROPPING beat #6 (at 3.0s)
for i in range(11):
    target_t = t0 + (i + 1) * 0.50
    while time.monotonic() < target_t:
        time.sleep(0.01)
    if i == 6:
        continue  # THE MISSING BEAT
    for pg in range(32):
        buf[pg * 4096] = val & 0xFF
    val += 1
time.sleep(0.6)
"""
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    line = proc.stdout.readline().strip()
    pid = int(line.split()[1])
    t0 = time.monotonic()
    stats, evs = live_observe(pid, duration_s=6.5, hz=15.0)
    proc.wait(timeout=5)
    print("  LIVE STATS:", json.dumps(stats))
    return stats, [asdict(e) for e in evs]


def main():
    suite_res = eval_suite()
    eval_spatial_ablation()
    eval_real_tapes()
    live_stats, live_evs = eval_live()
    with open("exp002_results.json", "w") as f:
        json.dump({"suite": suite_res, "live_stats": live_stats, "live_events": live_evs}, f, indent=2)


if __name__ == "__main__":
    main()
