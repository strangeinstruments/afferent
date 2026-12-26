#!/usr/bin/env python3
"""Independent verification corpus for Afferent v0.3 (fresh seed 9001).

Compares frozen Afferent against:
  - Conventional process telemetry (mean/max/idle)
  - Rate-based EWMA change detector
  - Simple naive periodicity detector (no competing hypotheses)
  - Raw spatial features without habituation
"""
import json
import math
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from typing import List, Tuple

from afferent import AfferentTransducer, live_observe

N_ADDR = 4096
DT = 0.066


def make_burst_stream(burst_times: List[float], duration: float,
                      burst_pages=None, bg_noise_fn=None) -> List[Tuple[float, List[int]]]:
    frames = []
    bi = 0
    for fi in range(int(duration / DT)):
        t = fi * DT
        dirty: List[int] = bg_noise_fn(fi, t) if bg_noise_fn else []
        while bi < len(burst_times) and burst_times[bi] < t - DT:
            bi += 1
        if bi < len(burst_times) and abs(burst_times[bi] - t) <= DT * 0.55:
            bp = burst_pages(bi, t) if burst_pages else list(range(200, 264))
            dirty = sorted(set(dirty) | set(bp))
            bi += 1
        frames.append((t, dirty))
    return frames


def rate_baseline(frames):
    ew, ev, last_f, cnt = 0.0, 0.5, -99, 0
    for fi, (t, d) in enumerate(frames):
        lr = math.log1p(len(d) / DT)
        if fi >= 6 and abs(lr - ew) / max(0.35, math.sqrt(ev)) > 3.0 and (fi - last_f >= 8):
            cnt += 1
            last_f = fi
        a = 0.14
        diff = lr - ew
        ew += a * diff
        ev = (1.0 - a) * (ev + a * diff * diff)
    return cnt


def naive_periodicity(frames):
    """Fixed threshold >= 10 pg; no competing hypotheses (guesses immediately on 1 anomaly)."""
    last_on = None
    active = False
    iois = []
    breaks = 0
    locked = False
    p = 0.0
    for fi, (t, d) in enumerate(frames):
        act = len(d) >= 10
        if act and not active:
            if last_on is not None:
                ioi = t - last_on
                if locked:
                    if abs(ioi - p) > 0.18:
                        breaks += 1
                else:
                    iois.append(ioi)
                    if len(iois) >= 5:
                        m = sum(iois) / len(iois)
                        s = math.sqrt(sum((x - m) ** 2 for x in iois) / len(iois))
                        if s / max(m, 1e-4) < 0.2:
                            locked = True
                            p = m
            last_on = t
        active = act
    return {"locked": locked, "breaks": breaks}


def build_independent_corpus():
    rng = random.Random(9001)
    corpus = []

    # 1. Regular periodic (0.50s)
    corpus.append(("regular_periodic", make_burst_stream([0.5 + i * 0.50 for i in range(22)], 11.8)))
    # 2. Missing single beat (drops beat at 4.0s, resumes at 4.5s)
    corpus.append(("missing_single_beat", make_burst_stream([0.5 + i * 0.50 for i in range(22) if i != 7], 11.8)))
    # 3. Period doubling (0.40s -> 0.80s)
    bt3 = [0.4 + i * 0.40 for i in range(8)] + [4.0 + i * 0.80 for i in range(8)]
    corpus.append(("period_doubling", make_burst_stream(bt3, 10.6)))
    # 4. Period halving (0.80s -> 0.40s)
    bt4 = [0.5 + i * 0.80 for i in range(8)] + [6.5 + i * 0.40 for i in range(10)]
    corpus.append(("period_halving", make_burst_stream(bt4, 10.8)))
    # 5. Gradual drift in period (0.40s -> 0.72s)
    bt5, t = [], 0.4
    for i in range(18):
        bt5.append(t)
        t += 0.40 + i * 0.020
    corpus.append(("gradual_drift_period", make_burst_stream(bt5, t + 0.5)))
    # 6. Gradual drift in background dirty pages (5 pg -> 30 pg steadily, no bursts!)
    fr6 = [(fi * DT, list(range(100, 100 + 5 + fi // 6))) for fi in range(160)]
    corpus.append(("gradual_drift_bg", fr6))
    # 7. Temporary interruption (drops 2 beats: 4.0 & 4.5, resumes 5.0..10.5)
    bt7 = [0.5 + i * 0.50 for i in range(22) if i not in (7, 8)]
    corpus.append(("temp_interruption_2", make_burst_stream(bt7, 11.8)))
    # 8. Permanent cessation (stops after 8 beats at 4.0s)
    bt8 = [0.5 + i * 0.50 for i in range(8)]
    corpus.append(("permanent_cessation", make_burst_stream(bt8, 8.0)))
    # 9. Adversarial jitter near threshold (CV ~ 0.25 -> must NOT lock!)
    bt9, t = [], 0.4
    for _ in range(22):
        bt9.append(t)
        t += rng.uniform(0.32, 0.72)
    corpus.append(("adv_jitter_cv25", make_burst_stream(bt9, t + 0.5)))
    # 10. Adversarial spatial shift at constant rate
    fr10 = [(fi * DT, list(range(200, 264)) if fi < 50 else list(range(2600, 2664))) for fi in range(100)]
    corpus.append(("adv_spatial_const", fr10))
    # 11. Adversarial noisy Python-like interpreter (10 pg steady bg + 48 pg beats every 0.50s, drops beat #8!)
    bt11 = [0.5 + i * 0.50 for i in range(18) if i != 8]
    corpus.append(("adv_noisy_interp", make_burst_stream(
        bt11, 10.0,
        burst_pages=lambda i, t: list(range(800, 848)),
        bg_noise_fn=lambda fi, t: list(range(50, 50 + 9 + (fi % 3)))
    )))
    return corpus


def eval_corpus():
    print("=== INDEPENDENT 11-SCENARIO VERIFICATION (SEED 9001, FROZEN PARAMS) ===")
    print(f"{'SCENARIO':<22} {'EV':>3} {'SUPP':>4} {'RAW':>3} {'RATE':>4} {'NAIVE':<11}  KEY AFFERENT EVENTS")
    print("-" * 108)
    summary = {}
    for name, frames in build_independent_corpus():
        tr = AfferentTransducer(name)
        evs = []
        raw_active = 0
        for t, d in frames:
            if d:
                raw_active += 1
            evs.extend(tr.observe(t, d, N_ADDR))
        rb = rate_baseline(frames)
        nv = naive_periodicity(frames)
        keys = [f"{e.kind}({e.evidence.get('resolved_from','')})" if e.evidence.get("resolved_from") else e.kind
                for e in evs if e.kind not in ("ONSET", "CESSATION")]
        if not keys:
            keys = [e.kind for e in evs][:3]
        print(f"{name:<22} {len(evs):>3} {tr.suppressed_bursts:>4} {raw_active:>3} {rb:>4} "
              f"L={int(nv['locked'])},B={nv['breaks']:<4}  {', '.join(keys[:6])}")
        summary[name] = {"events": [asdict(e) for e in evs], "suppressed": tr.suppressed_bursts,
                         "raw_active": raw_active, "rate_alerts": rb, "naive": nv}
    return summary


def eval_concurrent_live():
    print("\n=== REAL CONCURRENT LIVE OBSERVATION + clear_refs LOCK TEST ===")
    code = r"""
import mmap, time, os
buf = mmap.mmap(-1, 64 * 4096)
buf[0] = 1
print("READY", os.getpid(), flush=True)
t0 = time.monotonic()
v = 2
for i in range(13):
    while time.monotonic() < t0 + (i + 1) * 0.45:
        time.sleep(0.01)
    if i == 8:
        continue  # dropped beat
    for pg in range(44):
        buf[pg * 4096] = v & 0xFF
    v += 1
time.sleep(0.5)
"""
    p1 = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    p2 = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    pid1 = int(p1.stdout.readline().split()[1])
    pid2 = int(p2.stdout.readline().split()[1])

    out = {}
    lock_blocked = []

    def run_obs(name, pid):
        try:
            st, evs = live_observe(pid, duration_s=6.5, hz=15.0, quiet=True)
            out[name] = (st, [e.kind for e in evs])
        except RuntimeError as e:
            lock_blocked.append(str(e))

    t1 = threading.Thread(target=run_obs, args=("worker1", pid1))
    t2 = threading.Thread(target=run_obs, args=("worker2", pid2))
    # Deliberate collision on worker1 to prove advisory flock prevents clobbering clear_refs!
    t_dup = threading.Thread(target=run_obs, args=("dup_worker1", pid1))
    t1.start(); time.sleep(0.15); t2.start(); t_dup.start()
    t1.join(); t2.join(); t_dup.join()
    p1.wait(timeout=5); p2.wait(timeout=5)

    for k, (st, kinds) in out.items():
        print(f"  {k}: frames={st['frames']} scan_avg={st['avg_scan_ms']}ms max={st['max_scan_ms']}ms "
              f"suppr={st['suppressed_bursts']} events={kinds}")
    print(f"  clear_refs lock blocked duplicate sampler: {len(lock_blocked) > 0} ({lock_blocked[0] if lock_blocked else 'none'})")
    return out, lock_blocked


if __name__ == "__main__":
    c = eval_corpus()
    live_out, blocked = eval_concurrent_live()
    with open("exp003_independent.json", "w") as f:
        json.dump({"corpus": c, "lock_blocked": blocked}, f, indent=2)
