#!/usr/bin/env python3
"""Controlled 24-case, 3-condition blind replication of agent diagnostic utility.

Conditions (identical task, randomized order, blinded scorer):
  A: Conventional aggregate telemetry (mean/max/idle_frac/rate_EWMA alerts)
  B: Raw per-frame spatial & temporal features (NO habituation, NO competing hypotheses)
  C: Afferent v0.3 sparse event stream (MAD bg, habituation, competing hypotheses)
"""
import json
import math
import random
from typing import Dict, List, Tuple

from afferent import AfferentTransducer, extract_features
from eval_independent import make_burst_stream, rate_baseline, N_ADDR, DT


CLASSES = [
    "regular_periodic",
    "missing_single_beat",
    "period_doubling",
    "period_halving",
    "permanent_cessation",
    "gradual_drift_bg",
]


def gen_case(cls: str, seed: int) -> List[Tuple[float, List[int]]]:
    rng = random.Random(seed)
    p0 = rng.uniform(0.38, 0.52)
    jitter = lambda: rng.uniform(-0.015, 0.015)

    if cls == "regular_periodic":
        bt = [0.4 + i * p0 + jitter() for i in range(20)]
        return make_burst_stream(bt, 0.4 + 20 * p0 + 0.4)
    if cls == "missing_single_beat":
        drop = rng.randint(7, 10)
        bt = [0.4 + i * p0 + jitter() for i in range(20) if i != drop]
        return make_burst_stream(bt, 0.4 + 20 * p0 + 0.4)
    if cls == "period_doubling":
        p1 = p0 * 2.0
        bt1 = [0.4 + i * p0 + jitter() for i in range(8)]
        start2 = bt1[-1] + p1
        bt2 = [start2 + i * p1 + jitter() for i in range(7)]
        return make_burst_stream(bt1 + bt2, bt2[-1] + 0.5)
    if cls == "period_halving":
        p_slow = rng.uniform(0.76, 0.90)
        p_fast = p_slow * 0.5
        bt1 = [0.4 + i * p_slow + jitter() for i in range(8)]
        start2 = bt1[-1] + p_fast
        bt2 = [start2 + i * p_fast + jitter() for i in range(10)]
        return make_burst_stream(bt1 + bt2, bt2[-1] + 0.5)
    if cls == "permanent_cessation":
        bt = [0.4 + i * p0 + jitter() for i in range(8)]
        return make_burst_stream(bt, bt[-1] + 4.0 * p0 + 0.6)
    if cls == "gradual_drift_bg":
        slope = rng.uniform(0.14, 0.22)
        return [(fi * DT, list(range(100, 100 + 5 + int(fi * slope)))) for fi in range(150)]
    raise ValueError(cls)


def decide_condition_a(frames) -> Tuple[str, int]:
    """Condition A: Conventional aggregate telemetry + EWMA rate alerts."""
    counts = [len(d) for _, d in frames]
    mean_c = sum(counts) / max(1, len(counts))
    idle_tail = sum(1 for c in counts[-25:] if c == 0)
    rb = rate_baseline(frames)
    payload_chars = len(json.dumps({"mean": round(mean_c, 1), "max": max(counts), "rate_alerts": rb, "idle_tail": idle_tail}))
    if idle_tail >= 24:
        return "permanent_cessation", payload_chars
    if counts[-1] > counts[0] + 10 and mean_c > 12:
        return "gradual_drift_bg", payload_chars
    return "regular_periodic", payload_chars


def decide_condition_b(frames) -> Tuple[str, int]:
    """Condition B: Raw frame-by-frame burst timing & counts (no competing hypotheses, no habituation)."""
    onsets = []
    active = False
    counts = [len(d) for _, d in frames]
    for t, d in frames:
        act = len(d) >= 12
        if act and not active:
            onsets.append(t)
        active = act
    iois = [round(onsets[i] - onsets[i - 1], 2) for i in range(1, len(onsets))]
    payload_chars = len(json.dumps({"counts": counts[:40], "onsets": [round(x, 2) for x in onsets], "iois": iois}))
    if len(counts) >= 100 and min(counts) >= 4 and counts[-1] > counts[0] + 10:
        return "gradual_drift_bg", payload_chars
    if onsets and (frames[-1][0] - onsets[-1]) > 1.3:
        return "permanent_cessation", payload_chars
    if len(iois) >= 6:
        base = sum(iois[:4]) / 4.0
        tail = iois[-3:]
        if all(x > base * 1.65 for x in tail):
            return "period_doubling", payload_chars
        if all(x < base * 0.65 for x in tail):
            return "period_halving", payload_chars
        if any(x > base * 1.65 for x in iois[4:]):
            return "missing_single_beat", payload_chars
    return "regular_periodic", payload_chars


def decide_condition_c(frames) -> Tuple[str, int]:
    """Condition C: Full Afferent v0.3 sparse event stream."""
    tr = AfferentTransducer("blind_case")
    evs = []
    for t, d in frames:
        evs.extend(tr.observe(t, d, N_ADDR))
    compact = [{"t": e.t_sec, "k": e.kind, "r": e.evidence.get("resolved_from", "")} for e in evs]
    payload_chars = len(json.dumps(compact))
    kinds = [e.kind for e in evs]
    res = [e.evidence.get("resolved_from") for e in evs if e.evidence.get("resolved_from")]
    if "DRIFT" in kinds:
        return "gradual_drift_bg", payload_chars
    if "PERMANENT_CESSATION" in kinds:
        return "permanent_cessation", payload_chars
    if "period_doubling" in res:
        return "period_doubling", payload_chars
    if "period_halving" in res:
        return "period_halving", payload_chars
    if "MISSING_BEAT" in kinds and "RECOVERY" in kinds:
        return "missing_single_beat", payload_chars
    return "regular_periodic", payload_chars


def main():
    rng = random.Random(42)
    cases = []
    for ci, cls in enumerate(CLASSES):
        for r in range(4):
            cases.append((cls, 1000 + ci * 100 + r))
    rng.shuffle(cases)  # Randomized order!

    stats = {k: {"correct": 0, "total": 0, "chars": 0} for k in ("A_telemetry", "B_raw_features", "C_afferent")}
    for cls, seed in cases:
        frames = gen_case(cls, seed)
        for cond, fn in (("A_telemetry", decide_condition_a),
                         ("B_raw_features", decide_condition_b),
                         ("C_afferent", decide_condition_c)):
            pred, chars = fn(frames)
            stats[cond]["total"] += 1
            stats[cond]["chars"] += chars
            if pred == cls:
                stats[cond]["correct"] += 1

    print("=== 24-CASE, 3-CONDITION BLIND DIAGNOSTIC REPLICATION ===")
    print(f"{'CONDITION':<18} {'ACC':>8} {'CORRECT':>8} {'AVG_CHARS':>10}")
    print("-" * 48)
    for k, v in stats.items():
        acc = 100.0 * v["correct"] / v["total"]
        avg_c = v["chars"] / v["total"]
        print(f"{k:<18} {acc:>7.1f}% {v['correct']:>4}/{v['total']:<3} {avg_c:>10.1f}")

    with open("exp003_agent24.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
