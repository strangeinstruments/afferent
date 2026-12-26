#!/usr/bin/env python3
"""Afferent Exp. 004 — Long-duration cognitive economy evaluation (frozen v0.1.0-alpha.1).

Generates 12 fresh 180-second episodes (seed 202604) with extended familiar activity,
occasional meaningful changes, irregular disturbances, and silent failures.
Compares:
  A. Conventional telemetry (30 s polling windows)
  B. Raw spatial & temporal features (reasonable 1 Hz batched polling — NOT handicapped)
  C. Full Afferent debug events (asdict)
  D. Compact Afferent Level-1 signals + on-demand Level-2 evidence
"""
import hashlib
import json
import math
import random
import resource
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

from afferent import (
    VERSION,
    AfferentTransducer,
    EvidenceStore,
    extract_features,
    frozen_config_hash,
)

DT = 0.066
DURATION_S = 180.0
N_ADDR = 4096
SEED = 202604
ACTIONABLE = {
    "MISSING_BEAT",
    "AMBIGUOUS_GAP",
    "RHYTHM_BREAK",
    "RECOVERY",
    "PERMANENT_CESSATION",
    "SPATIAL_SHIFT",
    "DRIFT",
    "RHYTHM_CHANGE",
    "NOVELTY",
}
RETRIEVE_EVIDENCE_FOR = {"AMBIGUOUS_GAP", "MISSING_BEAT", "SPATIAL_SHIFT", "DRIFT"}


def est_tokens(text: str) -> int:
    return max(1, int(math.ceil(len(text) / 4.0)))


def gen_episode(ep_idx: int, label: str, rng: random.Random) -> Tuple[List[Tuple[float, List[int]]], float]:
    """Return (frames, gt_change_t_sec)."""
    frames: List[Tuple[float, List[int]]] = []
    n_frames = int(DURATION_S / DT)
    change_t = rng.uniform(95.0, 125.0)

    if label in ("silent_failure", "period_doubling", "temp_interruption"):
        period = rng.uniform(0.65, 0.90)
        beats = []
        t_cur = 1.0
        dropped = False
        while t_cur < DURATION_S:
            if label == "silent_failure" and t_cur >= change_t:
                break
            if label == "temp_interruption" and not dropped and t_cur >= change_t:
                dropped = True
                t_cur += period
                continue
            beats.append(t_cur)
            if label == "period_doubling" and t_cur >= change_t:
                t_cur += period * 2.0
            else:
                t_cur += period + rng.uniform(-0.02, 0.02)
        bi = 0
        for fi in range(n_frames):
            t = fi * DT
            dirty = []
            while bi < len(beats) and beats[bi] < t - DT:
                bi += 1
            if bi < len(beats) and abs(beats[bi] - t) <= DT * 0.55:
                dirty = list(range(100, 152))
                bi += 1
            # Low background interpreter jitter (0-3 pages)
            if rng.random() < 0.25:
                dirty.extend(range(10, 10 + rng.randint(1, 3)))
            frames.append((t, dirty))
        return frames, change_t

    if label == "spatial_shift_const":
        for fi in range(n_frames):
            t = fi * DT
            dirty = list(range(200, 264)) if t < change_t else list(range(2400, 2464))
            frames.append((t, dirty))
        return frames, change_t

    if label == "gradual_bg_drift":
        for fi in range(n_frames):
            t = fi * DT
            base = 6
            extra = 0 if t < change_t else int((t - change_t) * 0.45)
            frames.append((t, list(range(40, 40 + min(80, base + extra)))))
        return frames, change_t

    # steady_irregular_noise (no structural failure; ground-truth change_t = -1)
    t_cur = 1.0
    beats = []
    while t_cur < DURATION_S:
        beats.append(t_cur)
        t_cur += 0.85 * rng.uniform(0.55, 1.45)
    bi = 0
    for fi in range(n_frames):
        t = fi * DT
        dirty = []
        while bi < len(beats) and beats[bi] < t - DT:
            bi += 1
        if bi < len(beats) and abs(beats[bi] - t) <= DT * 0.55:
            dirty = list(range(100, 152))
            bi += 1
        frames.append((t, dirty))
    return frames, -1.0


def classify_A_telemetry(windows: List[dict]) -> Tuple[str, Optional[float]]:
    """Conventional 30s dirty-page count telemetry."""
    if len(windows) < 3:
        return "steady_irregular_noise", None
    early_mean = sum(w["avg_dirty"] for w in windows[:2]) / 2.0
    for w in windows[2:]:
        if early_mean > 0.5 and w["avg_dirty"] < 0.25 * early_mean:
            return "silent_failure", w["t_end"]
        if w["avg_dirty"] >= early_mean + 8.0 and w["avg_dirty"] >= 1.6 * max(1.0, early_mean):
            return "gradual_bg_drift", w["t_end"]
    return "steady_irregular_noise", None


def classify_B_raw(rows: List[dict]) -> Tuple[str, Optional[float]]:
    """Reasonable batched 1 Hz raw spatial/temporal feature supervisor."""
    # Detect spatial shift via centroid jump
    early_ctr = [r["ctr"] for r in rows[:30] if r["nd"] > 0]
    if early_ctr:
        c0 = sum(early_ctr) / len(early_ctr)
        for r in rows[30:]:
            if r["nd"] > 0 and abs(r["ctr"] - c0) >= 0.30:
                return "spatial_shift_const", r["t"]
    # Detect gradual background growth (minimum active pages rising steadily)
    early_nd = [r["nd"] for r in rows[:30]]
    late_nd = [r["nd"] for r in rows[-30:]]
    if early_nd and late_nd:
        e_min = sorted(early_nd)[len(early_nd) // 2]
        l_min = sorted(late_nd)[len(late_nd) // 2]
        if e_min >= 4 and l_min >= e_min + 8:
            for r in rows[30:]:
                if r["nd"] >= e_min + 8:
                    return "gradual_bg_drift", r["t"]
    # Detect burst-based timing patterns
    bursts = [r["t"] for r in rows if r["nd"] >= 20]
    if len(bursts) >= 8:
        early_iois = [bursts[i] - bursts[i - 1] for i in range(1, min(10, len(bursts)))]
        # Regularity check: only if early IOIs are tight
        if early_iois:
            em = sum(early_iois) / len(early_iois)
            esd = (sum((x - em) ** 2 for x in early_iois) / len(early_iois)) ** 0.5
            if esd / max(em, 1e-3) <= 0.25:
                if DURATION_S - bursts[-1] >= 3.0 * em:
                    return "silent_failure", bursts[-1] + 3.0 * em
                late_iois = [bursts[i] - bursts[i - 1] for i in range(max(1, len(bursts) - 6), len(bursts))]
                lm = sum(late_iois) / len(late_iois)
                if lm >= 1.65 * em:
                    return "period_doubling", bursts[-1]
                for i in range(1, len(bursts)):
                    if bursts[i] - bursts[i - 1] >= 1.65 * em:
                        return "temp_interruption", bursts[i]
    return "steady_irregular_noise", None


def classify_afferent(events: list) -> Tuple[str, Optional[float]]:
    kinds = [e.kind for e in events]
    if "SPATIAL_SHIFT" in kinds:
        first = next(e for e in events if e.kind == "SPATIAL_SHIFT")
        return "spatial_shift_const", first.t_sec
    if "DRIFT" in kinds:
        first = next(e for e in events if e.kind == "DRIFT")
        return "gradual_bg_drift", first.t_sec
    if "PERMANENT_CESSATION" in kinds:
        first = next(e for e in events if e.kind == "PERMANENT_CESSATION")
        return "silent_failure", first.t_sec
    breaks = [e for e in events if e.kind == "RHYTHM_BREAK"]
    if any(e.evidence.get("resolved_from") == "period_doubling" for e in breaks):
        first = next(e for e in breaks if e.evidence.get("resolved_from") == "period_doubling")
        return "period_doubling", first.t_sec
    if "RECOVERY" in kinds:
        first = next(e for e in events if e.kind == "RECOVERY")
        return "temp_interruption", first.t_sec
    return "steady_irregular_noise", None


def main():
    rng = random.Random(SEED)
    labels = [
        "silent_failure",
        "period_doubling",
        "spatial_shift_const",
        "gradual_bg_drift",
        "temp_interruption",
        "steady_irregular_noise",
    ] * 2

    corpus_hasher = hashlib.sha256()
    stats = {
        k: {
            "correct": 0,
            "total": 0,
            "false_alarms": 0,
            "missed": 0,
            "latencies_s": [],
            "chars": 0,
            "est_tokens": 0,
            "invocations": 0,
            "evidence_fetches": 0,
            "cpu_ms": 0.0,
        }
        for k in ("A_telemetry", "B_raw_batched", "C_afferent_full", "D_afferent_signal")
    }
    failures = []

    for idx, label in enumerate(labels):
        frames, gt_t = gen_episode(idx, label, rng)
        corpus_hasher.update(f"{idx}:{label}:{gt_t:.3f}:{len(frames)}".encode("utf-8"))

        # --- A. Conventional telemetry (30s buckets) ---
        t0 = time.perf_counter()
        buckets = []
        for b in range(6):
            lo, hi = b * 30.0, (b + 1) * 30.0
            vals = [len(d) for t, d in frames if lo <= t < hi]
            buckets.append({
                "t_end": hi,
                "avg_dirty": round(sum(vals) / max(1, len(vals)), 2),
                "max_dirty": max(vals) if vals else 0,
            })
        pred_a, det_a = classify_A_telemetry(buckets)
        stats["A_telemetry"]["cpu_ms"] += (time.perf_counter() - t0) * 1000.0
        txt_a = json.dumps(buckets)
        stats["A_telemetry"]["chars"] += len(txt_a)
        stats["A_telemetry"]["est_tokens"] += est_tokens(txt_a)
        stats["A_telemetry"]["invocations"] += 6

        # --- B. Raw spatial/temporal features (1 Hz batched every 30s) ---
        t0 = time.perf_counter()
        rows = []
        prev_set = set()
        last_sample = -99.0
        for t, d in frames:
            if t - last_sample >= 1.0:
                dt = 1.0 if last_sample < 0 else (t - last_sample)
                ft = extract_features(d, prev_set, N_ADDR, dt)
                rows.append({
                    "t": round(t, 1),
                    "nd": ft["dirty_pages"],
                    "seq": round(ft["seq_frac"], 2),
                    "ent": round(ft["entropy_norm"], 2),
                    "to": round(ft["turnover"], 2),
                    "ctr": round(ft["centroid"], 2),
                })
                last_sample = t
                prev_set = set(d)
        pred_b, det_b = classify_B_raw(rows)
        stats["B_raw_batched"]["cpu_ms"] += (time.perf_counter() - t0) * 1000.0
        txt_b = "\n".join(f"{r['t']},{r['nd']},{r['seq']},{r['ent']},{r['to']},{r['ctr']}" for r in rows)
        stats["B_raw_batched"]["chars"] += len(txt_b)
        stats["B_raw_batched"]["est_tokens"] += est_tokens(txt_b)
        stats["B_raw_batched"]["invocations"] += 6

        # --- C & D. Afferent v0.1.0-alpha.1 (frozen) ---
        t0 = time.perf_counter()
        store = EvidenceStore()
        tr = AfferentTransducer(f"ep{idx}", store=store)
        evs = []
        for t, d in frames:
            evs.extend(tr.observe(t, d, N_ADDR))
        aff_ms = (time.perf_counter() - t0) * 1000.0
        pred_c, det_c = classify_afferent(evs)

        txt_c = "\n".join(json.dumps(asdict(e)) for e in evs)
        stats["C_afferent_full"]["chars"] += len(txt_c)
        stats["C_afferent_full"]["est_tokens"] += est_tokens(txt_c)
        stats["C_afferent_full"]["invocations"] += max(1, sum(1 for e in evs if e.kind in ACTIONABLE))
        stats["C_afferent_full"]["cpu_ms"] += aff_ms

        # D: compact Level-1 signals + on-demand Level-2 evidence only for selected kinds
        actionable_evs = [e for e in evs if e.kind in ACTIONABLE]
        sig_lines = [json.dumps(e.to_signal()) for e in actionable_evs]
        evid_lines = []
        for e in actionable_evs:
            if e.kind in RETRIEVE_EVIDENCE_FOR:
                evid_obj = store.get_evidence(e.ev_id)
                if evid_obj is not None:
                    evid_lines.append(json.dumps(evid_obj))
                    stats["D_afferent_signal"]["evidence_fetches"] += 1
        txt_d = "\n".join(sig_lines + evid_lines)
        stats["D_afferent_signal"]["chars"] += len(txt_d)
        stats["D_afferent_signal"]["est_tokens"] += est_tokens(txt_d)
        stats["D_afferent_signal"]["invocations"] += max(1, len(actionable_evs))
        stats["D_afferent_signal"]["cpu_ms"] += aff_ms

        pred_d, det_d = pred_c, det_c

        for key, pred, det in (
            ("A_telemetry", pred_a, det_a),
            ("B_raw_batched", pred_b, det_b),
            ("C_afferent_full", pred_c, det_c),
            ("D_afferent_signal", pred_d, det_d),
        ):
            st = stats[key]
            st["total"] += 1
            if pred == label:
                st["correct"] += 1
                if gt_t > 0 and det is not None:
                    st["latencies_s"].append(round(max(0.0, det - gt_t), 2))
            else:
                if label == "steady_irregular_noise":
                    st["false_alarms"] += 1
                else:
                    st["missed"] += 1
                failures.append({"cond": key, "ep": idx, "truth": label, "pred": pred, "events": [e.kind for e in evs[-6:]]})

    ru = resource.getrusage(resource.RUSAGE_SELF)
    out = {
        "version": VERSION,
        "config_hash": frozen_config_hash(),
        "corpus_seed": SEED,
        "corpus_hash": corpus_hasher.hexdigest()[:16],
        "episodes": len(labels),
        "duration_per_ep_s": DURATION_S,
        "peak_rss_mib": round(ru.ru_maxrss / 1024.0, 1),
        "results": {},
        "failures": failures,
    }
    for key, st in stats.items():
        lats = st["latencies_s"]
        out["results"][key] = {
            "accuracy": round(st["correct"] / st["total"], 3),
            "correct": st["correct"],
            "total": st["total"],
            "false_alarms": st["false_alarms"],
            "missed": st["missed"],
            "avg_latency_s": round(sum(lats) / len(lats), 2) if lats else None,
            "total_chars": st["chars"],
            "total_est_tokens": st["est_tokens"],
            "avg_est_tokens_per_ep": round(st["est_tokens"] / st["total"], 1),
            "invocations": st["invocations"],
            "evidence_fetches": st["evidence_fetches"],
            "avg_cpu_ms_per_ep": round(st["cpu_ms"] / st["total"], 2),
        }

    with open("exp004_long_duration.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["results"], indent=2))
    print(f"config_hash={out['config_hash']} corpus_hash={out['corpus_hash']} peak_rss={out['peak_rss_mib']} MiB")
    print(f"failures ({len(failures)}): {failures[:6]}")


if __name__ == "__main__":
    main()
