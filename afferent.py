#!/usr/bin/env python3
"""Afferent — Towards artificial sensation (Strange Instruments Exp. 001).

A minimal, zero-dependency, non-neural perceptual transducer for Linux
computational observations (Kilburn .kbtape recordings or live snapshots).

Mechanisms:
  - Hysteretic ONSET / CESSATION transitions
  - Non-associative HABITUATION (familiar steady activity recedes from attention)
  - Spatial novelty (SPATIAL_SHIFT: working-set turnover even at constant rate)
  - Structural/rhythm shifts (RHYTHM_CHANGE: sequentiality / entropy regime shift)
  - Sustained prediction-error NOVELTY (EWMA + Welford residual + CUSUM)

Emits sparse machine-readable JSONL events with supporting evidence and
explicit uncertainty. Never claims semantic cause, thought, or intent.
"""
import argparse
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Minimal Kilburn KBT1 v1 tape reader (stdlib only)
# ---------------------------------------------------------------------------
def _read_qstr(f) -> str:
    (n,) = struct.unpack("<I", f.read(4))
    if n == 0xFFFFFFFF:
        return ""
    return f.read(n).decode("utf-16-le", errors="replace")


def load_kbtape(path: str):
    with open(path, "rb") as f:
        magic, ver = struct.unpack("<II", f.read(8))
        if magic != 0x3154424B or ver != 1:
            raise ValueError(f"Unsupported tape header: {hex(magic)} v{ver}")
        target = _read_qstr(f)
        (pid,) = struct.unpack("<i", f.read(4))
        (n_reg,) = struct.unpack("<I", f.read(4))
        regions = []
        for _ in range(n_reg):
            rid, kind = struct.unpack("<iB", f.read(5))
            label = _read_qstr(f)
            perms = _read_qstr(f)
            start, end, mv, res = struct.unpack("<QQII", f.read(24))
            regions.append((rid, kind, label, perms, start, end, mv, res))
        (n_addr,) = struct.unpack("<I", f.read(4))
        addrs = []
        for _ in range(n_addr):
            a, rid = struct.unpack("<Qi", f.read(12))
            addrs.append(a)
        (n_frames,) = struct.unpack("<I", f.read(4))
        frames = []
        for _ in range(n_frames):
            t, mf, ms, nd = struct.unpack("<dddI", f.read(28))
            dirty = list(struct.unpack(f"<{nd}I", f.read(4 * nd))) if nd else []
            frames.append((t, mf, ms, dirty))
    return target, pid, regions, addrs, frames


# ---------------------------------------------------------------------------
# Compact sensory feature extraction (zero neural models)
# ---------------------------------------------------------------------------
def extract_features(dirty: List[int], prev_dirty_set: set, n_addr: int, dt: float) -> dict:
    nd = len(dirty)
    rate = nd / max(dt, 1e-3)
    log_rate = math.log1p(rate)

    if nd == 0 or n_addr == 0:
        return {
            "dirty_pages": 0,
            "rate_pg_s": 0.0,
            "log_rate": 0.0,
            "seq_frac": 0.0,
            "turnover": 0.0,
            "entropy_norm": 0.0,
            "centroid": 0.0,
        }

    s = sorted(set(dirty))
    # Contiguous run fraction (length >= 3)
    in_runs = 0
    cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1] + 1:
            cur += 1
        else:
            if cur >= 3:
                in_runs += cur
            cur = 1
    if cur >= 3:
        in_runs += cur
    seq_frac = in_runs / len(s)

    # Spatial turnover: 1 - Jaccard(cur, prev)
    cur_set = set(s)
    if prev_dirty_set:
        union = len(cur_set | prev_dirty_set)
        inter = len(cur_set & prev_dirty_set)
        turnover = 1.0 - (inter / union if union else 0.0)
    else:
        turnover = 1.0

    # Normalized Shannon entropy across 64 equal address sectors
    bins = {}
    for idx in s:
        b = min(63, (idx * 64) // n_addr)
        bins[b] = bins.get(b, 0) + 1
    h = 0.0
    total = float(len(s))
    for cnt in bins.values():
        p = cnt / total
        h -= p * math.log2(p)
    entropy_norm = h / 6.0  # log2(64) = 6

    centroid = (sum(s) / total) / max(1, n_addr - 1)

    return {
        "dirty_pages": len(s),
        "rate_pg_s": round(rate, 1),
        "log_rate": log_rate,
        "seq_frac": seq_frac,
        "turnover": turnover,
        "entropy_norm": entropy_norm,
        "centroid": centroid,
    }


@dataclass
class SensoryEvent:
    seq: int
    t_sec: float
    frame: int
    kind: str                 # ONSET | CESSATION | HABITUATED | SPATIAL_SHIFT | RHYTHM_CHANGE | NOVELTY
    salience: float           # [0, 1] attenuated by habituation
    uncertainty: float        # [0, 1] higher when sample history is short or noisy
    evidence: dict
    baseline: dict
    note: str


class AfferentTransducer:
    """Online, zero-LLM sensory adaptation & novelty detector."""

    def __init__(self, target: str):
        self.target = target
        self.active = False
        self.idle_streak = 0
        self.active_streak = 0
        self.stable_streak = 0
        self.habituated = False
        self.habituation_gain = 1.0
        self.frame_idx = 0
        self.prev_dirty_set = set()
        self.prev_t: Optional[float] = None
        self.seq = 0
        self.last_event_frame = {
            "SPATIAL_SHIFT": -999,
            "RHYTHM_CHANGE": -999,
            "NOVELTY": -999,
        }

        # Online EWMA baselines & variances (Welford-like exponential smoothing)
        self.alpha = 0.14
        self.n_active_obs = 0
        self.ewma = {
            "log_rate": 0.0,
            "seq_frac": 0.0,
            "entropy_norm": 0.0,
            "turnover": 0.0,
        }
        self.ewvar = {
            "log_rate": 0.5,
            "seq_frac": 0.05,
            "entropy_norm": 0.05,
            "turnover": 0.05,
        }
        self.cusum_pos = 0.0

    def _emit(self, t_sec: float, kind: str, salience: float, uncertainty: float,
              evidence: dict, note: str) -> SensoryEvent:
        self.seq += 1
        base = {k: round(v, 3) for k, v in self.ewma.items()}
        return SensoryEvent(
            seq=self.seq,
            t_sec=round(t_sec, 3),
            frame=self.frame_idx,
            kind=kind,
            salience=round(max(0.0, min(1.0, salience)), 3),
            uncertainty=round(max(0.05, min(0.95, uncertainty)), 3),
            evidence={k: (round(v, 3) if isinstance(v, float) else v) for k, v in evidence.items()},
            baseline=base,
            note=note,
        )

    def _z(self, key: str, val: float, min_std: float) -> float:
        std = max(min_std, math.sqrt(max(0.0, self.ewvar[key])))
        return (val - self.ewma[key]) / std

    def _update_baseline(self, feat: dict, rate_mul: float = 1.0):
        a = min(0.5, self.alpha * rate_mul)
        for k in self.ewma:
            v = feat[k]
            diff = v - self.ewma[k]
            self.ewma[k] += a * diff
            self.ewvar[k] = (1.0 - a) * (self.ewvar[k] + a * diff * diff)
        self.n_active_obs += 1

    def observe(self, t_sec: float, dirty: List[int], n_addr: int,
                minflt_per_s: float = 0.0) -> List[SensoryEvent]:
        dt = 0.066 if self.prev_t is None else max(1e-3, t_sec - self.prev_t)
        self.prev_t = t_sec
        events: List[SensoryEvent] = []

        feat = extract_features(dirty, self.prev_dirty_set, n_addr, dt)
        is_active_now = feat["dirty_pages"] >= 2

        # Epistemic uncertainty shrinks as we accumulate observations
        unc = 0.85 if self.n_active_obs < 4 else max(0.12, 0.72 / math.sqrt(self.n_active_obs + 1.0))

        # --- 1. Hysteretic ONSET / CESSATION ---
        if is_active_now:
            self.idle_streak = 0
            self.active_streak += 1
            if not self.active and self.active_streak >= 1:
                self.active = True
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                events.append(self._emit(
                    t_sec, "ONSET", min(1.0, feat["log_rate"] / 10.0), unc,
                    {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                     "seq_frac": feat["seq_frac"], "entropy_norm": feat["entropy_norm"],
                     "minflt_per_s": round(minflt_per_s, 1)},
                    "Page-write activity emerged from quiescence (cause not inferred)."
                ))
                self._update_baseline(feat, rate_mul=2.2)
                self.prev_dirty_set = set(dirty)
                self.frame_idx += 1
                return events
        else:
            self.active_streak = 0
            self.idle_streak += 1
            if self.active and self.idle_streak >= 3:
                self.active = False
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.cusum_pos = 0.0
                events.append(self._emit(
                    t_sec, "CESSATION", 0.55, max(0.15, unc),
                    {"idle_frames": self.idle_streak, "prev_log_rate": self.ewma["log_rate"]},
                    "Page-write activity subsided across 3 consecutive sweeps."
                ))
            self.prev_dirty_set = set(dirty)
            self.frame_idx += 1
            return events

        # --- 2. Prediction-error residuals against adapted baseline ---
        if self.n_active_obs >= 3:
            z_rate = abs(self._z("log_rate", feat["log_rate"], 0.35))
            z_seq = abs(self._z("seq_frac", feat["seq_frac"], 0.12))
            z_ent = abs(self._z("entropy_norm", feat["entropy_norm"], 0.10))
            d_seq = feat["seq_frac"] - self.ewma["seq_frac"]
            d_ent = feat["entropy_norm"] - self.ewma["entropy_norm"]

            # Residual magnitude combining rate, locality, and entropy
            surprise = max(z_rate * 0.55, z_seq * 0.90, z_ent * 0.85)
            self.cusum_pos = max(0.0, self.cusum_pos + surprise - 1.65)

            # A. RHYTHM_CHANGE: structural shift in sequentiality or spatial entropy
            #    (Even when aggregate write rate / CPU stays flat!)
            if (abs(d_seq) >= 0.32 or abs(d_ent) >= 0.24) and \
               (self.frame_idx - self.last_event_frame["RHYTHM_CHANGE"] >= 8):
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.last_event_frame["RHYTHM_CHANGE"] = self.frame_idx
                events.append(self._emit(
                    t_sec, "RHYTHM_CHANGE",
                    min(1.0, max(abs(d_seq), abs(d_ent)) * 1.4),
                    unc,
                    {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                     "seq_frac": feat["seq_frac"], "d_seq": d_seq,
                     "entropy_norm": feat["entropy_norm"], "d_entropy": d_ent,
                     "minflt_per_s": round(minflt_per_s, 1)},
                    "Access geometry changed (sequentiality/spread) relative to adapted baseline."
                ))
                self._update_baseline(feat, rate_mul=1.8)

            # B. SPATIAL_SHIFT: high working-set turnover with similar aggregate write rate
            elif feat["turnover"] >= 0.78 and self.ewma["turnover"] <= 0.45 and \
                 z_rate < 1.8 and (self.frame_idx - self.last_event_frame["SPATIAL_SHIFT"] >= 8):
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.last_event_frame["SPATIAL_SHIFT"] = self.frame_idx
                events.append(self._emit(
                    t_sec, "SPATIAL_SHIFT",
                    min(1.0, feat["turnover"] * 0.9),
                    unc,
                    {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                     "turnover": feat["turnover"], "centroid": feat["centroid"],
                     "minflt_per_s": round(minflt_per_s, 1)},
                    "Write rate stayed comparable while active page set jumped sharply."
                ))
                self._update_baseline(feat, rate_mul=1.5)

            # C. NOVELTY: sustained CUSUM departure from established behaviour
            elif self.cusum_pos >= 3.2 and (self.frame_idx - self.last_event_frame["NOVELTY"] >= 10):
                sal = min(1.0, (self.cusum_pos / 6.0))
                self.cusum_pos = 0.0
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.last_event_frame["NOVELTY"] = self.frame_idx
                events.append(self._emit(
                    t_sec, "NOVELTY", sal, unc,
                    {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                     "z_rate": round(z_rate, 2), "z_seq": round(z_seq, 2), "z_ent": round(z_ent, 2),
                     "minflt_per_s": round(minflt_per_s, 1)},
                    "Sustained cumulative departure from adapted baseline (CUSUM trigger)."
                ))
                self._update_baseline(feat, rate_mul=1.6)

            else:
                # D. HABITUATION: familiar steady activity recedes from attention
                if surprise < 0.85:
                    self.stable_streak += 1
                    self.habituation_gain = max(0.05, self.habituation_gain * 0.88)
                    if not self.habituated and self.stable_streak >= 14:
                        self.habituated = True
                        events.append(self._emit(
                            t_sec, "HABITUATED", round(self.habituation_gain, 3), max(0.12, unc),
                            {"stable_frames": self.stable_streak, "dirty_pages": feat["dirty_pages"],
                             "seq_frac": feat["seq_frac"], "turnover": feat["turnover"]},
                            "Repeated activity matches prediction; gain attenuated (stream recedes)."
                        ))
                else:
                    self.stable_streak = max(0, self.stable_streak - 2)
                self._update_baseline(feat, rate_mul=1.0)
        else:
            self._update_baseline(feat, rate_mul=1.8)

        self.prev_dirty_set = set(dirty)
        self.frame_idx += 1
        return events


def process_tape(path: str) -> Tuple[dict, List[SensoryEvent]]:
    target, pid, regions, addrs, frames = load_kbtape(path)
    tr = AfferentTransducer(target)
    t0 = time.perf_counter()
    all_events: List[SensoryEvent] = []
    for t_sec, mf, _ms, dirty in frames:
        all_events.extend(tr.observe(t_sec, dirty, len(addrs), mf))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary = {
        "file": os.path.basename(path),
        "target": target,
        "frames": len(frames),
        "pages": len(addrs),
        "events": len(all_events),
        "reduction_pct": round(100.0 * (1.0 - len(all_events) / max(1, len(frames))), 1),
        "process_ms": round(elapsed_ms, 2),
        "event_counts": {},
    }
    for e in all_events:
        summary["event_counts"][e.kind] = summary["event_counts"].get(e.kind, 0) + 1
    return summary, all_events


def main():
    ap = argparse.ArgumentParser(description="Afferent — zero-LLM perceptual event transducer for Kilburn tapes.")
    ap.add_argument("tape", help="Path to a Kilburn .kbtape file")
    ap.add_argument("--summary", action="store_true", help="Print compact summary JSON instead of event stream")
    args = ap.parse_args()

    summary, events = process_tape(args.tape)
    if args.summary:
        print(json.dumps(summary, indent=2))
    else:
        for e in events:
            print(json.dumps(asdict(e)))


if __name__ == "__main__":
    main()
