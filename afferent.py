#!/usr/bin/env python3
"""Afferent v0.2 — The Missing Beat (Strange Instruments Exp. 002).

Zero-LLM, zero-neural, zero-dependency perceptual transducer for Linux
computational observations (Kilburn .kbtape recordings or live /proc/<pid>).

FROZEN DETECTION PARAMETERS (set before running blind suite):
  - ONSET_MIN_PAGES         = 2
  - CESSATION_IDLE_FRAMES   = 3
  - LOCK_MIN_INTERVALS      = 3   (4 bursts)
  - LOCK_MAX_CV             = 0.22
  - MISS_SIGMA_MULT         = 2.6 (floor grace = 0.18 s)
  - BREAK_SIGMA_MULT        = 3.2 (floor grace = 0.22 s)
  - RECOVERY_MATCH_BEATS    = 2
  - SPATIAL_TURNOVER_THR    = 0.78
  - SMALL_SIG_MIN_PAGES     = 4   (adaptive confidence mode requires 2-sweep persistence)
  - FIXED_FLOOR_PAGES       = 16  (ablation mode for comparison)
"""
import argparse
import collections
import ctypes
import fcntl
import json
import math
import os
import resource
import struct
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Frozen Parameters
# ---------------------------------------------------------------------------
FROZEN = {
    "onset_min_pages": 2,
    "cessation_idle_frames": 3,
    "lock_min_intervals": 5,
    "lock_max_cv": 0.18,
    "miss_sigma_mult": 2.6,
    "miss_grace_floor_s": 0.18,
    "break_sigma_mult": 3.2,
    "break_grace_floor_s": 0.22,
    "recovery_match_beats": 2,
    "spatial_turnover_thr": 0.78,
    "spatial_cooldown_frames": 8,
    "rhythm_cooldown_frames": 8,
    "novelty_cooldown_frames": 10,
    "cusum_threshold": 3.2,
    "fixed_floor_pages": 16,
    "adaptive_persist_frames": 2,
}


# ---------------------------------------------------------------------------
# Minimal Kilburn KBT1 v1 tape reader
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
# Compact sensory features (zero neural models)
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

    cur_set = set(s)
    if prev_dirty_set:
        union = len(cur_set | prev_dirty_set)
        inter = len(cur_set & prev_dirty_set)
        turnover = 1.0 - (inter / union if union else 0.0)
    else:
        turnover = 1.0

    bins: Dict[int, int] = {}
    for idx in s:
        b = min(63, (idx * 64) // n_addr)
        bins[b] = bins.get(b, 0) + 1
    h = 0.0
    total = float(len(s))
    for cnt in bins.values():
        p = cnt / total
        h -= p * math.log2(p)
    entropy_norm = h / 6.0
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
    kind: str
    salience: float
    measurement_uncertainty: float      # uncertainty about the raw observation (sample size / page count)
    interpretation_uncertainty: float   # uncertainty about the pattern / expectation (CV / stability)
    evidence: dict
    baseline: dict
    note: str


class AfferentTransducer:
    """Online, zero-LLM sensory adaptation + second-order temporal expectation."""

    def __init__(self, target: str, spatial_mode: str = "adaptive"):
        """spatial_mode: 'adaptive' (confidence + 2-sweep persistence) | 'fixed_floor' (>=16 pg) | 'raw'."""
        self.target = target
        self.spatial_mode = spatial_mode

        self.active = False
        self.idle_streak = 0
        self.pending_spatial_frames = 0
        self.pending_spatial_centroid = None
        self.stable_streak = 0
        self.habituated = False
        self.habituation_gain = 1.0
        self.frame_idx = 0
        self.prev_dirty_set = set()
        self.prev_t: Optional[float] = None
        self.seq = 0
        self.last_event_frame = {"SPATIAL_SHIFT": -999, "RHYTHM_CHANGE": -999, "NOVELTY": -999}

        # First-order EWMA baseline
        self.alpha = 0.14
        self.n_active_obs = 0
        self.ewma = {"log_rate": 0.0, "seq_frac": 0.0, "entropy_norm": 0.0, "turnover": 0.0}
        self.ewvar = {"log_rate": 0.5, "seq_frac": 0.05, "entropy_norm": 0.05, "turnover": 0.05}
        self.cusum_pos = 0.0

        # Second-order temporal expectation (burst inter-onset intervals)
        self.last_onset_t: Optional[float] = None
        self.iois: collections.deque = collections.deque(maxlen=8)
        self.periodic_locked = False
        self.expected_period: float = 0.0
        self.period_std: float = 0.0
        self.period_cv: float = 1.0
        self.disrupted = False          # True after MISSING_BEAT or RHYTHM_BREAK
        self.missed_this_gap = 0
        self.next_expected_t: Optional[float] = None
        self.recovery_matches = 0
        self.last_burst_suppressed = 0

        # Adaptive small-scale spatial shift confirmation state
        self.pending_spatial_frames = 0
        self.pending_spatial_centroid: Optional[float] = None
        self.pending_spatial_dirty = 0
        self.ewma_centroid = 0.0

    def _unc(self, dirty_pages: int, interp_extra: float = 0.0) -> Tuple[float, float]:
        # Measurement uncertainty shrinks with page count & observation history.
        m_unc = max(0.05, min(0.95, 0.55 / math.sqrt(max(1, dirty_pages) / 4.0)
                                    + 0.35 / math.sqrt(self.n_active_obs + 1.0)))
        # Interpretation uncertainty reflects baseline stability / rhythm irregularity.
        i_unc = max(0.08, min(0.95, (self.period_cv if self.periodic_locked else 0.45) * 0.8 + interp_extra))
        return round(m_unc, 3), round(i_unc, 3)

    def _emit(self, t_sec: float, kind: str, salience: float, dirty_pages: int,
              evidence: dict, note: str, interp_extra: float = 0.0) -> SensoryEvent:
        self.seq += 1
        m_unc, i_unc = self._unc(dirty_pages, interp_extra)
        base = {k: round(v, 3) for k, v in self.ewma.items()}
        if self.periodic_locked:
            base["expected_period_s"] = round(self.expected_period, 3)
            base["period_std_s"] = round(self.period_std, 3)
        return SensoryEvent(
            seq=self.seq,
            t_sec=round(t_sec, 3),
            frame=self.frame_idx,
            kind=kind,
            salience=round(max(0.0, min(1.0, salience)), 3),
            measurement_uncertainty=m_unc,
            interpretation_uncertainty=i_unc,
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
        if self.n_active_obs == 0:
            self.ewma_centroid = feat["centroid"]
        else:
            self.ewma_centroid = (1.0 - a) * self.ewma_centroid + a * feat["centroid"]
        self.n_active_obs += 1

    def _compute_ioi_stats(self) -> Tuple[float, float, float]:
        vals = list(self.iois)
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        std = math.sqrt(var)
        cv = std / max(mean, 1e-4)
        return mean, std, cv

    def _handle_burst_onset(self, t_sec: float, feat: dict, events: List[SensoryEvent]):
        """Second-order temporal expectation update on each burst onset."""
        if self.last_onset_t is None:
            self.last_onset_t = t_sec
            return

        ioi = t_sec - self.last_onset_t
        self.last_onset_t = t_sec
        if ioi < 0.08:
            return

        if not self.periodic_locked:
            self.iois.append(ioi)
            if len(self.iois) >= FROZEN["lock_min_intervals"]:
                mean, std, cv = self._compute_ioi_stats()
                if cv <= FROZEN["lock_max_cv"]:
                    self.periodic_locked = True
                    self.expected_period = mean
                    self.period_std = std
                    self.period_cv = cv
                    self.disrupted = False
                    self.missed_this_gap = 0
                    self.next_expected_t = t_sec + mean
                    self.recovery_matches = 0
                    events.append(self._emit(
                        t_sec, "PERIODIC_LOCK", min(1.0, 1.0 - cv), feat["dirty_pages"],
                        {"expected_period_s": mean, "timing_std_s": std, "cv": cv, "intervals": len(self.iois)},
                        "Recurring burst rhythm established; subsequent matching bursts will be suppressed."
                    ))
            return

        # Already locked — check whether this beat matches expectation!
        grace = max(FROZEN["break_grace_floor_s"], FROZEN["break_sigma_mult"] * self.period_std)
        dev = abs(ioi - self.expected_period)
        # Check if it's an exact multiple after a missed beat (on-time recovery!)
        near_multiple = (self.missed_this_gap > 0 and
                         abs(ioi - self.expected_period * (self.missed_this_gap + 1)) <= grace)

        if near_multiple or (self.missed_this_gap > 0 and dev <= grace):
            self.recovery_matches += 1
            self.next_expected_t = t_sec + self.expected_period
            if self.recovery_matches >= FROZEN["recovery_match_beats"] or near_multiple:
                events.append(self._emit(
                    t_sec, "RECOVERY", 0.72, feat["dirty_pages"],
                    {"observed_ioi_s": ioi, "expected_period_s": self.expected_period,
                     "missed_before": self.missed_this_gap},
                    "Established periodic rhythm resumed."
                ))
                self.disrupted = False
                self.missed_this_gap = 0
                self.recovery_matches = 0
            return

        if dev <= grace:
            # Expected beat arrived — suppress ONSET chatter & gently track gradual drift!
            self.last_burst_suppressed += 1
            self.iois.append(ioi)
            # Slow EMA update allows gradual drift tracking without breaking lock
            self.expected_period = 0.88 * self.expected_period + 0.12 * ioi
            _, std, cv = self._compute_ioi_stats()
            self.period_std = max(0.015, 0.85 * self.period_std + 0.15 * std)
            self.period_cv = cv
            self.next_expected_t = t_sec + self.expected_period
            if self.disrupted:
                self.recovery_matches += 1
                if self.recovery_matches >= FROZEN["recovery_match_beats"]:
                    events.append(self._emit(
                        t_sec, "RECOVERY", 0.70, feat["dirty_pages"],
                        {"observed_ioi_s": ioi, "expected_period_s": self.expected_period},
                        "Established periodic rhythm resumed."
                    ))
                    self.disrupted = False
                    self.recovery_matches = 0
        else:
            # Genuine abrupt rhythm break!
            self.disrupted = True
            self.recovery_matches = 0
            self.missed_this_gap = 0
            old_p = self.expected_period
            self.iois.append(ioi)
            events.append(self._emit(
                t_sec, "RHYTHM_BREAK", min(1.0, dev / max(old_p, 0.1)), feat["dirty_pages"],
                {"observed_ioi_s": ioi, "expected_period_s": old_p, "delta_s": ioi - old_p,
                 "timing_std_s": self.period_std},
                "Burst interval departed abruptly from locked rhythm."
            ))
            # Check if the last few intervals already form a new steady rhythm
            if len(self.iois) >= FROZEN["lock_min_intervals"]:
                tail = list(self.iois)[-FROZEN["lock_min_intervals"]:]
                t_mean = sum(tail) / len(tail)
                t_std = math.sqrt(sum((x - t_mean) ** 2 for x in tail) / len(tail))
                t_cv = t_std / max(t_mean, 1e-4)
                if t_cv <= FROZEN["lock_max_cv"]:
                    self.expected_period = t_mean
                    self.period_std = max(0.015, t_std)
                    self.period_cv = t_cv
                    self.next_expected_t = t_sec + t_mean
                else:
                    self.next_expected_t = t_sec + ioi
            else:
                self.next_expected_t = t_sec + ioi

    def observe(self, t_sec: float, dirty: List[int], n_addr: int,
                minflt_per_s: float = 0.0) -> List[SensoryEvent]:
        dt = 0.066 if self.prev_t is None else max(1e-3, t_sec - self.prev_t)
        self.prev_t = t_sec
        events: List[SensoryEvent] = []

        feat = extract_features(dirty, self.prev_dirty_set, n_addr, dt)
        is_active_now = feat["dirty_pages"] >= FROZEN["onset_min_pages"]

        # --- Check for MISSING_BEAT while locked (noticing something that did NOT happen!) ---
        if self.periodic_locked and self.next_expected_t is not None and not is_active_now:
            grace = max(FROZEN["miss_grace_floor_s"], FROZEN["miss_sigma_mult"] * self.period_std)
            if t_sec > self.next_expected_t + grace:
                self.missed_this_gap += 1
                self.disrupted = True
                self.recovery_matches = 0
                overdue = t_sec - self.next_expected_t
                exp_t = self.next_expected_t
                events.append(self._emit(
                    t_sec, "MISSING_BEAT", min(1.0, 0.78 + 0.08 * self.missed_this_gap), 0,
                    {"expected_t_s": exp_t, "overdue_s": overdue, "expected_period_s": self.expected_period,
                     "timing_std_s": self.period_std, "missed_count": self.missed_this_gap},
                    "Expected activity burst failed to arrive within timing window (absence event).",
                    interp_extra=0.05
                ))
                self.next_expected_t += self.expected_period

        # --- 1. Hysteretic ONSET / CESSATION (suppressed while locked to matching periodic rhythm!) ---
        if is_active_now:
            self.idle_streak = 0
            if not self.active:
                self.active = True
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                was_locked = self.periodic_locked
                self._handle_burst_onset(t_sec, feat, events)
                if not was_locked:
                    events.append(self._emit(
                        t_sec, "ONSET", min(1.0, feat["log_rate"] / 10.0), feat["dirty_pages"],
                        {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                         "seq_frac": feat["seq_frac"], "entropy_norm": feat["entropy_norm"],
                         "minflt_per_s": round(minflt_per_s, 1)},
                        "Page-write activity emerged from quiescence (cause not inferred)."
                    ))
                self._update_baseline(feat, rate_mul=2.0)
                self.prev_dirty_set = set(dirty)
                self.frame_idx += 1
                return events
        else:
            self.idle_streak += 1
            self.pending_spatial_frames = 0
            if self.active and self.idle_streak >= FROZEN["cessation_idle_frames"]:
                self.active = False
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.cusum_pos = 0.0
                if not self.periodic_locked:
                    events.append(self._emit(
                        t_sec, "CESSATION", 0.55, 0,
                        {"idle_frames": self.idle_streak, "prev_log_rate": self.ewma["log_rate"]},
                        "Page-write activity subsided across 3 consecutive sweeps."
                    ))
            self.prev_dirty_set = set(dirty)
            self.frame_idx += 1
            return events

        # First check any pending small-scale spatial shift confirmation:
        # Did the new displaced centroid STAY away from baseline on the next sweep?
        if self.pending_spatial_frames > 0 and self.pending_spatial_centroid is not None:
            if abs(feat["centroid"] - self.ewma_centroid) >= 0.08 and feat["dirty_pages"] >= 4:
                self.pending_spatial_frames += 1
                if self.pending_spatial_frames >= FROZEN["adaptive_persist_frames"]:
                    sal = min(1.0, 0.85 * math.log1p(feat["dirty_pages"]) / math.log1p(16.0))
                    self.pending_spatial_frames = 0
                    self.pending_spatial_centroid = None
                    self.last_event_frame["SPATIAL_SHIFT"] = self.frame_idx
                    events.append(self._emit(
                        t_sec, "SPATIAL_SHIFT", sal, feat["dirty_pages"],
                        {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                         "centroid": feat["centroid"], "prev_centroid": round(self.ewma_centroid, 3),
                         "spatial_mode": self.spatial_mode, "confirmed_sweeps": 2},
                        "Small persistent working-set displacement confirmed across 2 sweeps.",
                        interp_extra=0.14
                    ))
                    self.ewma_centroid = feat["centroid"]
                    self._update_baseline(feat, rate_mul=1.5)
                    self.prev_dirty_set = set(dirty)
                    self.frame_idx += 1
                    return events
            else:
                self.pending_spatial_frames = 0
                self.pending_spatial_centroid = None

        # --- 2. Prediction-error residuals while continuously active ---
        if self.n_active_obs >= 3:
            z_rate = abs(self._z("log_rate", feat["log_rate"], 0.35))
            z_seq = abs(self._z("seq_frac", feat["seq_frac"], 0.12))
            z_ent = abs(self._z("entropy_norm", feat["entropy_norm"], 0.10))
            d_seq = feat["seq_frac"] - self.ewma["seq_frac"]
            d_ent = feat["entropy_norm"] - self.ewma["entropy_norm"]

            surprise = max(z_rate * 0.55, z_seq * 0.90, z_ent * 0.85)
            self.cusum_pos = max(0.0, self.cusum_pos + surprise - 1.65)

            # A. RHYTHM_CHANGE (access geometry shift, even at constant write rate!)
            if (abs(d_seq) >= 0.32 or abs(d_ent) >= 0.24) and \
               (self.frame_idx - self.last_event_frame["RHYTHM_CHANGE"] >= FROZEN["rhythm_cooldown_frames"]):
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.last_event_frame["RHYTHM_CHANGE"] = self.frame_idx
                events.append(self._emit(
                    t_sec, "RHYTHM_CHANGE",
                    min(1.0, max(abs(d_seq), abs(d_ent)) * 1.4), feat["dirty_pages"],
                    {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                     "seq_frac": feat["seq_frac"], "d_seq": d_seq,
                     "entropy_norm": feat["entropy_norm"], "d_entropy": d_ent,
                     "minflt_per_s": round(minflt_per_s, 1)},
                    "Access geometry changed (sequentiality/spread) relative to adapted baseline."
                ))
                self._update_baseline(feat, rate_mul=1.8)

            # B. SPATIAL_SHIFT — compare adaptive confidence vs fixed minimum-page threshold
            elif feat["turnover"] >= FROZEN["spatial_turnover_thr"] and \
                 self.ewma["turnover"] <= 0.45 and \
                 z_rate < 1.8 and \
                 (self.frame_idx - self.last_event_frame["SPATIAL_SHIFT"] >= FROZEN["spatial_cooldown_frames"]):
                fire_spatial = False
                sal = min(1.0, feat["turnover"] * 0.9)
                interp_extra = 0.0
                if self.spatial_mode == "raw":
                    fire_spatial = True
                elif self.spatial_mode == "fixed_floor":
                    fire_spatial = (feat["dirty_pages"] >= FROZEN["fixed_floor_pages"])
                else:
                    # Adaptive confidence weighting: large shifts fire immediately;
                    # small shifts (< 16 pg) wait to confirm displacement persists on the next sweep!
                    if feat["dirty_pages"] >= FROZEN["fixed_floor_pages"]:
                        fire_spatial = True
                    else:
                        self.pending_spatial_frames = 1
                        self.pending_spatial_centroid = feat["centroid"]
                        self.pending_spatial_dirty = feat["dirty_pages"]
                if fire_spatial:
                    self.pending_spatial_frames = 0
                    self.habituated = False
                    self.habituation_gain = 1.0
                    self.stable_streak = 0
                    self.last_event_frame["SPATIAL_SHIFT"] = self.frame_idx
                    events.append(self._emit(
                        t_sec, "SPATIAL_SHIFT", sal, feat["dirty_pages"],
                        {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                         "turnover": feat["turnover"], "centroid": feat["centroid"],
                         "spatial_mode": self.spatial_mode, "minflt_per_s": round(minflt_per_s, 1)},
                        "Working set shifted while write rate stayed comparable.",
                        interp_extra=interp_extra
                    ))
                    self._update_baseline(feat, rate_mul=1.5)
                    self.ewma_centroid = feat["centroid"]
            else:
                self.pending_spatial_frames = 0
                if self.cusum_pos >= FROZEN["cusum_threshold"] and \
                   (self.frame_idx - self.last_event_frame["NOVELTY"] >= FROZEN["novelty_cooldown_frames"]):
                    sal = min(1.0, self.cusum_pos / 6.0)
                    self.cusum_pos = 0.0
                    self.habituated = False
                    self.habituation_gain = 1.0
                    self.stable_streak = 0
                    self.last_event_frame["NOVELTY"] = self.frame_idx
                    events.append(self._emit(
                        t_sec, "NOVELTY", sal, feat["dirty_pages"],
                        {"dirty_pages": feat["dirty_pages"], "rate_pg_s": feat["rate_pg_s"],
                         "z_rate": round(z_rate, 2), "z_seq": round(z_seq, 2), "z_ent": round(z_ent, 2),
                         "minflt_per_s": round(minflt_per_s, 1)},
                        "Sustained cumulative departure from adapted baseline (CUSUM trigger)."
                    ))
                    self._update_baseline(feat, rate_mul=1.6)
                else:
                    if surprise < 0.85:
                        self.stable_streak += 1
                        self.habituation_gain = max(0.05, self.habituation_gain * 0.88)
                        if not self.habituated and self.stable_streak >= 14:
                            self.habituated = True
                            events.append(self._emit(
                                t_sec, "HABITUATED", round(self.habituation_gain, 3), feat["dirty_pages"],
                                {"stable_frames": self.stable_streak, "dirty_pages": feat["dirty_pages"],
                                 "seq_frac": feat["seq_frac"], "turnover": feat["turnover"]},
                                "Repeated activity matches prediction; gain attenuated."
                            ))
                    else:
                        self.stable_streak = max(0, self.stable_streak - 2)
                    self._update_baseline(feat, rate_mul=1.0)
        else:
            self._update_baseline(feat, rate_mul=1.8)
            self.ewma_centroid = feat["centroid"]

        self.prev_dirty_set = set(dirty)
        self.frame_idx += 1
        return events


def process_tape(path: str, spatial_mode: str = "adaptive") -> Tuple[dict, List[SensoryEvent]]:
    target, pid, regions, addrs, frames = load_kbtape(path)
    tr = AfferentTransducer(target, spatial_mode=spatial_mode)
    t0 = time.perf_counter()
    all_events: List[SensoryEvent] = []
    for t_sec, mf, _ms, dirty in frames:
        all_events.extend(tr.observe(t_sec, dirty, len(addrs), mf))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    counts: Dict[str, int] = {}
    for e in all_events:
        counts[e.kind] = counts.get(e.kind, 0) + 1
    return {
        "file": os.path.basename(path),
        "target": target,
        "frames": len(frames),
        "pages": len(addrs),
        "events": len(all_events),
        "suppressed_bursts": tr.last_burst_suppressed,
        "reduction_pct": round(100.0 * (1.0 - len(all_events) / max(1, len(frames))), 1),
        "process_ms": round(elapsed_ms, 2),
        "event_counts": counts,
    }, all_events


# ---------------------------------------------------------------------------
# Minimal headless live /proc/<pid> soft-dirty observer (no GUI needed!)
# ---------------------------------------------------------------------------
def _parse_rw_vmas(pid: int, max_pages: int = 16384) -> Tuple[List[int], int]:
    """Return list of mapped writable 4 KiB page start addresses (bounded)."""
    addrs: List[int] = []
    with open(f"/proc/{pid}/maps", "r") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2 or "w" not in parts[1]:
                continue
            s_hex, e_hex = parts[0].split("-")
            s, e = int(s_hex, 16), int(e_hex, 16)
            np = (e - s) // 4096
            for k in range(np):
                addrs.append(s + k * 4096)
                if len(addrs) >= max_pages:
                    return addrs, len(addrs)
    return addrs, len(addrs)


def live_observe(pid: int, duration_s: float = 8.0, hz: float = 15.0,
                 spatial_mode: str = "adaptive") -> Tuple[dict, List[SensoryEvent]]:
    """Headless soft-dirty live observation via /proc/<pid>/pagemap + clear_refs."""
    clear_path = f"/proc/{pid}/clear_refs"
    pm_path = f"/proc/{pid}/pagemap"
    with open(clear_path, "w") as cf:
        cf.write("4\n")

    t_start = time.monotonic()
    tr = AfferentTransducer(f"pid:{pid}", spatial_mode=spatial_mode)
    events: List[SensoryEvent] = []
    scan_ms: List[float] = []
    frames = 0
    interval = 1.0 / max(1.0, hz)

    # Read VMA ranges once (compact writable regions)
    ranges: List[Tuple[int, int, int]] = []  # (start_pfn_idx, count, base_idx)
    total_pages = 0
    with open(f"/proc/{pid}/maps", "r") as mf:
        for line in mf:
            parts = line.split()
            if len(parts) < 2 or "w" not in parts[1]:
                continue
            s_hex, e_hex = parts[0].split("-")
            s, e = int(s_hex, 16), int(e_hex, 16)
            np = (e - s) // 4096
            if np > 8192:
                continue
            ranges.append((s // 4096, np, total_pages))
            total_pages += np
            if total_pages >= 20000:
                break

    with open(pm_path, "rb", buffering=0) as pmf:
        while True:
            t_now = time.monotonic() - t_start
            if t_now >= duration_s:
                break
            ts0 = time.perf_counter()
            dirty: List[int] = []
            try:
                for pfn_off, np, base in ranges:
                    pmf.seek(pfn_off * 8)
                    buf = pmf.read(np * 8)
                    for k in range(len(buf) // 8):
                        (entry,) = struct.unpack_from("<Q", buf, k * 8)
                        # bit 55 = soft-dirty, bit 63 = present
                        if (entry & (1 << 55)) and (entry & (1 << 63)):
                            dirty.append(base + k)
                with open(clear_path, "w") as cf:
                    cf.write("4\n")
            except (ProcessLookupError, FileNotFoundError, OSError):
                break
            scan_ms.append((time.perf_counter() - ts0) * 1000.0)
            evs = tr.observe(t_now, dirty, max(1, total_pages))
            for e in evs:
                print(json.dumps(asdict(e)), flush=True)
            events.extend(evs)
            frames += 1
            time.sleep(max(0.0, interval - (time.monotonic() - t_start - t_now)))

    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": pid,
        "frames": frames,
        "tracked_pages": total_pages,
        "events": len(events),
        "avg_scan_ms": round(sum(scan_ms) / max(1, len(scan_ms)), 2),
        "max_scan_ms": round(max(scan_ms, default=0.0), 2),
        "max_rss_mib": round(ru.ru_maxrss / 1024.0, 1),
    }, events


def main():
    ap = argparse.ArgumentParser(description="Afferent v0.2 — temporal expectation & missing-beat sensor.")
    ap.add_argument("tape", nargs="?", help="Path to Kilburn .kbtape file")
    ap.add_argument("--live-pid", type=int, help="Observe a live PID headlessly via /proc/<pid>/pagemap")
    ap.add_argument("--duration", type=float, default=8.0, help="Live observation duration in seconds")
    ap.add_argument("--spatial-mode", choices=["adaptive", "fixed_floor", "raw"], default="adaptive")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.live_pid:
        stats, _ = live_observe(args.live_pid, args.duration, spatial_mode=args.spatial_mode)
        if args.summary:
            print(json.dumps(stats, indent=2))
        return

    if not args.tape:
        ap.error("Provide a .kbtape path or --live-pid <PID>")
    summary, events = process_tape(args.tape, spatial_mode=args.spatial_mode)
    if args.summary:
        print(json.dumps(summary, indent=2))
    else:
        for e in events:
            print(json.dumps(asdict(e)))


if __name__ == "__main__":
    main()
