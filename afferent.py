#!/usr/bin/env python3
"""Afferent v0.4 — Less Is More (Strange Instruments Exp. 004 / v0.1.0-alpha.1).

Minimal, zero-dependency, non-neural perceptual transducer for Linux 4 KiB
page-write observations (Kilburn .kbtape recordings or live /proc/<pid>).

FROZEN PARAMETERS (do not tune against the independent test corpus):
  - BG_WINDOW                 = 45 sweeps (~3 s at 15 Hz)
  - BG_MAD_MULT               = 3.5 (floor delta = 6 pages, floor abs = 4 pages)
  - LONG_WINDOW               = 180 sweeps (gradual background drift check)
  - LOCK_MIN_INTERVALS        = 5   (provisional candidate)
  - LOCK_CONFIRM_BEATS        = 3   (consecutive matching beats to establish)
  - LOCK_MAX_CV               = 0.16
  - MISS_SIGMA_MULT           = 2.6 (floor grace = 0.18 s)
  - BREAK_SIGMA_MULT          = 3.0 (floor grace = 0.16 s)
  - PERM_CESSATION_MISSES     = 3
  - SPATIAL_TURNOVER_THR      = 0.78 (decoupled from burst detection)
  - ADAPTIVE_PERSIST_FRAMES   = 2
  - EXAM_WINDOW_FRAMES        = 12
"""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
import resource
import statistics
import struct
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

VERSION = "0.1.0-alpha.2"

FROZEN = {
    "bg_window": 45,
    "bg_mad_mult": 3.5,
    "bg_floor_delta": 6.0,
    "bg_floor_abs": 4.0,
    "long_window": 180,
    "drift_min_frames": 35,
    "drift_ratio_thr": 1.65,
    "cessation_idle_frames": 3,
    "lock_min_intervals": 5,
    "lock_confirm_beats": 3,
    "lock_max_cv": 0.16,
    "lock_confirm_tol_frac": 0.22,
    "lock_confirm_tol_floor_s": 0.10,
    "miss_sigma_mult": 2.6,
    "miss_grace_floor_s": 0.18,
    "break_sigma_mult": 3.0,
    "break_grace_floor_s": 0.16,
    "perm_cessation_misses": 3,
    "spatial_turnover_thr": 0.78,
    "spatial_min_pages": 4,
    "spatial_cooldown_frames": 8,
    "rhythm_cooldown_frames": 8,
    "novelty_cooldown_frames": 10,
    "cusum_threshold": 3.2,
    "fixed_floor_pages": 16,
    "adaptive_persist_frames": 2,
    "exam_window_frames": 12,
}


def frozen_config_hash() -> str:
    payload = json.dumps(FROZEN, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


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
    measurement_uncertainty: float
    interpretation_uncertainty: float
    evidence: dict
    baseline: dict
    note: str
    ev_id: str = ""
    source: str = ""

    def to_signal(self) -> dict:
        """Level 1 — compact perceptual signal (no verbose prose)."""
        conf = round(max(0.0, min(1.0, 1.0 - max(self.measurement_uncertainty, self.interpretation_uncertainty))), 2)
        return {
            "id": self.ev_id or f"ev-{self.seq:04d}",
            "src": self.source,
            "t": self.t_sec,
            "k": self.kind,
            "c": conf,
            "s": self.salience,
        }

    def to_evidence(self) -> dict:
        """Level 2 — structured supporting measurements retrieved on demand."""
        return {
            "id": self.ev_id or f"ev-{self.seq:04d}",
            "src": self.source,
            "t": self.t_sec,
            "frame": self.frame,
            "k": self.kind,
            "m_unc": self.measurement_uncertainty,
            "i_unc": self.interpretation_uncertainty,
            "evidence": self.evidence,
            "baseline": self.baseline,
        }


class EvidenceStore:
    """Bounded on-demand store for progressive disclosure (Evidence & Examination)."""

    def __init__(self, max_events: int = 512):
        self._max_events = max_events
        self._order: collections.deque = collections.deque()
        self._evidence: Dict[str, dict] = {}
        self._windows: Dict[str, List[dict]] = {}

    def record(self, ev: SensoryEvent, window: List[dict]):
        eid = ev.ev_id or f"ev-{ev.seq:04d}"
        if len(self._order) >= self._max_events:
            old = self._order.popleft()
            self._evidence.pop(old, None)
            self._windows.pop(old, None)
        self._order.append(eid)
        self._evidence[eid] = ev.to_evidence()
        self._windows[eid] = list(window)

    def get_evidence(self, ev_id: str) -> Optional[dict]:
        return self._evidence.get(ev_id)

    def get_window(self, ev_id: str) -> Optional[List[dict]]:
        """Level 3 — underlying observation window around an event."""
        return self._windows.get(ev_id)


class AfferentTransducer:
    """Online, zero-LLM sensory adaptation with decoupled spatial sensing,
    provisional->established periodic locking, and progressive disclosure."""

    def __init__(self, target: str, spatial_mode: str = "adaptive",
                 store: Optional[EvidenceStore] = None):
        self.target = target
        self.spatial_mode = spatial_mode
        self.store = store if store is not None else EvidenceStore()
        self.exam_ring: collections.deque = collections.deque(maxlen=FROZEN["exam_window_frames"])

        # Adaptive robust background estimator (median + k*MAD)
        self.bg_window: collections.deque = collections.deque(maxlen=FROZEN["bg_window"])
        self.long_window: collections.deque = collections.deque(maxlen=FROZEN["long_window"])
        self.bg_median = 0.0
        self.bg_mad = 0.0
        self.burst_thr = FROZEN["bg_floor_abs"]
        self.initial_bg_ref: Optional[float] = None
        self.drift_emitted = False

        # Activity state
        self.active = False
        self.idle_streak = 0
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
        self.ewma_centroid = 0.0
        self.cusum_pos = 0.0

        # Decoupled spatial turnover tracker (works even at constant background rate!)
        self.sp_n_obs = 0
        self.sp_ewma_turnover = 0.0
        self.sp_ewma_centroid = 0.0
        self.sp_ewma_log_rate = 0.0

        # Second-order temporal expectation: provisional -> established lock
        self.last_onset_t: Optional[float] = None
        self.iois: collections.deque = collections.deque(maxlen=8)
        self.periodic_locked = False
        self.lock_stage = "unlocked"  # "unlocked" | "provisional" | "established"
        self.provisional_period = 0.0
        self.provisional_std = 0.0
        self.provisional_cv = 1.0
        self.provisional_confirm_count = 0
        self.provisional_rejects = 0
        self.expected_period = 0.0
        self.period_std = 0.0
        self.period_cv = 1.0
        self.next_expected_t: Optional[float] = None
        self.missed_this_gap = 0
        self.permanently_ceased = False
        self.suppressed_bursts = 0
        self.lock_violations = 0
        self.auto_delocks = 0

        # Explicit competing-hypothesis state when a gap or anomalous interval occurs
        self.pending_ambig = False
        self.ambig_candidate_ioi = 0.0
        self.ambig_missed_before = 0
        self.ambig_started_t = 0.0

        # Adaptive small-scale spatial shift confirmation
        self.pending_spatial_frames = 0
        self.pending_spatial_centroid: Optional[float] = None

    def _unc(self, dirty_pages: int, interp_extra: float = 0.0) -> Tuple[float, float]:
        m_unc = max(0.05, min(0.95, 0.55 / math.sqrt(max(1, dirty_pages) / 4.0)
                                    + 0.35 / math.sqrt(self.n_active_obs + 1.0)))
        i_unc = max(0.08, min(0.95, (self.period_cv if self.periodic_locked else 0.45) * 0.8 + interp_extra))
        return round(m_unc, 3), round(i_unc, 3)

    def _emit(self, t_sec: float, kind: str, salience: float, dirty_pages: int,
              evidence: dict, note: str, interp_extra: float = 0.0) -> SensoryEvent:
        self.seq += 1
        m_unc, i_unc = self._unc(dirty_pages, interp_extra)
        base = {k: round(v, 3) for k, v in self.ewma.items()}
        base["bg_median_pg"] = round(self.bg_median, 1)
        base["bg_mad_pg"] = round(self.bg_mad, 1)
        base["burst_thr_pg"] = round(self.burst_thr, 1)
        if self.periodic_locked:
            base["expected_period_s"] = round(self.expected_period, 3)
            base["period_std_s"] = round(self.period_std, 3)
        ev = SensoryEvent(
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
            ev_id=f"ev-{self.seq:04d}",
            source=self.target,
        )
        self.store.record(ev, list(self.exam_ring))
        return ev

    def _update_background(self, dirty_pages: int, t_sec: float, events: List[SensoryEvent]):
        """Robust median + k*MAD background estimation that refuses to swallow genuine bursts
        while tracking slow sustained drift via a secondary long window."""
        self.long_window.append(dirty_pages)

        if len(self.bg_window) < 6:
            # Cold-start: seed conservatively from lowest observed values so early bursts don't poison baseline.
            self.bg_window.append(dirty_pages)
        else:
            # Only feed frames within bg_med + 2.0*mad (or lower) into background so periodic bursts stay visible!
            cap = self.bg_median + max(4.0, 2.0 * self.bg_mad)
            if dirty_pages <= cap:
                self.bg_window.append(dirty_pages)
            else:
                # Tiny slow trickle prevents permanent lock-out if the true background jumps permanently.
                self.bg_window.append(min(dirty_pages, cap + 1.0))

        # Use lower-half-friendly median so a 20-30% duty cycle burst stays cleanly above threshold
        vals = sorted(self.bg_window)
        med = statistics.median(vals)
        abs_devs = [abs(v - med) for v in vals]
        mad = 1.4826 * statistics.median(abs_devs)
        self.bg_median = med
        self.bg_mad = mad
        self.burst_thr = max(
            FROZEN["bg_floor_abs"],
            med + max(FROZEN["bg_floor_delta"], FROZEN["bg_mad_mult"] * mad),
        )

        # Gradual sustained background drift check (prevents silent adaptation from hiding real growth!)
        if len(self.long_window) >= FROZEN["drift_min_frames"]:
            l_vals = list(self.long_window)
            first_q = statistics.median(l_vals[: len(l_vals) // 3])
            last_q = statistics.median(l_vals[-len(l_vals) // 3 :])
            if self.initial_bg_ref is None:
                self.initial_bg_ref = first_q
            if not self.drift_emitted and last_q >= max(self.initial_bg_ref + 8.0, self.initial_bg_ref * FROZEN["drift_ratio_thr"]):
                self.drift_emitted = True
                events.append(self._emit(
                    t_sec, "DRIFT", min(1.0, (last_q - self.initial_bg_ref) / max(10.0, self.initial_bg_ref)),
                    dirty_pages,
                    {"initial_bg_pg": round(self.initial_bg_ref, 1), "recent_bg_pg": round(last_q, 1),
                     "ratio": round(last_q / max(1.0, self.initial_bg_ref), 2)},
                    "Sustained gradual upward drift in background dirty-page activity.",
                    interp_extra=0.10
                ))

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

    def _ioi_stats(self, vals: List[float]) -> Tuple[float, float, float]:
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        std = math.sqrt(var)
        cv = std / max(mean, 1e-4)
        return mean, std, cv

    def _handle_burst_onset(self, t_sec: float, feat: dict, events: List[SensoryEvent]):
        if self.last_onset_t is None:
            self.last_onset_t = t_sec
            return

        ioi = t_sec - self.last_onset_t
        self.last_onset_t = t_sec
        if ioi < 0.08:
            return

        # Re-awaken after permanent cessation cleanly
        if self.permanently_ceased:
            self.permanently_ceased = False
            self.periodic_locked = False
            self.lock_stage = "unlocked"
            self.provisional_confirm_count = 0
            self.pending_ambig = False
            self.iois.clear()
            self.iois.append(ioi)
            events.append(self._emit(
                t_sec, "ONSET", min(1.0, feat["log_rate"] / 10.0), feat["dirty_pages"],
                {"dirty_pages": feat["dirty_pages"], "after_permanent_cessation": True},
                "Activity resumed after extended cessation; rhythm model reset."
            ))
            return

        if not self.periodic_locked:
            if self.lock_stage == "provisional":
                tol = max(FROZEN["lock_confirm_tol_floor_s"],
                          FROZEN["lock_confirm_tol_frac"] * self.provisional_period)
                if abs(ioi - self.provisional_period) <= tol:
                    self.iois.append(ioi)
                    self.provisional_confirm_count += 1
                    mean, std, cv = self._ioi_stats(list(self.iois))
                    self.provisional_period = mean
                    self.provisional_std = max(0.015, std)
                    self.provisional_cv = cv
                    if self.provisional_confirm_count >= FROZEN["lock_confirm_beats"]:
                        self.periodic_locked = True
                        self.lock_stage = "established"
                        self.expected_period = mean
                        self.period_std = max(0.015, std)
                        self.period_cv = cv
                        self.missed_this_gap = 0
                        self.lock_violations = 0
                        self.pending_ambig = False
                        self.next_expected_t = t_sec + mean
                        events.append(self._emit(
                            t_sec, "PERIODIC_LOCK", min(1.0, 1.0 - cv), feat["dirty_pages"],
                            {"expected_period_s": mean, "timing_std_s": std, "cv": cv,
                             "intervals": len(self.iois), "confirmed_beats": self.provisional_confirm_count},
                            "Recurring burst rhythm established after provisional confirmation."
                        ))
                else:
                    # Reject accidental low-CV window silently — no false lock!
                    self.lock_stage = "unlocked"
                    self.provisional_confirm_count = 0
                    self.provisional_rejects += 1
                    self.iois.append(ioi)
                return

            self.iois.append(ioi)
            if len(self.iois) >= FROZEN["lock_min_intervals"]:
                mean, std, cv = self._ioi_stats(list(self.iois))
                if cv <= FROZEN["lock_max_cv"]:
                    self.lock_stage = "provisional"
                    self.provisional_period = mean
                    self.provisional_std = max(0.015, std)
                    self.provisional_cv = cv
                    self.provisional_confirm_count = 0
            return

        grace = max(FROZEN["break_grace_floor_s"], FROZEN["break_sigma_mult"] * self.period_std)
        dev = abs(ioi - self.expected_period)

        # --- Resolve competing hypotheses if currently ambiguous! ---
        if self.pending_ambig:
            matches_old = abs(ioi - self.expected_period) <= grace
            matches_new = abs(ioi - self.ambig_candidate_ioi) <= max(0.14, 0.22 * self.ambig_candidate_ioi)

            if matches_old:
                events.append(self._emit(
                    t_sec, "RECOVERY", 0.78, feat["dirty_pages"],
                    {"resolved_from": "temporary_interruption", "observed_ioi_s": ioi,
                     "expected_period_s": self.expected_period, "missed_before": self.ambig_missed_before},
                    "Competing hypotheses resolved: original rhythm resumed after temporary interruption."
                ))
                self.pending_ambig = False
                self.missed_this_gap = 0
                self.next_expected_t = t_sec + self.expected_period
                return

            if matches_new:
                old_p = self.expected_period
                new_p = 0.5 * (self.ambig_candidate_ioi + ioi)
                ratio = new_p / max(old_p, 1e-4)
                subtype = ("period_doubling" if 1.75 <= ratio <= 2.25
                           else ("period_halving" if 0.42 <= ratio <= 0.58 else "period_shift"))
                events.append(self._emit(
                    t_sec, "RHYTHM_BREAK", min(1.0, abs(new_p - old_p) / max(old_p, 0.1)),
                    feat["dirty_pages"],
                    {"resolved_from": subtype, "old_period_s": old_p, "new_period_s": new_p,
                     "ratio": ratio, "confirmed_intervals": 2},
                    f"Competing hypotheses resolved: sustained {subtype} confirmed across 2 beats."
                ))
                self.lock_violations += 1
                if self.lock_violations >= 2:
                    self.periodic_locked = False
                    self.lock_stage = "unlocked"
                    self.provisional_confirm_count = 0
                    self.iois.clear()
                    self.pending_ambig = False
                    self.missed_this_gap = 0
                    self.lock_violations = 0
                    self.auto_delocks += 1
                    self.next_expected_t = None
                else:
                    self.expected_period = new_p
                    self.period_std = max(0.02, abs(ioi - self.ambig_candidate_ioi) * 0.5)
                    self.period_cv = self.period_std / max(new_p, 1e-4)
                    self.iois.clear()
                    self.iois.extend([self.ambig_candidate_ioi, ioi])
                    self.pending_ambig = False
                    self.missed_this_gap = 0
                    self.next_expected_t = t_sec + new_p
                return

            # Still ambiguous — update candidate
            self.ambig_candidate_ioi = ioi
            self.next_expected_t = t_sec + max(self.expected_period, ioi)
            return

        # --- Locked & NOT ambiguous ---
        if dev <= grace:
            # Beat arrived on schedule — suppress chatter & gently track gradual drift!
            self.suppressed_bursts += 1
            self.iois.append(ioi)
            self.expected_period = 0.88 * self.expected_period + 0.12 * ioi
            _, std, cv = self._ioi_stats(list(self.iois))
            self.period_std = max(0.015, 0.85 * self.period_std + 0.15 * std)
            self.period_cv = cv
            self.missed_this_gap = 0
            self.lock_violations = max(0, self.lock_violations - 1)
            self.next_expected_t = t_sec + self.expected_period
            return

        # Anomalous interval (either missing-beat recovery OR sudden period doubling/halving/shift!)
        # Enter explicit competing-hypothesis state instead of guessing prematurely!
        ratio = ioi / max(self.expected_period, 1e-4)
        self.pending_ambig = True
        self.ambig_candidate_ioi = ioi
        self.ambig_missed_before = self.missed_this_gap
        self.ambig_started_t = t_sec
        self.missed_this_gap = 0
        self.next_expected_t = t_sec + max(self.expected_period, ioi)
        hyps = ["temporary_interruption", "period_doubling" if 1.75 <= ratio <= 2.25
                else ("period_halving" if 0.42 <= ratio <= 0.58 else "period_change")]
        events.append(self._emit(
            t_sec, "AMBIGUOUS_GAP", 0.68, feat["dirty_pages"],
            {"observed_ioi_s": ioi, "expected_period_s": self.expected_period,
             "ratio": ratio, "hypotheses": hyps},
            "Interval departed from locked rhythm; awaiting next beat to distinguish interruption vs period change.",
            interp_extra=0.35
        ))

    def _check_spatial_turnover(self, t_sec: float, feat: dict, minflt_per_s: float,
                                events: List[SensoryEvent]) -> bool:
        """Decoupled spatial turnover detection — runs regardless of burst_thr so
        constant-rate working-set shifts remain perceptible."""
        nd = feat["dirty_pages"]
        if nd < FROZEN["spatial_min_pages"]:
            self.pending_spatial_frames = 0
            self.pending_spatial_centroid = None
            return False

        # Pending small-scale spatial shift confirmation
        if self.pending_spatial_frames > 0 and self.pending_spatial_centroid is not None:
            if abs(feat["centroid"] - self.sp_ewma_centroid) >= 0.08:
                self.pending_spatial_frames += 1
                if self.pending_spatial_frames >= FROZEN["adaptive_persist_frames"]:
                    sal = min(1.0, 0.85 * math.log1p(nd) / math.log1p(16.0))
                    self.pending_spatial_frames = 0
                    self.pending_spatial_centroid = None
                    self.last_event_frame["SPATIAL_SHIFT"] = self.frame_idx
                    events.append(self._emit(
                        t_sec, "SPATIAL_SHIFT", sal, nd,
                        {"dirty_pages": nd, "rate_pg_s": feat["rate_pg_s"],
                         "centroid": feat["centroid"], "prev_centroid": round(self.sp_ewma_centroid, 3),
                         "spatial_mode": self.spatial_mode, "confirmed_sweeps": 2},
                        "Small persistent working-set displacement confirmed across 2 sweeps.",
                        interp_extra=0.14
                    ))
                    self.sp_ewma_centroid = 0.7 * self.sp_ewma_centroid + 0.3 * feat["centroid"]
                    self.sp_ewma_turnover = 0.7 * self.sp_ewma_turnover + 0.3 * feat["turnover"]
                    return True
            else:
                self.pending_spatial_frames = 0
                self.pending_spatial_centroid = None

        emitted = False
        if self.sp_n_obs >= 3:
            rate_stable = abs(feat["log_rate"] - self.sp_ewma_log_rate) < 0.70
            if (feat["turnover"] >= FROZEN["spatial_turnover_thr"]
                    and self.sp_ewma_turnover <= 0.45
                    and rate_stable
                    and (self.frame_idx - self.last_event_frame["SPATIAL_SHIFT"] >= FROZEN["spatial_cooldown_frames"])):
                fire_spatial = False
                sal = min(1.0, feat["turnover"] * 0.9)
                if self.spatial_mode == "raw":
                    fire_spatial = True
                elif self.spatial_mode == "fixed_floor":
                    fire_spatial = (nd >= FROZEN["fixed_floor_pages"])
                else:
                    if nd >= FROZEN["fixed_floor_pages"]:
                        fire_spatial = True
                    else:
                        self.pending_spatial_frames = 1
                        self.pending_spatial_centroid = feat["centroid"]
                if fire_spatial:
                    self.habituated = False
                    self.habituation_gain = 1.0
                    self.stable_streak = 0
                    self.last_event_frame["SPATIAL_SHIFT"] = self.frame_idx
                    events.append(self._emit(
                        t_sec, "SPATIAL_SHIFT", sal, nd,
                        {"dirty_pages": nd, "rate_pg_s": feat["rate_pg_s"],
                         "turnover": feat["turnover"], "centroid": feat["centroid"],
                         "spatial_mode": self.spatial_mode, "minflt_per_s": round(minflt_per_s, 1)},
                        "Working set shifted while write rate stayed comparable."
                    ))
                    emitted = True

        # Update decoupled spatial baseline (slower during pending/emitted shifts)
        a = 0.25 if self.sp_n_obs < 3 else 0.14
        if self.sp_n_obs == 0:
            self.sp_ewma_turnover = feat["turnover"]
            self.sp_ewma_centroid = feat["centroid"]
            self.sp_ewma_log_rate = feat["log_rate"]
        elif not emitted and self.pending_spatial_frames == 0:
            self.sp_ewma_turnover = (1.0 - a) * self.sp_ewma_turnover + a * feat["turnover"]
            self.sp_ewma_centroid = (1.0 - a) * self.sp_ewma_centroid + a * feat["centroid"]
            self.sp_ewma_log_rate = (1.0 - a) * self.sp_ewma_log_rate + a * feat["log_rate"]
        self.sp_n_obs += 1
        return emitted

    def observe(self, t_sec: float, dirty: List[int], n_addr: int,
                minflt_per_s: float = 0.0) -> List[SensoryEvent]:
        dt = 0.066 if self.prev_t is None else max(1e-3, t_sec - self.prev_t)
        self.prev_t = t_sec
        events: List[SensoryEvent] = []

        feat = extract_features(dirty, self.prev_dirty_set, n_addr, dt)
        self.exam_ring.append({
            "t": round(t_sec, 3),
            "f": self.frame_idx,
            "nd": feat["dirty_pages"],
            "rate": feat["rate_pg_s"],
            "seq": round(feat["seq_frac"], 3),
            "ent": round(feat["entropy_norm"], 3),
            "to": round(feat["turnover"], 3),
            "ctr": round(feat["centroid"], 3),
            "pages": sorted(set(dirty))[:24],
        })
        self._update_background(feat["dirty_pages"], t_sec, events)

        # Burst detection uses adaptive median + k*MAD threshold (ignores steady interpreter noise!).
        is_burst_now = feat["dirty_pages"] >= self.burst_thr

        # --- Check for MISSING_BEAT / PERMANENT_CESSATION while locked & quiescent ---
        if self.periodic_locked and not self.permanently_ceased and self.next_expected_t is not None and not is_burst_now:
            grace = max(FROZEN["miss_grace_floor_s"], FROZEN["miss_sigma_mult"] * self.period_std)
            if t_sec > self.next_expected_t + grace:
                self.missed_this_gap += 1
                overdue = t_sec - self.next_expected_t
                exp_t = self.next_expected_t
                if self.missed_this_gap == 1:
                    events.append(self._emit(
                        t_sec, "MISSING_BEAT", 0.86, feat["dirty_pages"],
                        {"expected_t_s": exp_t, "overdue_s": overdue, "expected_period_s": self.expected_period,
                         "timing_std_s": self.period_std, "missed_count": self.missed_this_gap,
                         "hypotheses": ["missing_beat", "period_change", "cessation"]},
                        "Expected activity burst failed to arrive (absence event; cause still ambiguous).",
                        interp_extra=0.22
                    ))
                elif self.missed_this_gap >= FROZEN["perm_cessation_misses"]:
                    self.permanently_ceased = True
                    events.append(self._emit(
                        t_sec, "PERMANENT_CESSATION", 0.92, feat["dirty_pages"],
                        {"missed_count": self.missed_this_gap, "expected_period_s": self.expected_period,
                         "silent_s": self.missed_this_gap * self.expected_period},
                        "Multiple consecutive expected beats absent; rhythm classified as ceased.",
                        interp_extra=0.10
                    ))
                self.next_expected_t += self.expected_period

        # --- 1. Hysteretic ONSET / CESSATION ---
        if is_burst_now:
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
                         "burst_thr_pg": self.burst_thr, "minflt_per_s": round(minflt_per_s, 1)},
                        "Activity burst emerged above adaptive background."
                    ))
                self._update_baseline(feat, rate_mul=2.0)
                self._check_spatial_turnover(t_sec, feat, minflt_per_s, events)
                self.prev_dirty_set = set(dirty)
                self.frame_idx += 1
                return events
        else:
            self.idle_streak += 1
            if self.active and self.idle_streak >= FROZEN["cessation_idle_frames"]:
                self.active = False
                self.habituated = False
                self.habituation_gain = 1.0
                self.stable_streak = 0
                self.cusum_pos = 0.0
                if not self.periodic_locked:
                    events.append(self._emit(
                        t_sec, "CESSATION", 0.50, feat["dirty_pages"],
                        {"idle_frames": self.idle_streak, "prev_log_rate": self.ewma["log_rate"]},
                        "Activity burst returned to adaptive background across 3 sweeps."
                    ))
            # Decoupled spatial check runs even when activity rate is flat background!
            self._check_spatial_turnover(t_sec, feat, minflt_per_s, events)
            self.prev_dirty_set = set(dirty)
            self.frame_idx += 1
            return events

        # --- Decoupled spatial check during sustained bursts ---
        spatial_fired = self._check_spatial_turnover(t_sec, feat, minflt_per_s, events)

        # --- 2. Prediction-error residuals while continuously active ---
        if not spatial_fired and self.n_active_obs >= 3:
            z_rate = abs(self._z("log_rate", feat["log_rate"], 0.35))
            z_seq = abs(self._z("seq_frac", feat["seq_frac"], 0.12))
            z_ent = abs(self._z("entropy_norm", feat["entropy_norm"], 0.10))
            d_seq = feat["seq_frac"] - self.ewma["seq_frac"]
            d_ent = feat["entropy_norm"] - self.ewma["entropy_norm"]
            surprise = max(z_rate * 0.55, z_seq * 0.90, z_ent * 0.85)
            self.cusum_pos = max(0.0, self.cusum_pos + surprise - 1.65)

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
            elif self.cusum_pos >= FROZEN["cusum_threshold"] and \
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
                     "z_rate": round(z_rate, 2), "z_seq": round(z_seq, 2), "z_ent": round(z_ent, 2)},
                    "Sustained cumulative departure from adapted baseline (CUSUM)."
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
        elif not spatial_fired:
            self._update_baseline(feat, rate_mul=1.8)

        self.prev_dirty_set = set(dirty)
        self.frame_idx += 1
        return events


def process_tape(path: str, spatial_mode: str = "adaptive",
                 store: Optional[EvidenceStore] = None) -> Tuple[dict, List[SensoryEvent]]:
    target, pid, regions, addrs, frames = load_kbtape(path)
    tr = AfferentTransducer(target, spatial_mode=spatial_mode, store=store)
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
        "suppressed_bursts": tr.suppressed_bursts,
        "reduction_pct": round(100.0 * (1.0 - len(all_events) / max(1, len(frames))), 1),
        "process_ms": round(elapsed_ms, 2),
        "event_counts": counts,
    }, all_events


def live_observe(pid: int, duration_s: float = 8.0, hz: float = 15.0,
                 spatial_mode: str = "adaptive", quiet: bool = False,
                 fmt: str = "signal") -> Tuple[dict, List[SensoryEvent]]:
    """Headless soft-dirty live observation with advisory clear_refs lockfile."""
    lock_path = f"/tmp/afferent-clear_refs-{pid}.lock"
    lock_f = open(lock_path, "w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_f.close()
        raise RuntimeError(f"Another Afferent sampler already holds the clear_refs lock for PID {pid} ({lock_path}).")

    try:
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

        ranges: List[Tuple[int, int, int]] = []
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
                            if (entry & (1 << 55)) and (entry & (1 << 63)):
                                dirty.append(base + k)
                    with open(clear_path, "w") as cf:
                        cf.write("4\n")
                except (ProcessLookupError, FileNotFoundError, OSError):
                    break
                scan_ms.append((time.perf_counter() - ts0) * 1000.0)
                evs = tr.observe(t_now, dirty, max(1, total_pages))
                if not quiet:
                    for e in evs:
                        payload = e.to_signal() if fmt == "signal" else asdict(e)
                        print(json.dumps(payload), flush=True)
                events.extend(evs)
                frames += 1
                time.sleep(max(0.0, interval - (time.monotonic() - t_start - t_now)))

        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "pid": pid,
            "frames": frames,
            "tracked_pages": total_pages,
            "events": len(events),
            "suppressed_bursts": tr.suppressed_bursts,
            "avg_scan_ms": round(sum(scan_ms) / max(1, len(scan_ms)), 2),
            "max_scan_ms": round(max(scan_ms, default=0.0), 2),
            "max_rss_mib": round(ru.ru_maxrss / 1024.0, 1),
        }, events
    finally:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        lock_f.close()


def main():
    ap = argparse.ArgumentParser(description=f"Afferent {VERSION} — zero-LLM perceptual event transducer.")
    ap.add_argument("tape", nargs="?", help="Path to Kilburn .kbtape file")
    ap.add_argument("--live-pid", type=int, help="Observe a live PID headlessly via /proc/<pid>/pagemap")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--hz", type=float, default=15.0)
    ap.add_argument("--spatial-mode", choices=["adaptive", "fixed_floor", "raw"], default="adaptive")
    ap.add_argument("--format", dest="fmt", choices=["signal", "full"], default="signal",
                    help="Default 'signal' emits compact Level-1 JSONL; 'full' emits debug events.")
    ap.add_argument("--evidence", metavar="EV_ID",
                    help="Retrieve Level-2 evidence for an event ID from the given .kbtape.")
    ap.add_argument("--examine", metavar="EV_ID",
                    help="Retrieve Level-3 observation window for an event ID from the given .kbtape.")
    ap.add_argument("--config-hash", action="store_true", help="Print frozen config SHA-256 prefix and exit.")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    if args.config_hash:
        print(json.dumps({"version": VERSION, "config_hash": frozen_config_hash(), "frozen": FROZEN}, indent=2))
        return

    if args.live_pid:
        stats, _ = live_observe(args.live_pid, args.duration, hz=args.hz,
                                spatial_mode=args.spatial_mode, quiet=args.summary,
                                fmt=args.fmt)
        if args.summary:
            print(json.dumps(stats, indent=2))
        return

    if not args.tape:
        ap.error("Provide a .kbtape path or --live-pid <PID>")
    store = EvidenceStore()
    summary, events = process_tape(args.tape, spatial_mode=args.spatial_mode, store=store)
    if args.evidence:
        ev = store.get_evidence(args.evidence)
        if ev is None:
            sys.exit(f"Evidence ID not found: {args.evidence}")
        print(json.dumps(ev, indent=2))
        return
    if args.examine:
        win = store.get_window(args.examine)
        if win is None:
            sys.exit(f"Examination window not found: {args.examine}")
        print(json.dumps({"id": args.examine, "window": win}, indent=2))
        return
    if args.summary:
        summary["version"] = VERSION
        summary["config_hash"] = frozen_config_hash()
        print(json.dumps(summary, indent=2))
    else:
        for e in events:
            payload = e.to_signal() if args.fmt == "signal" else asdict(e)
            print(json.dumps(payload))


if __name__ == "__main__":
    main()
