import json
import random
import unittest
from afferent import AfferentTransducer, EvidenceStore, frozen_config_hash


class TestAfferent(unittest.TestCase):
    def test_periodic_lock_and_missing_beat_recovery(self):
        tr = AfferentTransducer("test_miss")
        dt = 0.066
        # Include enough beats for provisional (5) + confirm (3) before dropping beat 11
        bt = [0.5 + i * 0.50 for i in range(22) if i != 11]
        evs = []
        bi = 0
        for fi in range(int(12.5 / dt)):
            t = fi * dt
            dirty = []
            while bi < len(bt) and bt[bi] < t - dt:
                bi += 1
            if bi < len(bt) and abs(bt[bi] - t) <= dt * 0.55:
                dirty = list(range(100, 148))
                bi += 1
            evs.extend(tr.observe(t, dirty, 4096))
        kinds = [e.kind for e in evs]
        self.assertIn("PERIODIC_LOCK", kinds)
        self.assertIn("MISSING_BEAT", kinds)
        self.assertIn("AMBIGUOUS_GAP", kinds)
        self.assertIn("RECOVERY", kinds)

    def test_gradual_bg_drift_detected(self):
        tr = AfferentTransducer("test_drift")
        dt = 0.066
        evs = []
        for fi in range(140):
            evs.extend(tr.observe(fi * dt, list(range(50, 55 + fi // 5)), 4096))
        self.assertIn("DRIFT", [e.kind for e in evs])

    def test_period_doubling_resolved_not_false_recovery(self):
        tr = AfferentTransducer("test_double")
        dt = 0.066
        # 10 regular beats (0.40s) so provisional+confirm locks cleanly, then doubling (0.80s)
        bt = [0.4 + i * 0.40 for i in range(11)] + [4.8 + i * 0.80 for i in range(8)]
        evs = []
        bi = 0
        for fi in range(int(12.0 / dt)):
            t = fi * dt
            dirty = []
            while bi < len(bt) and bt[bi] < t - dt:
                bi += 1
            if bi < len(bt) and abs(bt[bi] - t) <= dt * 0.55:
                dirty = list(range(100, 148))
                bi += 1
            evs.extend(tr.observe(t, dirty, 4096))
        breaks = [e for e in evs if e.kind == "RHYTHM_BREAK"]
        self.assertTrue(any(e.evidence.get("resolved_from") == "period_doubling" for e in breaks))

    def test_constant_rate_spatial_shift_decoupled(self):
        """Regression test for Exp. 003 adv_spatial_const miss:
        64 pages written EVERY frame from frame 0 -> bg_window seeds at 64,
        yet a shift to a disjoint working set at frame 40 must still emit SPATIAL_SHIFT."""
        tr = AfferentTransducer("adv_spatial_const")
        dt = 0.066
        evs = []
        for fi in range(100):
            dirty = list(range(100, 164)) if fi < 40 else list(range(2000, 2064))
            evs.extend(tr.observe(fi * dt, dirty, 4096))
        spatial = [e for e in evs if e.kind == "SPATIAL_SHIFT"]
        self.assertGreaterEqual(len(spatial), 1)
        self.assertLessEqual(spatial[0].frame, 43)

    def test_high_jitter_does_not_false_lock(self):
        """Regression test for Exp. 003 adv_jitter_cv25 miss:
        provisional->established confirmation prevents spurious locks across irregular streams."""
        rng = random.Random(9001)
        false_locks = 0
        trials = 10
        for trial in range(trials):
            tr = AfferentTransducer(f"jitter_{trial}")
            dt = 0.066
            t_cur = 0.5
            bt = []
            while t_cur < 20.0:
                bt.append(t_cur)
                t_cur += 0.50 * rng.uniform(0.55, 1.45)  # ~CV 0.26
            bi = 0
            evs = []
            for fi in range(int(20.5 / dt)):
                t = fi * dt
                dirty = []
                while bi < len(bt) and bt[bi] < t - dt:
                    bi += 1
                if bi < len(bt) and abs(bt[bi] - t) <= dt * 0.55:
                    dirty = list(range(100, 164))
                    bi += 1
                evs.extend(tr.observe(t, dirty, 4096))
            if any(e.kind == "PERIODIC_LOCK" for e in evs):
                false_locks += 1
        self.assertEqual(false_locks, 0, f"Spurious locks on {false_locks}/{trials} jitter trials")

    def test_progressive_disclosure_three_levels(self):
        store = EvidenceStore()
        tr = AfferentTransducer("disc_test", store=store)
        dt = 0.066
        evs = []
        for fi in range(60):
            dirty = list(range(100, 164)) if fi < 30 else list(range(2000, 2064))
            evs.extend(tr.observe(fi * dt, dirty, 4096))
        self.assertTrue(len(evs) >= 1)
        ev = evs[-1]
        sig = ev.to_signal()
        evid = store.get_evidence(sig["id"])
        win = store.get_window(sig["id"])
        # Level 1 signal is strictly compact (no prose note, no baseline dict)
        self.assertEqual(set(sig.keys()), {"id", "src", "t", "k", "c", "s"})
        self.assertLess(len(json.dumps(sig)), len(json.dumps(evid)))
        # Level 2 evidence contains structured measurements
        self.assertIsNotNone(evid)
        self.assertIn("evidence", evid)
        self.assertIn("baseline", evid)
        # Level 3 examination returns bounded frame window
        self.assertIsNotNone(win)
        self.assertGreater(len(win), 0)
        self.assertLessEqual(len(win), 12)
        self.assertIn("pages", win[-1])
        self.assertEqual(len(frozen_config_hash()), 16)

    def test_auto_delock_and_reacquisition(self):
        """Regression test for Exp. 004 ep 5 accidental lock chatter:
        after 2 RHYTHM_BREAK violations, Afferent must auto de-lock and later
        reacquire a fresh periodic rhythm cleanly."""
        tr = AfferentTransducer("delock_reacq")
        dt = 0.066
        # 1) Lock onto 0.50s rhythm (11 beats), 2) two regime shifts (1.0s then 0.45s -> 2 RHYTHM_BREAKs -> de-lock),
        # 3) fresh stable 0.70s rhythm (12 beats -> reacquire PERIODIC_LOCK)
        bt = (
            [0.5 + i * 0.50 for i in range(11)]
            + [6.5, 7.5]
            + [8.1, 8.7]
            + [10.0 + i * 0.75 for i in range(12)]
        )
        bi = 0
        evs = []
        for fi in range(int(24.5 / dt)):
            t = fi * dt
            dirty = []
            while bi < len(bt) and bt[bi] < t - dt:
                bi += 1
            if bi < len(bt) and abs(bt[bi] - t) <= dt * 0.55:
                dirty = list(range(100, 148))
                bi += 1
            evs.extend(tr.observe(t, dirty, 4096))
        locks = [e for e in evs if e.kind == "PERIODIC_LOCK"]
        self.assertGreaterEqual(tr.auto_delocks, 1, "Expected automatic de-lock after repeated rhythm breaks")
        self.assertGreaterEqual(len(locks), 2, f"Expected rhythm reacquisition after de-lock, got {len(locks)} lock(s)")


if __name__ == "__main__":
    unittest.main()
