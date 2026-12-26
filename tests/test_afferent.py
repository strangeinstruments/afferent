import unittest
from afferent import AfferentTransducer


class TestAfferent(unittest.TestCase):
    def test_periodic_lock_and_missing_beat_recovery(self):
        tr = AfferentTransducer("test_miss")
        dt = 0.066
        bt = [0.5 + i * 0.50 for i in range(18) if i != 8]
        evs = []
        bi = 0
        for fi in range(int(10.0 / dt)):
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
        bt = [0.4 + i * 0.40 for i in range(8)] + [4.0 + i * 0.80 for i in range(8)]
        evs = []
        bi = 0
        for fi in range(int(10.6 / dt)):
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


if __name__ == "__main__":
    unittest.main()
