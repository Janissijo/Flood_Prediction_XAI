import glob
import json
import os
import sys
import unittest

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from live_helpers import compute_live_rain_windows, parse_gate_status


class TestV01GateRemarks(unittest.TestCase):
    def test_mixed_open_and_closed_remarks(self):
        rem = "All crest gates in fully opened condition and All Sluice gates are in closed condition."
        self.assertEqual(parse_gate_status(0.0, rem), "open")
        self.assertEqual(parse_gate_status(np.nan, rem), "open")

    def test_open_with_legend_and_closed_negation(self):
        rem = "Control shaft gate (Tunnel) opened 50% on 21.12.2026 at 3.45 pm. Tunnel discharge/ day: 0.48 MCM"
        self.assertEqual(parse_gate_status(0.0, rem), "open")
        self.assertEqual(parse_gate_status(0.0, "Sluice gate not open, all gates closed"), "closed")

    def test_unclear_remarks_return_unknown(self):
        self.assertEqual(parse_gate_status(0.0, "All gates are under maintenance work. Water level is at bed level."), "unknown")
        self.assertEqual(parse_gate_status(0.0, "Not updated"), "unknown")
        self.assertEqual(parse_gate_status(np.nan, ""), "unknown")
        self.assertEqual(parse_gate_status(0.0, ""), "closed")
        self.assertEqual(parse_gate_status(5.2, ""), "open")

    def test_real_kseb_cache_remarks(self):
        files = glob.glob(os.path.join(BASE, "Data", "dams_cache", "kseb", "*.json"))
        if not files:
            self.skipTest("KSEB historical cache not present on clean clone")
        rems = set()
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for r in json.load(fh).get("data", []):
                    if r.get("remarks"):
                        rems.add(str(r.get("remarks", "")).strip())
        rems = sorted(rems)
        self.assertGreaterEqual(len(rems), 80)
        for rem in rems:
            status = parse_gate_status(0.0, rem)
            self.assertIn(status, ("open", "closed", "unknown"))
            if "opened" in rem.lower():
                self.assertEqual(status, "open", f"Expected 'open' for remark: {rem}")


class TestV02RainWindows(unittest.TestCase):
    def test_rain_rule_uses_last_3_complete_days_without_cutting_today(self):
        # Days: [d-3=20, d-2=25, d-1=15, today=50 (obs+fc), +1=10, +2=20, +3=30]
        rains = [20.0, 25.0, 15.0, 50.0, 10.0, 20.0, 30.0]
        rw = compute_live_rain_windows(rains, t_idx=3)
        # Model still receives full-day today and 3-day rolling including today
        self.assertEqual(rw["rain_1d"], 50.0)
        self.assertEqual(rw["rain_3d_sum"], 25.0 + 15.0 + 50.0)
        # Rain-rule second check uses strictly the 3 complete days before today: 20 + 25 + 15 = 60 (< 70mm!)
        self.assertEqual(rw["rain_3d_complete"], 60.0)
        self.assertEqual(rw["forecast_rain_72h"], 60.0)


if __name__ == "__main__":
    unittest.main()
