import glob
import json
import os
import sys
import unittest

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from live_helpers import parse_gate_status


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


if __name__ == "__main__":
    unittest.main()
