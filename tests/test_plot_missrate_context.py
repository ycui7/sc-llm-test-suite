#!/usr/bin/env python3
"""Miss-rate-over-context PNG plot (base-2 log x-axis; one curve per effort)."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import plot_missrate_context as pm  # noqa: E402


class TestPlotMissrateContext(unittest.TestCase):
    def test_collect_series_parses_arm_json_and_empty_content(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "model-32k-high.json")
            with open(p1, "w") as f:
                json.dump({"arm": {"grade": {"strict_recall": 254, "n_expected": 256,
                                             "verdict": "FAIL"},
                                   "timing": {"total_s": 245.9}}}, f)
            p2 = os.path.join(d, "model-128k-medium.json")
            with open(p2, "w") as f:
                json.dump({"ok": False, "arm": {"fatal": "empty_content"}}, f)
            p3 = os.path.join(d, "model-128k-medium.raw.json")
            with open(p3, "w") as f:
                json.dump({"ignored": True}, f)
            series = pm.collect_series(os.path.join(d, "model-*.json"))
            self.assertEqual(sorted(series), ["high", "medium"])
            self.assertEqual(series["high"], [(32, 2 / 256 * 100.0)])
            self.assertEqual(series["medium"], [(128, 100.0)])

    def test_miss_rate_curve_points_sorted_by_context(self):
        with tempfile.TemporaryDirectory() as d:
            for ctx, rec in (("128k", 992), ("32k", 256)):
                p = os.path.join(d, f"m-{ctx}-xhigh.json")
                n = 1024 if ctx == "128k" else 256
                with open(p, "w") as f:
                    json.dump({"arm": {"grade": {"strict_recall": rec, "n_expected": n}}}, f)
            series = pm.collect_series(os.path.join(d, "m-*.json"))
            self.assertEqual([x[0] for x in series["xhigh"]], [32, 128])


if __name__ == "__main__":
    unittest.main()
