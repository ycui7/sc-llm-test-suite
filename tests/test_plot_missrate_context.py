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
    def test_axis_contexts_fixed_8k_to_384k(self):
        self.assertEqual(pm.AXIS_CONTEXTS, [8, 16, 32, 64, 128, 192, 256, 384])

    def test_collect_series_parses_short_contexts(self):
        with tempfile.TemporaryDirectory() as d:
            for ctx, n in (("8k", 64), ("16k", 128)):
                p = os.path.join(d, f"m-{ctx}-high.json")
                with open(p, "w") as f:
                    json.dump({"arm": {"grade": {"strict_recall": n, "n_expected": n}}}, f)
            series = pm.collect_series(os.path.join(d, "m-*.json"))
            self.assertEqual(series["high"], [(8, 0.0, False), (16, 0.0, False)])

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
            self.assertEqual(series["high"], [(32, 2 / 256 * 100.0, False)])
            self.assertEqual(series["medium"], [(128, 100.0, False)])

    def test_collect_series_accepts_extra_tag_before_effort(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "model-32k-b512-high.json")
            with open(p, "w") as f:
                json.dump({"arm": {"fatal": "truncated"}}, f)
            series = pm.collect_series(os.path.join(d, "model-*.json"))
            self.assertEqual(sorted(series), ["high"])
            self.assertEqual(series["high"], [(32, 100.0, False)])

    def test_collect_series_uses_truncated_grade_partial(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "model-32k-high.json")
            with open(p, "w") as f:
                json.dump({"arm": {"grade": {"strict_recall": 115,
                                             "n_expected": 256,
                                             "truncated": True}}}, f)
            series = pm.collect_series(os.path.join(d, "model-*.json"))
            self.assertEqual(series["high"],
                             [(32, (256 - 115) / 256 * 100.0, True)])

    def test_miss_rate_curve_points_sorted_by_context(self):
        with tempfile.TemporaryDirectory() as d:
            for ctx, rec in (("128k", 992), ("32k", 256)):
                p = os.path.join(d, f"m-{ctx}-xhigh.json")
                n = 1024 if ctx == "128k" else 256
                with open(p, "w") as f:
                    json.dump({"arm": {"grade": {"strict_recall": rec, "n_expected": n}}}, f)
            series = pm.collect_series(os.path.join(d, "m-*.json"))
            self.assertEqual([x[0] for x in series["xhigh"]], [32, 128])

    def test_collect_corpora_reads_field_and_named_test_map(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a-32k-high.json"), "w") as f:
                json.dump({"corpus": "corpus-a.json", "arm": {}}, f)
            with open(os.path.join(d, "b-128k-high.json"), "w") as f:
                json.dump({"test": "common-word-needle-128k", "arm": {}}, f)
            corpora = pm.collect_corpora(os.path.join(d, "*.json"))
            self.assertIn("corpus-a.json", corpora)
            self.assertIn("corpus-1024-common-key-128k-s128.json", corpora)

    def test_plot_results_dir_emits_png_for_full_run(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "quick-needle-32k.json"), "w") as f:
                json.dump({"levels": {"medium": {"recall": 256, "n_expected": 256,
                                                 "verdict": "PASS"}},
                           "arms": [{"effort": "medium", "timing": {"total_s": 100.0}}]}, f)
            with open(os.path.join(d, "quick-needle-64k.json"), "w") as f:
                json.dump({"levels": {"medium": {"recall": 511, "n_expected": 512,
                                                 "verdict": "FAIL"}},
                           "arms": [{"effort": "medium", "timing": {"total_s": 200.0}}]}, f)
            out = os.path.join(d, "missrate.png")
            pm.plot_results_dir(d, out, "test model")
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)


if __name__ == "__main__":
    unittest.main()
