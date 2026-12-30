#!/usr/bin/env python3
"""Unit tests for the needle rung registries of the quick/ladder runners."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import run_needle_length_ladder as ladder  # noqa: E402
import run_needle_quick as quick  # noqa: E402
import test_needles_v2 as v2  # noqa: E402


class TestQuickDescent(unittest.TestCase):
    def test_default_descent_is_32k_16k_8k(self):
        self.assertEqual(quick.DEFAULT_LENGTHS, "32k,16k,8k")

    def test_outcome_pass_at_first_success(self):
        runs = [{"label": "32K", "failed": True, "verdict": "FAIL"},
                {"label": "16K", "failed": True, "verdict": "FAIL"},
                {"label": "8K", "failed": False, "verdict": "PASS"}]
        code, msg = quick.quick_outcome(runs)
        self.assertEqual(code, 0)
        self.assertIn("PASS", msg)
        self.assertIn("8K", msg)

    def test_outcome_fail_and_instrument(self):
        runs = [{"label": "32K", "failed": True, "verdict": "FAIL"},
                {"label": "16K", "failed": True, "verdict": "FAIL"},
                {"label": "8K", "failed": True, "verdict": "FAIL"}]
        self.assertEqual(quick.quick_outcome(runs)[0], 1)
        ins = [{"label": "32K", "failed": True, "verdict": "INSTRUMENT",
                "error": "no result json written"}]
        self.assertEqual(quick.quick_outcome(ins)[0], 2)


class TestLengthLadderRungs(unittest.TestCase):
    def test_rung_map_has_all_eight_contexts(self):
        m = ladder.build_rung_map()
        self.assertEqual(sorted(m, key=lambda x: int(x[:-1])),
                         ["8k", "16k", "32k", "64k", "128k", "192k", "256k", "384k"])
        for label in ("8k", "16k", "32k", "64k"):
            self.assertEqual(m[label]["kind"], "quick")
            self.assertEqual(m[label]["name"], f"quick-needle-{label}")
            self.assertEqual(m[label]["excerpt_needles"], int(label[:-1]) * 8)
            self.assertEqual(m[label]["target_prompt_tokens"], int(label[:-1]) * 1000)
        for label in ("128k", "192k", "256k", "384k"):
            self.assertEqual(m[label]["kind"], "ladder")
            self.assertEqual(m[label]["name"], f"common-word-needle-{label}")

    def test_default_lengths_cover_8k_to_384k(self):
        labels = [x.strip().lower() for x in ladder.DEFAULT_LENGTHS.split(",")]
        self.assertEqual(labels,
                         ["8k", "16k", "32k", "64k", "128k", "192k", "256k", "384k"])
        self.assertEqual(labels[0], "8k")
        self.assertEqual(labels[1], "16k")


if __name__ == "__main__":
    unittest.main()
