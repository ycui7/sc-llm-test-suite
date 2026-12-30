#!/usr/bin/env python3
"""Unit tests for the needle rung registries of the quick/ladder runners."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import run_needle_length_ladder as ladder  # noqa: E402
import test_needles_v2 as v2  # noqa: E402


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
