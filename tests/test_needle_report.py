#!/usr/bin/env python3
"""Best-per-context report table (owner reporting format, 2026-12-29).

Only the best thinking-level result for each context length is reported;
the worst level is discarded. Miss rate = missed / expected.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import needle_report as nr  # noqa: E402


def _sweep(levels, timings=None):
    timings = timings or {}
    arms = [{"effort": lv, "timing": {"total_s": t}, "grade": {}}
            for lv, t in timings.items()]
    return {"levels": levels, "arms": arms}


class TestNeedleReport(unittest.TestCase):
    def test_best_arm_row_picks_best_recall_not_worst(self):
        s = _sweep({
            "medium": {"recall": 511, "n_expected": 512, "verdict": "FAIL",
                       "finish_reason": "stop", "exit": 1},
            "xhigh": {"recall": 512, "n_expected": 512, "verdict": "PASS",
                      "finish_reason": "stop", "exit": 0},
        }, {"medium": 594.4, "xhigh": 2008.8})
        row = nr.best_arm_row("64K", s)
        self.assertEqual(row["effort"], "xhigh")
        self.assertEqual(row["recall"], 512)
        self.assertEqual(row["expected"], 512)
        self.assertEqual(row["missed"], 0)
        self.assertEqual(row["miss_rate"], 0.0)
        self.assertEqual(row["elapsed_s"], 2008.8)
        self.assertEqual(row["result"], "PASS")

    def test_best_arm_row_tie_keeps_first_level(self):
        s = _sweep({
            "medium": {"recall": 256, "n_expected": 256, "verdict": "PASS",
                       "finish_reason": "stop", "exit": 0},
            "xhigh": {"recall": 256, "n_expected": 256, "verdict": "PASS",
                      "finish_reason": "stop", "exit": 0},
        }, {"medium": 284.7, "xhigh": 711.4})
        row = nr.best_arm_row("32K", s)
        self.assertEqual(row["effort"], "medium")
        self.assertEqual(row["elapsed_s"], 284.7)

    def test_best_arm_row_none_recall_uses_dash_fields(self):
        s = _sweep({
            "medium": {"recall": None, "n_expected": 256, "verdict": "FAIL",
                       "finish_reason": None, "fatal": "empty_content", "exit": 4},
        })
        row = nr.best_arm_row("128K", s)
        self.assertEqual(row["effort"], "medium")
        self.assertIsNone(row["missed"])
        self.assertIsNone(row["miss_rate"])
        self.assertEqual(row["result"], "FAIL")

    def test_format_table_matches_owner_format_exactly(self):
        rows = [
            nr.best_arm_row("32K", _sweep(
                {"medium": {"recall": 256, "n_expected": 256, "verdict": "PASS",
                            "finish_reason": "stop", "exit": 0}},
                {"medium": 284.7})),
            nr.best_arm_row("64K", _sweep(
                {"medium": {"recall": 511, "n_expected": 512, "verdict": "FAIL",
                            "finish_reason": "stop", "exit": 1},
                 "xhigh": {"recall": 512, "n_expected": 512, "verdict": "PASS",
                           "finish_reason": "stop", "exit": 0}},
                {"medium": 594.4, "xhigh": 2008.8})),
            nr.best_arm_row("128K", _sweep(
                {"medium": {"recall": None, "n_expected": 1024, "verdict": "FAIL",
                            "finish_reason": None, "fatal": "empty_content", "exit": 4},
                 "xhigh": {"recall": 992, "n_expected": 1024, "verdict": "FAIL",
                           "finish_reason": "stop", "exit": 1}},
                {"xhigh": 3372.9})),
            nr.best_arm_row("192K", _sweep(
                {"high": {"recall": 1311, "n_expected": 1536, "verdict": "FAIL",
                          "finish_reason": "stop", "exit": 1}},
                {"high": 1925.8})),
        ]
        expected = "\n".join([
            "| Context | Best effort | Recall | Missed | Miss rate | Elapsed | Result |",
            "|---|---|---:|---:|---:|---:|---|",
            "| 32K | medium | 256/256 | 0 | 0.00% | 284.7 s | PASS |",
            "| 64K | xhigh | 512/512 | 0 | 0.00% | 2008.8 s | PASS |",
            "| 128K | xhigh | 992/1024 | 32 | 3.13% | 3372.9 s | FAIL |",
            "| 192K | high | 1311/1536 | 225 | 14.65% | 1925.8 s | FAIL |",
        ])
        self.assertEqual(nr.format_best_table(rows), expected)

    def test_format_table_handles_missing_recall_and_elapsed(self):
        row = nr.best_arm_row("128K", _sweep(
            {"medium": {"recall": None, "n_expected": 1024, "verdict": "FAIL",
                        "finish_reason": None, "fatal": "empty_content", "exit": 4}}))
        table = nr.format_best_table([row])
        self.assertIn("| 128K | medium | — | — | — | — | FAIL |", table)


if __name__ == "__main__":
    unittest.main()
