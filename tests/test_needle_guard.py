#!/usr/bin/env python3
"""Needle guard tests (owner directive 2026-12-28).

The deterministic guard must PASS before any needle prompt is sent to an LLM.
These tests inject faults into a clean prompt/corpus and prove the guard
detects them: a MISSING needle, a DUPLICATE needle (in the prompt and in the
needle list), a prose key collision, and key containment.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import needle_guard as ng      # noqa: E402
import test_needles_v2 as v2   # noqa: E402

SENT = "The secret codeword for {w} is the number {v}."


def make_needles(n=6):
    return [
        {"word": "harbour-lantern-queltquopt", "value": 12345},
        {"word": "meadow-thistle-vexarnbrisk", "value": 23456},
        {"word": "cobalt-willow-zephark", "value": 34567},
        {"word": "basalt-saffron-skarnbrurt", "value": 45678},
        {"word": "lagoon-cinder-ploustthomp", "value": 56789},
        {"word": "poplar-quiver-waldestnubend", "value": 67890},
    ][:n]


def make_prompt(needles, sep="\n\n"):
    body = sep.join(SENT.format(w=x["word"], v=x["value"]) for x in needles)
    return body + "\n\nPlease report the entries.\n"


class TestNeedleGuard(unittest.TestCase):
    def test_clean_prompt_passes(self):
        needles = make_needles()
        r = ng.guard(needles, make_prompt(needles))
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["verdict"], "PASS")
        self.assertEqual(r["n_corpus"], 6)
        self.assertEqual(r["n_extracted"], 6)
        self.assertEqual(r["occurrences_total"], 6)

    def test_missing_needle_is_captured(self):
        needles = make_needles()
        prompt = make_prompt(needles)
        missing = needles[2]
        # remove exactly one needle's archive sentence from the prompt
        prompt_missing = prompt.replace(SENT.format(w=missing["word"],
                                                    v=missing["value"]) + "\n\n", "")
        self.assertNotIn(missing["word"], prompt_missing)
        r = ng.guard(needles, prompt_missing)
        self.assertFalse(r["ok"], "guard missed a missing needle")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["n_extracted"], 5)
        self.assertEqual(r["missing"], [[missing["word"], str(missing["value"])]])
        self.assertEqual(r["extra"], [])

    def test_one_missing_needle_as_list_entry_is_captured(self):
        # a needle missing from the corpus itself still has to fail extraction:
        # the prompt carries n-1 needles but the corpus claims n.
        needles = make_needles()
        prompt = make_prompt(needles[:-1])
        r = ng.guard(needles, prompt)
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["missing"]), 1)

    def test_duplicate_needle_in_prompt_is_captured(self):
        needles = make_needles()
        dup = needles[1]
        prompt = make_prompt(needles) + "\n" + SENT.format(w=dup["word"], v=dup["value"]) + "\n"
        r = ng.guard(needles, prompt)
        self.assertFalse(r["ok"], "guard missed a duplicate needle in the prompt")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["n_extracted"], 7)
        self.assertEqual(r["duplicate_in_prompt"], [[dup["word"], str(dup["value"]), 2]])
        self.assertIn([dup["word"], 2], r["not_once"])

    def test_duplicate_needle_in_the_needle_list_is_captured(self):
        needles = make_needles() + [make_needles()[0]]
        r = ng.guard(needles, make_prompt(needles))
        self.assertFalse(r["ok"], "guard missed a duplicate in the needle list")
        self.assertIn(needles[0]["word"], r["duplicate_keys"])
        self.assertEqual(r["verdict"], "FAIL")

    def test_key_occurring_in_prose_is_captured(self):
        needles = make_needles()
        key = needles[0]["word"]
        prompt = ("Some filler prose one two. " + key + " appears again.\n\n"
                  + make_prompt(needles))
        r = ng.guard(needles, prompt)
        self.assertFalse(r["ok"])
        self.assertIn([key, 2], r["not_once"])

    def test_key_contained_in_another_key_is_captured(self):
        needles = [
            {"word": "harbour-lantern-queltquopt", "value": 12345},
            {"word": "lantern-queltquopt", "value": 23456},
        ]
        r = ng.guard(needles, make_prompt(needles))
        self.assertFalse(r["ok"])
        self.assertTrue(r["contained"])

    def test_cli_reports_missing_and_duplicate(self):
        needles = make_needles()
        with tempfile.TemporaryDirectory() as d:
            corpus = Path(d) / "corpus.json"
            corpus.write_text(json.dumps({"needles": needles}))
            # clean
            clean = Path(d) / "clean.txt"
            clean.write_text(make_prompt(needles))
            ok = subprocess.run([sys.executable, str(ROOT / "needle_guard.py"),
                                 "--corpus", str(corpus), "--document", str(clean)],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertIn("NEEDLE-GUARD: PASS", ok.stdout)
            # missing
            miss = Path(d) / "missing.txt"
            miss.write_text(make_prompt(needles[:-1]))
            bad = subprocess.run([sys.executable, str(ROOT / "needle_guard.py"),
                                  "--corpus", str(corpus), "--document", str(miss)],
                                 capture_output=True, text=True)
            self.assertEqual(bad.returncode, 1)
            self.assertIn("NEEDLE-GUARD: FAIL", bad.stdout)
            self.assertIn("MISSING FROM PROMPT", bad.stdout)
            # duplicate
            dup = Path(d) / "dup.txt"
            dup.write_text(make_prompt(needles) + SENT.format(
                w=needles[0]["word"], v=needles[0]["value"]) + "\n")
            bad2 = subprocess.run([sys.executable, str(ROOT / "needle_guard.py"),
                                   "--corpus", str(corpus), "--document", str(dup)],
                                  capture_output=True, text=True)
            self.assertEqual(bad2.returncode, 1)
            self.assertIn("DUPLICATE IN PROMPT", bad2.stdout)
            # list-needles
            lst = subprocess.run([sys.executable, str(ROOT / "needle_guard.py"),
                                  "--corpus", str(corpus), "--list-needles"],
                                 capture_output=True, text=True)
            self.assertEqual(lst.returncode, 0)
            self.assertEqual(len([l for l in lst.stdout.splitlines()
                                  if ": " in l and not l.startswith("NEEDLE-GUARD")]), len(needles))

    def test_vendored_two_word_corpus_passes_guard_on_built_prompt(self):
        corpora = ROOT / "corpora"
        t = v2.NAMED_TESTS["common-word-needle-retrieval"]
        with open(corpora / t["corpus"], encoding="utf-8") as f:
            d = json.load(f)
        needles = d["needles"]
        self.assertEqual({x["kind"] for x in needles}, {"two-word-key"})
        for x in needles:
            self.assertEqual(x["word"].count("-"), 1, x["word"])
        story = v2.load_story()
        hay, _ = v2.build_haystack(needles, story, 1_600_000)
        prompt = hay + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
        r = ng.guard(needles, prompt)
        self.assertTrue(r["ok"], {k: r[k] for k in ("verdict", "missing", "extra",
                                                   "duplicate_in_prompt", "not_once")})
        self.assertEqual(r["n_extracted"], 2048)
        self.assertEqual(r["occurrences_total"], 2048)


if __name__ == "__main__":
    unittest.main()
