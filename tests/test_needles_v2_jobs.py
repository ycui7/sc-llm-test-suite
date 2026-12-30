#!/usr/bin/env python3
"""The needle test's other jobs (owner ruling 2026-12-28): one needle harness
in the suite, and it also (2) validates the long context really is served,
(3) doubles as the engine speed benchmark (pp/tg with raw timers), and
(4) stresses the KV cache by sending successive needle prompts and recording
what the cache did (warm vs cold, cached_tokens per arm)."""
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import test_needles_v2 as v2  # noqa: E402
from fake_endpoint import FakeEndpoint, echo_all_needles  # noqa: E402
from test_timing import NeedlesFixture  # noqa: E402


def rec(arm, prompt_tokens=371017, cached=13, pp=8000.0, tg=170.0,
        recall=2048, verdict="PASS", finish="stop"):
    return {"arm": arm,
            "grade": {"strict_recall": recall, "verdict": verdict,
                      "finish_reason": finish},
            "timing": {"prompt_tokens": prompt_tokens, "cached_tokens": cached,
                       "pp_tps": pp, "tg_tps": tg, "ttft_s": 46.4,
                       "total_s": 424.0, "decode_s": 377.6}}


class TestJobsSummary(unittest.TestCase):
    def test_long_context_block_reports_measured_prompt_vs_ctx(self):
        s = v2.jobs_summary([rec(0), rec(1)], 1049728)
        lc = s["long_context"]
        self.assertEqual(lc["ctx"], 1049728)
        self.assertEqual(lc["max_prompt_tokens"], 371017)
        self.assertTrue(lc["accepted"])
        self.assertAlmostEqual(lc["pct_of_ctx"], 371017 / 1049728 * 100, places=1)
        self.assertEqual(lc["finish_reasons"], ["stop", "stop"])

    def test_missing_timing_arm_is_not_accepted(self):
        bad = {"arm": 1, "grade": None, "timing": None, "fatal": "REQUEST_FAILED"}
        s = v2.jobs_summary([rec(0), bad], 1048576)
        self.assertFalse(s["long_context"]["accepted"])
        self.assertEqual(s["long_context"]["prompt_tokens"], [371017])

    def test_speed_block_is_pp_tg_stats_across_arms(self):
        s = v2.jobs_summary([rec(0, pp=8000.0, tg=170.0),
                             rec(1, pp=8200.0, tg=165.0)], 1048576)
        sp = s["speed"]
        self.assertEqual(sp["pp_tps"]["n"], 2)
        self.assertAlmostEqual(sp["pp_tps"]["mean"], 8100.0)
        self.assertEqual(sp["tg_tps"]["n"], 2)
        self.assertAlmostEqual(sp["tg_tps"]["mean"], 167.5)

    def test_kv_cache_block_classifies_warm_vs_cold_arms(self):
        cold = rec(0, cached=13)
        warm = rec(1, cached=371017)
        s = v2.jobs_summary([cold, warm], 1048576)
        kv = s["kv_cache"]
        self.assertEqual(kv["warm_arms"], 1)
        self.assertEqual(kv["cold_arms"], 1)
        self.assertTrue(kv["arms"][1]["warm"])
        self.assertFalse(kv["arms"][0]["warm"])
        self.assertAlmostEqual(kv["arms"][0]["cached_fraction"], 13 / 371017)
        self.assertEqual(kv["arms"][1]["recall"], 2048)

    def test_needle_gate_block_carries_recall_and_verdicts(self):
        s = v2.jobs_summary([rec(0, recall=1017, verdict="FAIL"),
                             rec(1, recall=2048, verdict="PASS")], 1048576)
        ng = s["needle_gate"]
        self.assertEqual(ng["recalls"], [1017, 2048])
        self.assertEqual(ng["verdicts"], ["FAIL", "PASS"])
        self.assertEqual(ng["arms_passed"], 1)


class TestThinkFields(unittest.TestCase):
    """--reasoning-effort is forwardable: FLARE rejects some levels (no
    medium) so the harness must pass the level through and never remap."""

    def test_default_leaves_no_effort_and_no_thinking_key(self):
        p = v2.apply_think_fields({"model": "m"}, "on")
        self.assertNotIn("reasoning_effort", p)
        self.assertNotIn("thinking", p)

    def test_effort_is_forwarded_verbatim(self):
        for effort in ("low", "high", "xhigh", "off"):
            p = v2.apply_think_fields({"model": "m"}, "on", effort)
            self.assertEqual(p["reasoning_effort"], effort)
            self.assertNotIn("thinking", p)

    def test_thinking_off_sets_false_alongside_effort(self):
        p = v2.apply_think_fields({"model": "m"}, "off", "low")
        self.assertIs(p["thinking"], False)
        self.assertEqual(p["reasoning_effort"], "low")
        self.assertIs(p["chat_template_kwargs"]["enable_thinking"], False)


class TestEffortSweepAndConcurrency(unittest.TestCase):
    """Owner rulings 2026-12-28: the needle test (a) runs once at every
    supported reasoning level and passes when ANY level passes, (b) runs in
    concurrency mode as a KV-cache stress test."""

    @staticmethod
    def _ns(**kw):
        import argparse
        d = dict(out_prefix="/tmp/x", test="common-word-needle-retrieval",
                 corpus_path="corpora/x.json", corpus_sha="abc", vary_prompt=False,
                 base_url="http://x/v1", api_key=None, model="m", temperature=1.0,
                 seed=1234, thinking="on", reasoning_effort=None, include_subfloor=False,
                 effort_list=None, save_result=None, ctx=1048576,
                 precheck={"verdict": "PRECHECK_OK"})
        d.update(kw)
        return argparse.Namespace(**d)

    def test_parse_supported_efforts_flare(self):
        txt = ('{"error":{"message":"unexpected reasoning effort medium. '
               'supported efforts are xhigh, high, low and off."}}')
        self.assertEqual(v2.parse_supported_efforts(txt),
                         ["xhigh", "high", "low", "off"])

    def test_parse_supported_efforts_json_param_not_level(self):
        # The FLARE JSON error ends with "param": null; the old parser leaked
        # "param" into the supported set. Parse the message field only.
        txt = ('{"error":{"type":"invalid_request_error","message":"reasoning_effort '
               'must be one of none, minimal, low, medium, high, xhigh, max",'
               '"param":null,"code":"invalid_request_error"}}')
        self.assertEqual(v2.parse_supported_efforts(txt),
                         ["none", "minimal", "low", "medium", "high", "xhigh", "max"])

    def test_parse_supported_efforts_other_engines(self):
        for txt, exp in [
            ("reasoning_effort must be one of low, medium, high, xhigh, max",
             ["low", "medium", "high", "xhigh", "max"]),
            ("reasoning effort must be low, high, xhigh, or max",
             ["low", "high", "xhigh", "max"]),
            ("{\"error\":{\"message\":\"unsupported reasoning_effort value: 'medium', "
             "expected one of ('xhigh', 'high', 'low', 'off')\",\"code\":400}}",
             ["xhigh", "high", "low", "off"]),
            ("no list here", None), ("", None)]:
            self.assertEqual(v2.parse_supported_efforts(txt), exp)

    def test_find_effort_lists_walks_models_json(self):
        obj = {"data": [{"id": "m", "flare": {"x": 1},
                         "meta": {"reasoning_efforts": ["low", "high"]}}]}
        self.assertEqual(v2.find_effort_lists(obj), [["low", "high"]])

    def test_floor_filters_low_and_off_by_default(self):
        inc, skip = v2.effort_levels_filter(["xhigh", "high", "low", "off"])
        self.assertEqual(inc, ["high", "xhigh"])   # low->high order
        self.assertEqual(skip, ["off", "low"])
        inc2, skip2 = v2.effort_levels_filter(["xhigh", "high", "low", "off"],
                                              include_subfloor=True)
        self.assertEqual(inc2, ["off", "low", "high", "xhigh"])
        self.assertEqual(skip2, [])

    def test_sweep_passes_when_any_level_passes(self):
        import tempfile
        seen = []

        def fake_arm(args, prompt, needles, budget, base, arm_i, n_arms):
            seen.append(args.reasoning_effort)
            recall = 2048 if args.reasoning_effort == "xhigh" else 1000
            g = {"verdict": "PASS" if recall == 2048 else "FAIL",
                 "strict_recall": recall, "n_expected": 2048,
                 "finish_reason": "stop"}
            return (0 if recall == 2048 else 1), {"arm": arm_i, "grade": g,
                                                  "timing": {"pp_tps": 1.0, "tg_tps": 1.0}}
        from unittest.mock import patch
        with tempfile.NamedTemporaryFile(suffix=".json") as tf:
            with patch.object(v2, "discover_supported_efforts",
                              return_value=(["xhigh", "high", "low", "off"], "error-message")), \
                 patch.object(v2, "run_arm", side_effect=fake_arm):
                rc = v2.run_effort_sweep(self._ns(save_result=tf.name), "PROMPT", [{"word": "w", "value": 1}], 1000)
            self.assertEqual(rc, 0)
            self.assertEqual(seen, ["high", "xhigh"])
            d = json.load(open(tf.name))
            self.assertTrue(d["ok"])
            self.assertEqual(d["passed_at"], ["xhigh"])
            self.assertEqual(d["skipped_efforts"], ["off", "low"])
            self.assertEqual(d["levels"]["high"]["verdict"], "FAIL")
            self.assertEqual(d["levels"]["xhigh"]["recall"], 2048)

    def test_sweep_fails_when_no_level_passes(self):
        def fake_arm(args, prompt, needles, budget, base, arm_i, n_arms):
            g = {"verdict": "FAIL", "strict_recall": 1000, "n_expected": 2048,
                 "finish_reason": "stop"}
            return 1, {"arm": arm_i, "grade": g}
        from unittest.mock import patch
        with patch.object(v2, "discover_supported_efforts",
                          return_value=(["high", "xhigh"], "models")), \
             patch.object(v2, "run_arm", side_effect=fake_arm):
            rc = v2.run_effort_sweep(self._ns(), "PROMPT", [{"word": "w", "value": 1}], 1000)
        self.assertEqual(rc, 1)

    def test_sweep_uses_explicit_effort_list_without_discovery(self):
        seen = []

        def fake_arm(args, prompt, needles, budget, base, arm_i, n_arms):
            seen.append(args.reasoning_effort)
            g = {"verdict": "PASS", "strict_recall": 2048, "n_expected": 2048,
                 "finish_reason": "stop"}
            return 0, {"arm": arm_i, "grade": g}
        from unittest.mock import patch
        with patch.object(v2, "discover_supported_efforts",
                          side_effect=AssertionError("discovery must not be called")), \
             patch.object(v2, "run_arm", side_effect=fake_arm):
            rc = v2.run_effort_sweep(self._ns(effort_list="high,xhigh"), "PROMPT",
                                     [{"word": "w", "value": 1}], 1000)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, ["high", "xhigh"])

    def test_concurrency_requires_all_arms_to_pass(self):
        import time
        from unittest.mock import patch

        def make_fake(results):
            def fake_arm(args, prompt, needles, budget, base, arm_i, n_arms):
                time.sleep(0.05)
                self.assertTrue(args.no_idle_gate)   # concurrent arms must not gate idle
                recall = 2048 if results[arm_i] else 900
                g = {"verdict": "PASS" if recall == 2048 else "FAIL",
                     "strict_recall": recall, "n_expected": 2048,
                     "finish_reason": "stop"}
                return (0 if recall == 2048 else 1), {"arm": arm_i, "grade": g,
                                                      "timing": {"cached_tokens": 0,
                                                                 "pp_tps": 1.0, "tg_tps": 1.0}}
            return fake_arm
        with patch.object(v2, "run_arm", side_effect=make_fake([True, True])):
            rc = v2.run_concurrent_batch(self._ns(concurrency=2), "PROMPT",
                                         [{"word": "w", "value": 1}], 1000)
        self.assertEqual(rc, 0)
        with patch.object(v2, "run_arm", side_effect=make_fake([True, False])):
            rc = v2.run_concurrent_batch(self._ns(concurrency=2), "PROMPT",
                                         [{"word": "w", "value": 1}], 1000)
        self.assertEqual(rc, 1)


class TestPretest32k(unittest.TestCase):
    """Owner ruling 2026-12-28: quick 32K excerpt pre-test at concurrency 1,
    from no thinking up the ladder until the short-context needles are
    retrieved; only then run the big needle sweep."""

    @staticmethod
    def _ns(**kw):
        import argparse
        d = dict(out_prefix="/tmp/x", test="common-word-needle-retrieval",
                 corpus_path="corpora/x.json", corpus_sha="abc", vary_prompt=False,
                 base_url="http://x/v1", api_key=None, model="m", temperature=1.0,
                 seed=1234, thinking="on", reasoning_effort=None, include_subfloor=False,
                 effort_list=None, save_result=None, ctx=1048576,
                 pretest_tokens=32000, per_line_allow=128, max_tokens=0,
                 out_margin=1024, precheck={"verdict": "PRECHECK_OK"})
        d.update(kw)
        return argparse.Namespace(**d)

    def test_build_excerpt_is_prefix_with_needle_subset(self):
        story = [f"Filler {i}. " + "word " * 40 for i in range(30)]
        needles = [{"word": f"w{i}", "value": i, "pos": i / 40.0} for i in range(40)]
        hay, _ = v2.build_haystack(needles, story, 30000)
        tok = lambda t: max(1, len(t) // 4)
        prompt, sub, ptok, receipt = v2.build_excerpt(
            needles, hay, est_full=max(1, len(hay) // 4), tok=tok,
            target_tokens=2000, tol_frac=0.10)
        self.assertTrue(prompt.startswith(hay[:200]))
        self.assertGreaterEqual(len(sub), 1)
        self.assertLess(len(sub), len(needles))
        for x in sub:
            self.assertIn(v2.needle_line(x), prompt)
        self.assertIn(f"Produce {len(sub)} lines", prompt)
        self.assertEqual(receipt["prompt_tokens"], ptok)

    def test_pretest_starts_at_off_and_stops_at_first_pass_then_runs_big(self):
        from unittest.mock import patch
        story = [f"Filler {i}. " + "word " * 40 for i in range(30)]
        needles = [{"word": f"w{i}", "value": i, "pos": i / 10.0} for i in range(10)]
        hay, _ = v2.build_haystack(needles, story, 30000)
        prompt = hay + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
        seen, sweep = [], [0]

        def fake_arm(args, prompt_, needles_, budget, base, arm_i, n_arms):
            lvl = args.reasoning_effort
            seen.append(lvl)
            recall = len(needles_) if lvl == "medium" else 0
            g = {"verdict": "PASS" if recall == len(needles_) else "FAIL",
                 "strict_recall": recall, "n_expected": len(needles_),
                 "finish_reason": "stop"}
            return (0 if recall == len(needles_) else 1), {"arm": arm_i, "grade": g}

        def fake_sweep(*a, **k):
            sweep[0] += 1
            return 0

        with patch.object(v2, "discover_supported_efforts",
                          return_value=(["off", "low", "medium", "high", "xhigh"], "error")), \
             patch.object(v2, "count_tokens", lambda *a, **k: 32000), \
             patch.object(v2, "run_arm", side_effect=fake_arm), \
             patch.object(v2, "run_effort_sweep", side_effect=fake_sweep):
            rc = v2.run_pretest_gate(self._ns(), prompt, needles, 1000, 4096)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, ["off", "low", "medium"])   # no thinking first, climbed up
        self.assertEqual(sweep[0], 1)                       # big run happened after PASS

    def test_pretest_all_fail_skips_big_run(self):
        from unittest.mock import patch
        story = ["Filler " + "word " * 40 for _ in range(10)]
        needles = [{"word": f"w{i}", "value": i, "pos": i / 10.0} for i in range(10)]
        hay, _ = v2.build_haystack(needles, story, 30000)
        prompt = hay + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
        seen, sweep = [], [0]

        def fake_arm(args, prompt_, needles_, budget, base, arm_i, n_arms):
            seen.append(args.reasoning_effort)
            g = {"verdict": "FAIL", "strict_recall": 0, "n_expected": len(needles_),
                 "finish_reason": "stop"}
            return 1, {"arm": arm_i, "grade": g}

        def fake_sweep(*a, **k):
            sweep[0] += 1
            return 0

        with patch.object(v2, "discover_supported_efforts",
                          return_value=(["off", "low", "high"], "error")), \
             patch.object(v2, "count_tokens", lambda *a, **k: 32000), \
             patch.object(v2, "run_arm", side_effect=fake_arm), \
             patch.object(v2, "run_effort_sweep", side_effect=fake_sweep):
            rc = v2.run_pretest_gate(self._ns(), prompt, needles, 1000, 4096)
        self.assertEqual(rc, 1)
        self.assertEqual(seen, ["off", "low", "high"])   # tried every supported level
        self.assertEqual(sweep[0], 0)                    # big run skipped


class TestBuildHaystackDeep(unittest.TestCase):
    """Long-context validation job: --body-chars beyond one story pass must
    cycle the filler (the story corpus is ~371K tokens) instead of crashing."""

    def test_body_chars_beyond_story_capacity_cycles_filler(self):
        story = ["Story paragraph %d. %s" % (i, "word " * 60) for i in range(4)]
        needles = [{"word": f"needle{i}", "value": 1000 + i, "pos": i / 8.0}
                   for i in range(8)]
        hay, receipt = v2.build_haystack(needles, story, 60000)
        # last needle sits at pos 0.875 of the body, so the doc ends about there
        self.assertGreaterEqual(receipt["hay_chars"], 50000)
        for n in needles:
            self.assertIn(str(n["word"]), hay)
        # needles still spread across the document, not all at the tail
        self.assertLess(receipt["first"], 0.3)
        self.assertGreater(receipt["last"], 0.7)


class TestJobsSummaryEndToEnd(NeedlesFixture):
    def test_multi_arm_summary_carries_the_jobs_blocks(self):
        ep = FakeEndpoint(responder=echo_all_needles)
        try:
            path, _needles = self._synthetic_corpus(40)
            rc = self._run(ep, ["--corpus", path, "--repeats", "2", "--vary-prompt"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            jobs = result["jobs"]
            self.assertEqual(jobs["long_context"]["ctx"], 1048576)
            self.assertEqual(len(jobs["kv_cache"]["arms"]), 2)
            self.assertEqual(jobs["speed"]["pp_tps"]["n"], 2)
        finally:
            ep.close()


if __name__ == "__main__":
    unittest.main()
