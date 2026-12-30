#!/usr/bin/env python3
"""Named needle tests (requirement 1): registry, sha gate, token accounting
guard, miss-rate tables, and raw-text persistence.

Fixture-only: pure functions are called directly; the end-to-end drives the
real client script against the local fake endpoint (no GPU).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import test_needles_v2 as v2          # noqa: E402
from fake_endpoint import (FakeEndpoint, NEEDLE_LINE_RE, varying_reply,  # noqa: E402
                           echo_all_needles)

CORPORA = ROOT / "corpora"


class TestNamedRegistry(unittest.TestCase):
    def test_both_named_tests_registered_with_sha_and_corpus(self):
        self.assertIn("common-word-needle-retrieval", v2.NAMED_TESTS)
        self.assertIn("codeword-needle-retrieval", v2.NAMED_TESTS)
        for name, t in v2.NAMED_TESTS.items():
            self.assertEqual(len(t["sha256"]), 64, name)
            self.assertTrue((CORPORA / t["corpus"]).exists(), name)

    def test_recorded_sha_matches_disk(self):
        # The given reference hash for the common corpus, pinned here as the
        # single source of truth the registry must agree with.
        self.assertEqual(
            v2.NAMED_TESTS["common-word-needle-retrieval"]["sha256"],
            "80281064c210aaad2ad13d7cb3682af09e3082efcc8169d00683ac38c3a79f21")
        for name, t in v2.NAMED_TESTS.items():
            self.assertEqual(v2.corpus_sha256(str(CORPORA / t["corpus"])),
                             t["sha256"], name)

    def test_verify_corpus_sha_passes_on_vendored_copy(self):
        for name, t in v2.NAMED_TESTS.items():
            got = v2.verify_corpus_sha(str(CORPORA / t["corpus"]), t["sha256"])
            self.assertEqual(got, t["sha256"])

    def test_verify_corpus_sha_fails_loudly_on_tamper(self):
        t = v2.NAMED_TESTS["common-word-needle-retrieval"]
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "tampered.json"
            data = json.loads((CORPORA / t["corpus"]).read_text())
            data["needles"][0]["value"] = 11111          # silent content change
            bad.write_text(json.dumps(data))
            with self.assertRaises(SystemExit) as cm:
                v2.verify_corpus_sha(str(bad), t["sha256"])
            self.assertIn("FATAL", str(cm.exception))
            self.assertIn("sha256", str(cm.exception).lower())

    def test_resolve_named_test_unknown_name(self):
        with self.assertRaises(SystemExit):
            v2.resolve_named_test("no-such-test")

    def test_prompt_length_ladder_registered_with_own_corpus_and_target(self):
        # Owner directive 2026-12-28: 128K/192K/256K/384K prompt lengths, each
        # with its own corpus, calibrated target and distinct seed.
        labels = [x[0] for x in v2.LENGTH_LADDER]
        self.assertEqual(labels, ["128k", "192k", "256k", "384k"])
        seens = []
        for label, name, file, sha, target in v2.LENGTH_LADDER:
            self.assertIn(name, v2.NAMED_TESTS)
            t = v2.NAMED_TESTS[name]
            self.assertEqual(t["corpus"], file)
            self.assertEqual(t["sha256"], sha)
            self.assertEqual(t["target_prompt_tokens"], target)
            self.assertEqual(t["length_label"], label.upper())
            self.assertEqual(v2.CALIBRATION_PINS[name]["prompt_tokens"], target)
            expected_n = target * v2.LENGTH_NEEDLES_PER_128K // 128_000
            self.assertEqual(t["expected_needles"], expected_n)
            self.assertNotIn("min_completion_budget", v2.CALIBRATION_PINS[name])
            seens.append(file)
        self.assertEqual(len(set(seens)), 4)
        for label, f in zip(labels, seens):
            d = json.loads((CORPORA / f).read_text())
            self.assertEqual(d["params"]["seed"], int(label[:-1]))
            self.assertEqual(len(d["needles"]),
                             int(label[:-1]) * v2.LENGTH_NEEDLES_PER_128K // 128)
            self.assertEqual({x["kind"] for x in d["needles"]}, {"two-word-key"})
            for x in d["needles"]:
                self.assertEqual(x["word"].count("-"), 1, x["word"])
        self.assertEqual(sorted(v2.LENGTH_TEST_NAMES), sorted(["common-word-needle-128k",
                                                               "common-word-needle-192k",
                                                               "common-word-needle-256k",
                                                               "common-word-needle-384k"]))

    def test_quick_needle_tests_outside_main_ladder(self):
        # Owner directive 2026-12-28 + 2026-12-30: standalone 8K/16K/32K/64K
        # quick tests derived by excerpting the longest ladder corpus (384K,
        # 3072 needles); exact planted-needle counts (64/128/256/512),
        # approximate context length; saved text-file byte-offset vs
        # needle-count record.
        labels = [x[0] for x in v2.QUICK_EXCERPT_TESTS]
        self.assertEqual(labels, ["8k", "16k", "32k", "64k"])
        for name in ("quick-needle-8k", "quick-needle-16k",
                     "quick-needle-32k", "quick-needle-64k"):
            self.assertNotIn(name, v2.LENGTH_TEST_NAMES)
        longest = v2.NAMED_TESTS["common-word-needle-384k"]
        for label, name, needles, approx in v2.QUICK_EXCERPT_TESTS:
            self.assertIn(name, v2.NAMED_TESTS)
            t = v2.NAMED_TESTS[name]
            self.assertEqual(t["corpus"], longest["corpus"])
            self.assertEqual(t["sha256"], longest["sha256"])
            self.assertEqual(t["excerpt_needles"], needles)
            self.assertEqual(t["expected_needles"], needles)
            self.assertEqual(t["approx_prompt_tokens"], approx)
            self.assertEqual(t["quick_label"], label.upper())
            self.assertNotIn("target_prompt_tokens", t)
            self.assertNotIn(name, v2.CALIBRATION_PINS)
            idx_path = CORPORA / t["excerpt_index"]
            ref_path = CORPORA / t["excerpt_reference"]
            self.assertTrue(idx_path.exists(), name)
            self.assertTrue(ref_path.exists(), name)
            sub_path = CORPORA / t["subset_corpus"]
            self.assertTrue(sub_path.exists(), name)
            self.assertEqual(v2.corpus_sha256(str(sub_path)), t["subset_sha256"], name)
            idx = json.loads(idx_path.read_text())
            self.assertEqual(idx["source_sha256"], t["sha256"])
            self.assertEqual(idx["total_needles"], 3072)
            self.assertEqual(idx["excerpt_targets"][label]["needle_count"], needles)
            self.assertEqual(idx["excerpt_targets"][label]["prefix_has_needles"], needles)
            # Offline exact-needle proof: prefix contains exactly N planted
            # needle lines, subset has N needles, guard verifies, no dupes.
            meta = v2.NAMED_TESTS[name]
            prefix, words, ex_target, _idx = v2.load_excerpt_reference(meta)
            corpus = json.loads((CORPORA / longest["corpus"]).read_text())
            subset = [x for x in corpus["needles"] if x["word"] in words]
            subset.sort(key=lambda x: x["pos"])
            self.assertEqual(len(subset), needles)
            self.assertEqual(len(words), needles)
            sub_doc = json.loads(sub_path.read_text())
            self.assertEqual(sub_doc["needles"], subset, name)
            for x in subset:
                self.assertEqual(prefix.count(v2.needle_line(x)), 1)
            self.assertEqual(prefix.count("The secret codeword for"), needles)
            self.assertEqual(ex_target["needle_count"], needles)
            prompt = prefix + "\n\n" + v2.ASK_TEMPLATE.format(n=needles) + "\n"
            import needle_guard
            g = needle_guard.guard(subset, prompt)
            self.assertTrue(g["ok"], name)
        self.assertEqual(sorted(v2.QUICK_TEST_NAMES),
                         sorted(["quick-needle-8k", "quick-needle-16k",
                                 "quick-needle-32k", "quick-needle-64k"]))

    def test_short_quick_preflight_has_no_output_limit(self):
        # Owner directive 2026-12-30: no requester max_tokens, no output
        # budget floor. 8K/16K must preflight OK even with tiny ctx room.
        self.assertTrue(v2.preflight_guard(None, 8000, 131072)["ok"])
        self.assertTrue(v2.preflight_guard(None, 16000, 131072)["ok"])
        self.assertTrue(v2.preflight_guard("quick-needle-8k", 8000, 65536)["ok"])
        self.assertTrue(v2.preflight_guard("quick-needle-16k", 16000, 65536)["ok"])
        self.assertTrue(v2.preflight_guard("quick-needle-8k", 8000, 32768)["ok"])
        # Only ctx fit (prompt + safety margin) can refuse:
        self.assertEqual(v2.preflight_guard(None, 32768, 32768)["verdict"],
                         "PRECHECK_CTX_FIT")


class TestCorpusShape(unittest.TestCase):
    """Boundary check: verify the data where it enters."""

    def test_codeword_corpus_has_token_field_stratified_5_to_64(self):
        d = json.loads((CORPORA / "corpus-maxcodeword-tokens-s5150.json").read_text())
        toks = [x["tokens"] for x in d["needles"]]
        self.assertTrue(all(5 <= t <= 64 for t in toks))
        self.assertEqual(len(d["needles"]), 2048)

    def test_common_corpus_kinds(self):
        # Owner directive 2026-12-28: every key is two common words + unique key.
        t = v2.NAMED_TESTS["common-word-needle-retrieval"]
        d = json.loads((CORPORA / t["corpus"]).read_text())
        self.assertEqual(d.get("key_format"), "two-common-word+key")
        kinds = {x["kind"] for x in d["needles"]}
        self.assertEqual(kinds, {"two-word-key"})
        for x in d["needles"]:
            self.assertEqual(x["word"].count("-"), 1, x["word"])


class TestTokenAccountingGuard(unittest.TestCase):
    """The grader-blind-spot gate: parsed text tokens vs usage.completion_tokens."""

    def test_real_incident_numbers_fail_loudly(self):
        # Today's blind spot: grader read only 'content' -> 10,555 tokens while
        # the request consumed 98,223. The guard must reject that.
        r = v2.check_token_accounting(10_555, 98_223, tol=0.20)
        self.assertFalse(r["ok"])
        self.assertGreater(r["divergence"], 0.20)

    def test_consistent_counts_pass(self):
        self.assertTrue(v2.check_token_accounting(98_000, 98_223, tol=0.20)["ok"])
        self.assertTrue(v2.check_token_accounting(80_000, 98_223, tol=0.20)["ok"])  # 18.6%

    def test_boundary_is_strictly_more_than_20_percent(self):
        self.assertTrue(v2.check_token_accounting(80_000, 100_000, tol=0.20)["ok"])   # exactly 20%
        self.assertFalse(v2.check_token_accounting(79_000, 100_000, tol=0.20)["ok"])  # 21%

    def test_missing_usage_is_skipped_not_failed(self):
        r = v2.check_token_accounting(1000, 0, tol=0.20)
        self.assertTrue(r["ok"])                 # cannot diverge against nothing
        self.assertEqual(r["status"], "skipped-no-usage")
        r2 = v2.check_token_accounting(1000, None, tol=0.20)
        self.assertTrue(r2["ok"])


class TestMissTables(unittest.TestCase):
    def _needles(self):
        # 20 needles: tokens stratified, positions across the whole document
        rows = []
        for i in range(20):
            rows.append({"word": f"kw{i}", "value": 10000 + i, "pos": i / 20.0,
                         "kind": "codeword", "tokens": 5 + (i % 60)})
        return rows

    def test_token_length_bins_cover_5_to_64(self):
        needles = self._needles()
        grade = {"absent": ["kw0", "kw3"], "wrong_value": ["kw7"], "fabricated": [],
                 "parsed": {f"kw{i}": str(10000 + i) for i in range(20)
                            if i not in (0, 3, 7)}}
        bins = v2.token_length_bins(needles, grade)
        self.assertTrue(bins)
        self.assertEqual(bins[0]["lo"], 5)
        self.assertEqual(bins[-1]["hi"], 64)
        exp = sum(b["expected"] for b in bins)
        self.assertEqual(exp, 20)
        self.assertEqual(sum(b["missed"] for b in bins), 3)
        # kw0 has tokens=5 -> bin starting at 5 must carry a miss
        first = bins[0]
        self.assertGreater(first["miss_rate"], 0)
        for b in bins:
            self.assertIn("miss_rate", b)

    def test_position_decile_table_has_denominators(self):
        needles = self._needles()
        grade = {"absent": ["kw0"], "wrong_value": [], "fabricated": []}
        dec = v2.position_decile_table(needles, grade)
        self.assertEqual(len(dec), 10)
        self.assertEqual(sum(d["expected"] for d in dec), 20)
        self.assertEqual(sum(d["missed"] for d in dec), 1)
        self.assertAlmostEqual(dec[0]["miss_rate"], 0.5)   # kw0 pos 0.0, decile 0 has 2 needles
        self.assertEqual(dec[9]["miss_rate"], 0.0)

    def test_zero_expected_bin_has_null_rate_not_crash(self):
        needles = [{"word": "a", "value": 12345, "pos": 0.5, "kind": "codeword", "tokens": 9}]
        grade = {"absent": [], "wrong_value": [], "fabricated": []}
        bins = v2.token_length_bins(needles, grade)
        empties = [b for b in bins if b["expected"] == 0]
        self.assertTrue(empties)
        self.assertIsNone(empties[0]["miss_rate"])


class TestEndToEndAgainstFakeEndpoint(unittest.TestCase):
    """Drive the real client script; assert on artifacts on disk (the store the
    requirement names), not on the script's own prints."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, extra):
        cmd = [sys.executable, str(ROOT / "test_needles_v2.py"),
               "--base-url", self.ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "arm"),
               "--body-chars", "40000", "--save-result",
               str(Path(self.tmp.name) / "result.json")] + extra
        env = dict(os.environ)
        env.pop("QC_API_KEY", None)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                              cwd=str(ROOT), env=env)

    def test_common_word_named_test_green_path(self):
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(["--test", "common-word-needle-retrieval"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertEqual(g["verdict"], "PASS")
            self.assertEqual(g["strict_recall"], g["n_expected"])
            self.assertEqual(g["absent"], [])
            self.assertEqual(g["fabricated"], [])
            self.assertEqual(g["duplicates"], 0)
            self.assertEqual(g["corpus_sha256"],
                             "80281064c210aaad2ad13d7cb3682af09e3082efcc8169d00683ac38c3a79f21")
        finally:
            self.ep.close()

    def test_truncated_arm_is_graded_partially(self):
        """finish=length must grade observed content, not refuse the arm."""
        def partial_length(body, i):
            prompt = body["messages"][0]["content"]
            lines = [f"{w}: {v}" for w, v in NEEDLE_LINE_RE.findall(prompt)][:20]
            content = "\n".join(lines) + "\n"
            ct = max(1, len(content) // 4)
            return {
                "choices": [{"message": {"content": content,
                                         "reasoning_content": ""},
                             "finish_reason": "length"}],
                "usage": {"prompt_tokens": max(1, len(prompt) // 4),
                          "completion_tokens": ct,
                          "total_tokens": max(1, len(prompt) // 4) + ct},
            }
        self.ep = FakeEndpoint(responder=partial_length)
        try:
            rc = self._run(["--test", "common-word-needle-retrieval"])
            self.assertEqual(rc.returncode, 5, rc.stdout + rc.stderr)
            self.assertIn("PARTIAL_TRUNCATED", rc.stdout + rc.stderr)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertTrue(g.get("truncated"))
            self.assertTrue(g.get("partial"))
            self.assertEqual(g["strict_recall"], 20)
            self.assertEqual(g["finish_reason"], "length")
            self.assertEqual(g["verdict"], "FAIL")
            summary = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(summary["arm"]["grade"]["strict_recall"], 20)
            self.assertEqual(summary["arm"]["grade"]["truncated"], True)
        finally:
            self.ep.close()

    def test_raw_text_persisted_content_and_reasoning(self):
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            # --allow-calibration-drift: the fake //4 tokenizer cannot reproduce
            # the pinned 264,687-token prompt; this fixture tests persistence,
            # not calibration (the refusal itself is proven in TestPreflight).
            rc = self._run(["--test", "codeword-needle-retrieval",
                            "--allow-calibration-drift"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            base = Path(self.tmp.name) / "arm"
            answer = (base.parent / "arm.answer.txt").read_text()
            reasoning = (base.parent / "arm.reasoning.txt").read_text()
            raw = json.loads((base.parent / "arm.raw.json").read_text())
            self.assertIn(": ", answer)                        # content persisted
            self.assertIn("Scanning the archive", reasoning)   # reasoning persisted TOO
            self.assertIn("choices", raw)                      # full raw response persisted
            g = json.loads((base.parent / "arm.grade.json").read_text())
            self.assertIn("answer_sha256", g)
            self.assertIn("reasoning_sha256", g)
        finally:
            self.ep.close()

    def test_codeword_reports_bins_and_decile_tables(self):
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(["--test", "codeword-needle-retrieval",
                            "--allow-calibration-drift"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertIn("token_length_bins", g)
            self.assertIn("position_deciles", g)
            self.assertEqual(g["token_length_bins"][0]["lo"], 5)
            self.assertEqual(g["token_length_bins"][-1]["hi"], 64)
            self.assertEqual(len(g["position_deciles"]), 10)
            # printed report carries the tables too (operator sees them live)
            self.assertIn("token-length", rc.stdout.lower())
            self.assertIn("decile", rc.stdout.lower())
        finally:
            self.ep.close()

    def test_loud_fail_when_grader_blind_spot(self):
        """The 10,555-vs-98,223 case: usage claims 98,223 completion tokens but
        the returned content+reasoning text accounts for only ~10k. Must exit
        non-zero with a loud TOKEN_ACCOUNTING error, AFTER persisting raw text."""
        def blind(body, i):
            content = "kw0: 12345\n" * 2600            # ~10.4k chars => ~2.6k est tokens
            return {  # deliberately inconsistent usage: claims far more than the text holds
                "choices": [{"message": {"content": content, "reasoning_content": ""},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40000, "completion_tokens": 98_223},
            }
        self.ep = FakeEndpoint(responder=blind)
        try:
            rc = self._run(["--test", "common-word-needle-retrieval"])
            self.assertNotEqual(rc.returncode, 0)
            self.assertIn("TOKEN_ACCOUNTING", rc.stdout + rc.stderr)
            # raw text still persisted before the loud fail (N1-N5 lesson):
            base = Path(self.tmp.name) / "arm"
            self.assertTrue((base.parent / "arm.answer.txt").exists())
            self.assertTrue((base.parent / "arm.raw.json").exists())
        finally:
            self.ep.close()

    def test_unknown_test_name_fails_loudly(self):
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(["--test", "not-a-real-test"])
            self.assertNotEqual(rc.returncode, 0)
            self.assertIn("not-a-real-test", rc.stdout + rc.stderr)
        finally:
            self.ep.close()


class TestPreflight(unittest.TestCase):
    """Bug 2 (2026-12-18; revised 2026-12-30): the live codeword battery built
    prompt_tokens=369,385 (verified arms: 264,687) and ran three empty-content
    arms. The guard still aborts BEFORE any send on calibration drift or a
    prompt that cannot fit the served context. The requester no longer sends
    or enforces any output token budget/max_tokens (owner directive 2026-12-30:
    let the model decide the upper limit; requester caps caused false
    finish=length / EMPTY_CONTENT failures)."""

    CODEWORD = "codeword-needle-retrieval"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, extra):
        cmd = [sys.executable, str(ROOT / "test_needles_v2.py"),
               "--base-url", self.ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "arm"),
               "--body-chars", "40000", "--save-result",
               str(Path(self.tmp.name) / "result.json")] + extra
        env = dict(os.environ)
        env.pop("QC_API_KEY", None)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                              cwd=str(ROOT), env=env)

    # ---- pure function ----
    def test_today_live_failure_aborts_as_calibration_drift(self):
        g = v2.preflight_guard(self.CODEWORD, 369_385, 524_288)
        self.assertFalse(g["ok"])
        self.assertEqual(g["verdict"], "PRECHECK_CALIBRATION_DRIFT")
        self.assertIn("264687", g["reason"])
        self.assertGreater(g["pin"]["drift_frac"], 0.01)

    def test_known_good_config_passes(self):
        g = v2.preflight_guard(self.CODEWORD, 264_687, 524_288)
        self.assertTrue(g["ok"], g["reason"])
        self.assertEqual(g["verdict"], "PRECHECK_OK")

    def test_calibration_boundary_is_strictly_one_percent(self):
        inside = v2.preflight_guard(self.CODEWORD, 267_000, 524_288)  # +0.87%
        self.assertTrue(inside["ok"], inside["reason"])
        outside = v2.preflight_guard(self.CODEWORD, 267_500, 524_288)  # +1.06%
        self.assertEqual(outside["verdict"], "PRECHECK_CALIBRATION_DRIFT")

    def test_no_output_budget_floor_on_unpinned_or_pinned_runs(self):
        # Owner directive 2026-12-30: no requester max_tokens / budget floor.
        # A short 8K prompt on a 32K-context tiny model must pass preflight.
        for name, ptok, ctx in ((None, 8000, 32768), (None, 100_000, 1_048_576),
                                (self.CODEWORD, 264_687, 524_288),
                                ("quick-needle-8k", 8000, 32768),
                                ("quick-needle-16k", 16000, 65536)):
            g = v2.preflight_guard(name, ptok, ctx)
            self.assertTrue(g["ok"], (name, g["reason"]))
            self.assertEqual(g["verdict"], "PRECHECK_OK")

    def test_ctx_fit_guard_is_generic(self):
        g = v2.preflight_guard(None, 524_000, 524_288)   # +1024 margin > ctx
        self.assertEqual(g["verdict"], "PRECHECK_CTX_FIT")
        g2 = v2.preflight_guard(self.CODEWORD, 524_000, 524_288)
        self.assertEqual(g2["verdict"], "PRECHECK_CALIBRATION_DRIFT")  # drift gate first
        g3 = v2.preflight_guard(self.CODEWORD, 524_000, 524_288,
                                enforce_calibration=False)
        self.assertEqual(g3["verdict"], "PRECHECK_CTX_FIT")
        # pinned codeword at known-good prompt passes ctx fit
        self.assertTrue(v2.preflight_guard(self.CODEWORD, 264_687, 524_288)["ok"])

    def test_drift_escape_keeps_ctx_fit(self):
        g = v2.preflight_guard(self.CODEWORD, 369_385, 524_288,
                               enforce_calibration=False)
        self.assertTrue(g["ok"], g["reason"])               # diagnostic pass-through
        g2 = v2.preflight_guard(self.CODEWORD, 524_000, 524_288,
                                enforce_calibration=False)
        self.assertEqual(g2["verdict"], "PRECHECK_CTX_FIT")  # never bypassed

    # ---- end to end against the fake endpoint ----
    def test_codeword_refuses_drifted_prompt_before_any_send(self):
        """--body-chars 40000 builds a far-too-small prompt vs the pin: the
        client must exit 10 with the named verdict and send ZERO chat requests."""
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(["--test", self.CODEWORD])       # no drift flag
            self.assertEqual(rc.returncode, 10, rc.stdout + rc.stderr)
            self.assertIn("PRECHECK_CALIBRATION_DRIFT", rc.stdout)
            self.assertIn("PRECHECK REFUSED", rc.stdout)
            self.assertEqual(self.ep.chat_bodies(), [])     # never sent a timed request
        finally:
            self.ep.close()

    def test_codeword_proceeds_with_explicit_drift_ack(self):
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(["--test", self.CODEWORD, "--allow-calibration-drift"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("--allow-calibration-drift is ACTIVE", rc.stdout)
            self.assertIn("NOT qualification-comparable", rc.stdout)
            s = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(s["precheck"]["verdict"], "PRECHECK_OK")
            self.assertEqual(len(self.ep.chat_bodies()), 1)  # this time it DID run
        finally:
            self.ep.close()

    def test_common_word_named_test_is_not_pinned(self):
        """Only the codeword corpus has an owner calibration pin; common-word
        must keep running at whatever size --body-chars gives it (generic
        floors only). Guards against over-pinning the registry."""
        self.ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(["--test", "common-word-needle-retrieval"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("PRECHECK: PRECHECK_OK", rc.stdout)
        finally:
            self.ep.close()


class TestAnswerContractAndUniformPlacement(unittest.TestCase):
    def _needles(self, n=40):
        return [{"word": f"word{i}-word{i}", "value": 10000 + i, "pos": i / float(n),
                 "kind": "two-word-key"}
                for i in range(n)]

    def test_haystack_and_ask_use_secret_codeword_word_colon_number(self):
        needles = self._needles()
        story = [f"Filler {i}. " + "word " * 50 for i in range(20)]
        hay, _ = v2.build_haystack(needles, story, 30000)
        for x in needles:
            self.assertEqual(v2.needle_line(x),
                             f"The secret codeword for {x['word']} is the number {x['value']}.")
            self.assertIn(v2.needle_line(x), hay)
        self.assertNotIn("The archive entry for", hay)
        ask = v2.ASK_TEMPLATE.format(n=len(needles))
        self.assertIn("The secret codeword for", ask)
        self.assertIn("<word>: <number>", ask)

    def test_grader_matches_word_colon_number_not_arrow(self):
        needles = self._needles(3)
        good = "\n".join(f"{x['word']}: {x['value']}" for x in needles)
        g = v2.grade(good, needles)
        self.assertEqual(g["strict_recall"], 3)
        self.assertEqual(g["verdict"], "PASS")
        wrong = "\n".join(f"{x['word']} => {x['value']}" for x in needles)
        g2 = v2.grade(wrong, needles)
        self.assertEqual(g2["strict_recall"], 0)
        self.assertEqual(g2["verdict"], "FAIL")

    def test_pass_allows_at_most_0_25_percent_missing(self):
        needles = self._needles(1000)
        lines = [f"{x['word']}: {x['value']}" for x in needles]
        # 2/1000 = 0.2% missed -> PASS (floor(0.25% of 1000) = 2)
        g1 = v2.grade("\n".join(lines[2:]), needles)
        self.assertEqual(g1["strict_recall"], 998)
        self.assertEqual(g1["missed"], 2)
        self.assertEqual(g1["verdict"], "PASS")
        self.assertEqual(g1["miss_tolerance_frac"], 0.0025)
        # 3/1000 = 0.3% missed -> FAIL
        g2 = v2.grade("\n".join(lines[3:]), needles)
        self.assertEqual(g2["strict_recall"], 997)
        self.assertEqual(g2["verdict"], "FAIL")
        # Exact boundary at n=400: 1/400 = 0.25% PASS; 2/400 = 0.5% FAIL.
        needles400 = self._needles(400)
        lines400 = [f"{x['word']}: {x['value']}" for x in needles400]
        self.assertEqual(v2.grade("\n".join(lines400[1:]), needles400)["verdict"], "PASS")
        self.assertEqual(v2.grade("\n".join(lines400[2:]), needles400)["verdict"], "FAIL")
        # A wrong value counts as a miss; 1 wrong value is within 0.25% at n=1000.
        bad = lines[:-1] + [f"{needles[-1]['word']}: 99999"]
        self.assertEqual(v2.grade("\n".join(bad), needles)["verdict"], "PASS")
        # Fabricated and duplicate lines still fail even with zero misses.
        full = "\n".join(lines)
        self.assertEqual(v2.grade(full + "\nbogus-key: 12345", needles)["verdict"], "FAIL")
        self.assertEqual(v2.grade(full + "\n" + lines[0], needles)["verdict"], "FAIL")

    def test_needles_uniformly_distributed_across_context(self):
        needles = self._needles(40)
        story = [f"Filler {i}. " + "word " * 50 for i in range(20)]
        hay, receipt = v2.build_haystack(needles, story, 30000)
        self.assertTrue(receipt["uniform"], receipt)
        expected = 1.0 / len(needles)
        self.assertLessEqual(receipt["gap_max"], 1.2 * expected)
        self.assertLess(receipt["first"], 0.05)
        self.assertGreater(receipt["last"], 0.90)


if __name__ == "__main__":
    unittest.main()
