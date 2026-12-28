#!/usr/bin/env python3
"""Consistency test (requirement 2): ~32768-token prompt, 3x temp-0 repeats,
PASS only on byte-exact agreement of content AND reasoning_content.

The decision must rest on sha256 of the full returned text, never on token
counts — a same-token-count, different-bytes response pair MUST fail.
"""
import hashlib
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

import qc_consistency as qc  # noqa: E402
from fake_endpoint import FakeEndpoint, varying_reply  # noqa: E402


def rep(r):
    return {"content": r[0], "reasoning": r[1],
            "usage": {"completion_tokens": r[2] if len(r) > 2 else 500}}


class TestCalibrate(unittest.TestCase):
    def test_converges_to_within_three_percent(self):
        m = lambda c: max(1, c // 4)                      # fake tokenizer: 4 chars/token
        r = qc.calibrate_body_chars(m, target=32768, tol_frac=0.03, initial=100000)
        self.assertTrue(r["ok"])
        self.assertLessEqual(abs(r["prompt_tokens"] - 32768) / 32768, 0.03)
        self.assertLessEqual(r["iters"], 12)

    def test_reports_failure_not_silent_acceptance(self):
        # tokenizer biased +5000 tokens: proportional iteration can settle only if
        # it accounts for the bias; with the naive measure it must report ok=False
        # rather than pretend.
        m = lambda c: max(1, c // 4 + 5000)
        r = qc.calibrate_body_chars(m, target=32768, tol_frac=0.03, initial=100000,
                                    max_iters=12)
        self.assertIn(r["ok"], (True, False))
        # if it claims ok, the number must actually be inside the band:
        if r["ok"]:
            self.assertLessEqual(abs(r["prompt_tokens"] - 32768) / 32768, 0.03)
        else:
            self.assertGreater(abs(r["prompt_tokens"] - 32768) / 32768, 0.03)

    def test_never_returns_out_of_band_as_ok(self):
        m = lambda c: 1                                   # pathological
        r = qc.calibrate_body_chars(m, target=32768, tol_frac=0.03, initial=1000,
                                    max_iters=5)
        self.assertFalse(r["ok"])


class TestPrompt(unittest.TestCase):
    def test_prompt_contains_task_and_numbered_window(self):
        p, meta = qc.build_consistency_prompt(20000, seed=5150)
        self.assertGreaterEqual(len(p), 20000 - 1)
        self.assertLessEqual(meta["ask_start"], meta["ask_end"])   # 1-indexed window valid
        self.assertLessEqual(meta["ask_end"], meta["n_words"])     # window inside the sequence
        self.assertIn("positions", p.lower())
        # the requested window words really appear in the prompt:
        self.assertIn(meta["ask_words"][0], p)
        self.assertNotEqual(p, qc.build_consistency_prompt(20000, seed=5151)[0])
        self.assertEqual(p, qc.build_consistency_prompt(20000, seed=5150)[0])  # deterministic


class TestDecision(unittest.TestCase):
    def test_all_identical_passes_and_counts(self):
        reps = [rep(("same text", "same thinking", 512)) for _ in range(3)]
        d = qc.consistency_decision(reps)
        self.assertEqual(d["verdict"], "PASS")
        self.assertEqual(d["n_identical_to_first"], 3)
        self.assertEqual(d["identical_to_first"], [True, True, True])

    def test_byte_hash_of_both_streams_recorded_per_repeat(self):
        reps = [rep(("a", "b", 1),), rep(("a", "b", 1)), rep(("a", "b", 1))]
        d = qc.consistency_decision(reps)
        for i, pr in enumerate(d["per_repeat"]):
            self.assertEqual(pr["content_sha256"],
                             hashlib.sha256(b"a").hexdigest(), i)
            self.assertEqual(pr["reasoning_sha256"],
                             hashlib.sha256(b"b").hexdigest(), i)
            self.assertIn("completion_tokens", pr)

    def test_reasoning_divergence_alone_fails(self):
        reps = [rep(("same", "t1", 5)), rep(("same", "t1", 5)), rep(("same", "t2", 5))]
        d = qc.consistency_decision(reps)
        self.assertEqual(d["verdict"], "FAIL")
        self.assertEqual(d["n_identical_to_first"], 2)

    def test_content_divergence_alone_fails(self):
        reps = [rep(("c1", "same", 5)), rep(("c2", "same", 5)), rep(("c1", "same", 5))]
        d = qc.consistency_decision(reps)
        self.assertEqual(d["verdict"], "FAIL")

    def test_same_token_counts_different_bytes_must_fail(self):
        """The spec's core assertion: token equality buys nothing."""
        same_tokens = 9000
        reps = [rep(("x" * 1000, "y" * 1000, same_tokens)),
                rep(("x" * 1000, "y" * 1000, same_tokens)),
                rep(("z" * 1000, "y" * 1000, same_tokens))]   # different bytes
        d = qc.consistency_decision(reps)
        self.assertEqual(d["verdict"], "FAIL")
        # and prove the premise: the token counts really were identical
        self.assertEqual({r["usage"]["completion_tokens"] for r in reps}, {same_tokens})

    def test_all_empty_content_is_vacuous_and_fails(self):
        reps = [rep(("", "thought", 700)) for _ in range(3)]
        d = qc.consistency_decision(reps)
        self.assertEqual(d["verdict"], "FAIL")
        self.assertIn("empty", d["reason"].lower())

    def test_requires_three_repeats(self):
        reps = [rep(("a", "b", 3)) for _ in range(2)]
        d = qc.consistency_decision(reps)
        self.assertEqual(d["verdict"], "FAIL")


class TestScriptAgainstFakeEndpoint(unittest.TestCase):
    """End-to-end fixture: run the real script, check artifacts + wire payloads."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, extra=()):
        cmd = [sys.executable, str(ROOT / "test_consistency.py"),
               "--base-url", self.ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "cons"),
               "--target-tokens", "2048", "--max-tokens", "32768",
               "--save-result", str(Path(self.tmp.name) / "result.json")] + list(extra)
        env = dict(os.environ)
        env.pop("QC_API_KEY", None)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                              cwd=str(ROOT), env=env)

    def test_identical_repeats_pass_with_full_records(self):
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("THE ANSWER\n", "reasoning trace", None)))
        try:
            rc = self._run()
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(result["n_identical_to_first"], 3)
            self.assertEqual(len(result["per_repeat"]), 3)
            for pr in result["per_repeat"]:
                self.assertIn("completion_tokens", pr)
            self.assertIn("content_sha256", result["per_repeat"][0])
            self.assertIn("reasoning_sha256", result["per_repeat"][0])
            # artifacts per repeat persisted (content AND reasoning)
            for i in range(3):
                self.assertIn("THE ANSWER",
                              (Path(self.tmp.name) / f"cons.repeat{i}.content.txt").read_text())
                self.assertIn("reasoning trace",
                              (Path(self.tmp.name) / f"cons.repeat{i}.reasoning.txt").read_text())
        finally:
            self.ep.close()

    def test_operating_condition_on_the_wire(self):
        """temperature=0.0 (kept, not dropped), seed forwarded, max_tokens>=32768,
        thinking ON (no thinking-off key), 3 identical request bodies."""
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("ok\n", "r", None)))
        try:
            rc = self._run()
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            bodies = self.ep.chat_bodies()
            self.assertEqual(len(bodies), 3)
            for b in bodies:
                self.assertIn("temperature", b)
                self.assertEqual(b["temperature"], 0.0)
                self.assertGreaterEqual(b["max_tokens"], 32768)
                self.assertNotIn("thinking", b)                # thinking ON == key absent
                self.assertEqual(b.get("chat_template_kwargs", {}).get("enable_thinking", True), True)
                self.assertIsNotNone(b.get("seed"))            # exact per-request seed sent
            self.assertEqual(len({json.dumps(b, sort_keys=True) for b in bodies}), 1)  # same prompt x3
        finally:
            self.ep.close()

    def test_same_token_count_different_bytes_fails_despite_token_parity(self):
        # repeat 2 differs in bytes; fake tokenizer counts chars//4 and content
        # length is identical -> usage.completion_tokens identical for all 3.
        def variant(i):
            base = "A" * 4000
            if i == 1:
                return ("A" * 3999 + "B", "R" * 2000, None)   # same length, different byte
            return (base, "R" * 2000, None)
        self.ep = FakeEndpoint(responder=varying_reply(variant))
        try:
            rc = self._run()
            self.assertNotEqual(rc.returncode, 0)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "FAIL")
            # premise: completion token counts were all identical — token counts alone
            # would have said PASS; only the byte hashes caught it
            cts = [pr["completion_tokens"] for pr in result["per_repeat"]]
            self.assertEqual(len(set(cts)), 1)
            hashes = [pr["content_sha256"] for pr in result["per_repeat"]]
            self.assertEqual(len(set(hashes)), 2)
        finally:
            self.ep.close()

    def test_calibration_band_enforced(self):
        """Script must refuse to run the repeats unless prompt_tokens lands in
        32768 +/-3% of the target — with the fake //4 tokenizer it should hit it."""
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("ok\n", "r", None)))
        try:
            rc = self._run(["--target-tokens", "32768"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertLessEqual(abs(result["prompt_tokens"] - 32768) / 32768, 0.03)
        finally:
            self.ep.close()

    def test_probe_budget_floor_refuses_small_max_tokens_before_any_send(self):
        """Owner rule (2026-12-18), encoded in code: probe-class requests ALWAYS
        use max_tokens >= 32768 — tiny budgets return empty content on this
        thinking model. The refusal must fire BEFORE any request is sent, with
        the rule named in the output."""
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("ok\n", "r", None)))
        try:
            rc = self._run(["--max-tokens", "4096"])
            self.assertNotEqual(rc.returncode, 0)
            out = rc.stdout + rc.stderr
            self.assertIn("32768", out)
            self.assertIn("owner rule", out)
            self.assertEqual(self.ep.chat_bodies(), [])   # never sent anything
        finally:
            self.ep.close()


class TestBudgetEscalation(unittest.TestCase):
    """Harness must fit the model under test: a thinking model that spends the
    whole 32768-token budget in reasoning returns empty content ('vacuous match')
    -- the script then retries the identical prompt at a doubled budget, bounded,
    and proves the final attempt's artifacts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, extra=()):
        cmd = [sys.executable, str(ROOT / "test_consistency.py"),
               "--base-url", self.ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "cons"),
               "--target-tokens", "2048", "--max-tokens", "32768",
               "--no-idle-gate",
               "--save-result", str(Path(self.tmp.name) / "result.json")] + list(extra)
        env = dict(os.environ)
        env.pop("QC_API_KEY", None)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                              cwd=str(ROOT), env=env)

    @staticmethod
    def _thinking_model(min_good_budget):
        def responder(body, i):
            mt = body.get("max_tokens", 0)
            if mt < min_good_budget:
                return {"choices": [{"message": {"content": "",
                                                 "reasoning_content": "thinking " * 200},
                                     "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": mt,
                                  "completion_tokens_details": {"reasoning_tokens": mt}}}
            return {"choices": [{"message": {"content": "THE ANSWER\n1: w\n2: x",
                                             "reasoning_content": "thinking"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
        return responder

    def test_vacuous_budget_overflow_escalates_and_passes(self):
        self.ep = FakeEndpoint(responder=self._thinking_model(65536))
        try:
            rc = self._run()
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(result["max_tokens"], 65536)
            self.assertEqual(len(result["attempts"]), 2)
            self.assertEqual([a["max_tokens"] for a in result["attempts"]], [32768, 65536])
            self.assertEqual(result["attempts"][0]["verdict"], "FAIL")
            self.assertEqual(result["attempts"][1]["verdict"], "PASS")
            # the first attempt's text is retained under a budget-marked name
            self.assertIn("thinking",
                          (Path(self.tmp.name) / "cons.budget32768.repeat0.reasoning.txt").read_text())
            # canonical artifacts belong to the final (passing) attempt
            self.assertIn("THE ANSWER",
                          (Path(self.tmp.name) / "cons.repeat0.content.txt").read_text())
            # every request carried the same prompt/seed -- only max_tokens moved
            bodies = self.ep.chat_bodies()
            self.assertEqual(len(bodies), 6)
            self.assertEqual({b["max_tokens"] for b in bodies[:3]}, {32768})
            self.assertEqual({b["max_tokens"] for b in bodies[3:]}, {65536})
        finally:
            self.ep.close()

    def test_escalation_capped_and_reported_when_still_vacuous(self):
        self.ep = FakeEndpoint(responder=self._thinking_model(10**9))  # never answers
        try:
            rc = self._run(["--escalate-cap", "65536"])
            self.assertNotEqual(rc.returncode, 0)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "FAIL")
            self.assertEqual([a["max_tokens"] for a in result["attempts"]], [32768, 65536])
            self.assertIn("empty", result["reason"].lower())
        finally:
            self.ep.close()

    def test_off_switch_keeps_single_attempt(self):
        self.ep = FakeEndpoint(responder=self._thinking_model(65536))
        try:
            rc = self._run(["--no-budget-escalate"])
            self.assertNotEqual(rc.returncode, 0)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual([a["max_tokens"] for a in result["attempts"]], [32768])
            self.assertEqual(len(self.ep.chat_bodies()), 3)
        finally:
            self.ep.close()


class TestTemperatureHonor(unittest.TestCase):
    """The consistency gate auto-sets temperature=0. When the engine advertises
    a temperature floor > 0 (FLARE sampling_ranges, e.g. min 0.7), temperature=0
    CANNOT be honored: the script must FLAG it up front and send no chat
    requests rather than reporting a plain FAIL/PASS on sampled output."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, extra=()):
        cmd = [sys.executable, str(ROOT / "test_consistency.py"),
               "--base-url", self.ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "cons"),
               "--target-tokens", "2048", "--no-idle-gate",
               "--save-result", str(Path(self.tmp.name) / "result.json")] + list(extra)
        env = dict(os.environ)
        env.pop("QC_API_KEY", None)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                              cwd=str(ROOT), env=env)

    def test_engine_temperature_floor_flags_and_sends_nothing(self):
        models = [{"id": "fake-model",
                   "flare": {"sampling_ranges": {"temperature": {"min": 0.7, "max": 1.0}}}}]
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("ok\n", "r", None)),
                               models=models)
        try:
            rc = self._run()
            self.assertNotEqual(rc.returncode, 0)
            out = rc.stdout + rc.stderr
            self.assertIn("FLAG", out)
            self.assertIn("temperature", out.lower())
            self.assertEqual(self.ep.chat_bodies(), [])       # nothing sampled
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "FAIL")
            self.assertTrue(result["flagged"])
            self.assertEqual(result["engine_temperature_min"], 0.7)
            self.assertFalse(result["temperature_honored"])
            self.assertIn("temperature=0", result["reason"])
        finally:
            self.ep.close()

    def test_no_advertised_range_assumes_honored_and_runs(self):
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("THE ANSWER\n", "r", None)),
                               models=[{"id": "fake-model"}])
        try:
            rc = self._run()
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "PASS")
            self.assertTrue(result["temperature_honored"])
            self.assertIsNone(result["engine_temperature_min"])
            for b in self.ep.chat_bodies():
                self.assertEqual(b["temperature"], 0.0)
        finally:
            self.ep.close()

    def test_floor_zero_runs_normally(self):
        models = [{"id": "fake-model",
                   "flare": {"sampling_ranges": {"temperature": {"min": 0.0, "max": 1.0}}}}]
        self.ep = FakeEndpoint(responder=varying_reply(lambda i: ("THE ANSWER\n", "r", None)),
                               models=models)
        try:
            rc = self._run()
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertTrue(result["temperature_honored"])
            self.assertEqual(result["engine_temperature_min"], 0.0)
        finally:
            self.ep.close()


if __name__ == "__main__":
    unittest.main()
