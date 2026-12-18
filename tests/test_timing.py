#!/usr/bin/env python3
"""Timing, idle-gate, content-only-grading and ordering fixtures (no GPU).

Drives the REAL client scripts against tests/fake_endpoint.py (which now
speaks SSE streaming and serves a scriptable Prometheus /metrics gauge), and
asserts on persisted artifacts, not prints.

Covers:
  * pp/tg captured per arm and per consistency repeat, raw timers alongside
  * the --no-stream legacy path keeps working behind its existing flag
  * GRADING CONTRACT: recall/verdict from content ONLY; reasoning appearing in
    reasoning_content must not raise recall (structural guard against merged
    grading; see the verified-good grader cited in test_needles_v2's header)
  * idle-lane gate: waits while tensorfold:num_requests_running > 0, refuses
    (exit 7) on persistent busy, degrades to 'unknown' without /metrics
  * --repeats N: per-arm artifacts + mean/spread summary of pp/tg
  * run_all ordering: the 32K consistency gate runs BEFORE the needle sets
  * test_temperature_probe: cross-temperature byte collisions -> IGNORED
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

import run_all                                  # noqa: E402
import test_temperature_probe                   # noqa: E402
from fake_endpoint import FakeEndpoint, varying_reply, echo_all_needles  # noqa: E402


def _env():
    env = dict(os.environ)
    env.pop("QC_API_KEY", None)
    return env


class NeedlesFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, ep, extra, prefix="arm"):
        cmd = [sys.executable, str(ROOT / "test_needles_v2.py"),
               "--base-url", ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / prefix),
               "--body-chars", "40000",
               # synthetic mini-corpora must still clear the >=32768 thinking-budget
               # floor the client enforces (budget = n * per-line-allow)
               "--per-line-allow", "8192", "--save-result",
               str(Path(self.tmp.name) / "result.json")] + extra
        return subprocess.run(cmd, capture_output=True, text=True, timeout=300,
                              cwd=str(ROOT), env=_env())

    def _synthetic_corpus(self, n=40):
        needles = [{"word": f"kw{i}", "value": 10000 + i, "pos": i / float(n),
                    "kind": "word"} for i in range(n)]
        p = Path(self.tmp.name) / "synthetic.json"
        p.write_text(json.dumps({"params": {"fixture": True}, "needles": needles}))
        return str(p), needles


class TestNeedlesTiming(NeedlesFixture):
    def test_default_streams_and_reports_pp_and_tg(self):
        ep = FakeEndpoint(responder=echo_all_needles, chunk_delay=0.02)
        try:
            rc = self._run(ep, ["--test", "common-word-needle-retrieval"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            body = ep.chat_bodies()[0]
            self.assertIs(body["stream"], True)
            self.assertEqual(body["temperature"], 1.0)   # unconditional, default op-cond
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            t = g["timing"]
            self.assertEqual(t["method"], "stream")
            self.assertIsNotNone(t["ttft_s"])
            self.assertIsNotNone(t["total_s"])
            self.assertIsNotNone(t["decode_s"])
            self.assertGreater(t["pp_tps"], 0)
            self.assertGreater(t["tg_tps"], 0)
            # auditable derivation: rates recomputable from the persisted raw timers
            exp_pp = t["prompt_tokens"] / t["ttft_s"]
            exp_tg = t["completion_tokens"] / t["decode_s"]
            self.assertLess(abs(t["pp_tps"] - exp_pp), 0.05 * exp_pp + 1.0)
            self.assertLess(abs(t["tg_tps"] - exp_tg), 0.05 * exp_tg + 1.0)
            self.assertGreater(t["ttft_s"], 0)
            self.assertEqual(g["verdict"], "PASS")
            # printed verdict line carries pp/tg AND the raw timers
            self.assertIn("pp=", rc.stdout)
            self.assertIn("tg=", rc.stdout)
            self.assertIn("ttft_s=", rc.stdout)
            raw = json.loads((Path(self.tmp.name) / "arm.raw.json").read_text())
            self.assertIn("stream_telemetry", raw)
            self.assertIn("choices", raw)   # shape preserved for existing tooling
        finally:
            ep.close()

    def test_no_stream_keeps_legacy_path_and_null_rates(self):
        ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(ep, ["--test", "common-word-needle-retrieval", "--no-stream"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            body = ep.chat_bodies()[0]
            self.assertIs(body["stream"], False)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            t = g["timing"]
            self.assertEqual(t["method"], "non-stream")
            self.assertIsNone(t["pp_tps"])
            self.assertIsNone(t["tg_tps"])
            self.assertIsNotNone(t["total_s"])
        finally:
            ep.close()

    def test_repeats_produce_per_arm_timing_and_spread(self):
        ep = FakeEndpoint(responder=echo_all_needles)
        try:
            rc = self._run(ep, ["--test", "common-word-needle-retrieval", "--repeats", "2"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            for i in (0, 1):
                g = json.loads((Path(self.tmp.name) / f"arm.arm{i}.grade.json").read_text())
                self.assertEqual(g["verdict"], "PASS")
                self.assertGreater(g["timing"]["pp_tps"], 0)
            s = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(s["n_arms"], 2)
            self.assertTrue(s["ok"])
            self.assertEqual(s["pp_tps_stats"]["n"], 2)
            self.assertEqual(s["tg_tps_stats"]["n"], 2)
            for key in ("mean", "sd", "min", "max"):
                self.assertIn(key, s["pp_tps_stats"])
            self.assertEqual(s["grading_stream"], "content-only")
            self.assertIn("OVERALL VERDICT PASS", rc.stdout)
        finally:
            ep.close()

    def test_multi_arm_one_failing_arm_exits_nonzero(self):
        def variant(i):
            if i == 0:
                return ("kw0 => 10000\n", "r", None)      # misses everything else
            return ("kw0 => 10000\n", "r", None)
        ep = FakeEndpoint(responder=varying_reply(variant))
        try:
            rc = self._run(ep, ["--test", "common-word-needle-retrieval", "--repeats", "2"])
            self.assertNotEqual(rc.returncode, 0)
            self.assertIn("OVERALL VERDICT FAIL", rc.stdout)
            s = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertFalse(s["ok"])
        finally:
            ep.close()


class TestContentOnlyGrading(NeedlesFixture):
    """The verified-good instrument graded from content alone (HEAD
    test_needles_v2.py:448/:508). These fixtures pin that behaviour
    structurally with SYNTHETIC data -- no live-model numbers are involved."""

    def _split_responder(self, needles, n_content, n_reasoning):
        """content answers the first n_content needles; reasoning additionally
        carries the next (n_reasoning - n_content) needles."""
        def responder(body, i):
            lines = [f"{x['word']} => {x['value']}" for x in needles]
            content = "\n".join(lines[:n_content]) + "\n"
            reasoning = "thinking... \n" + "\n".join(lines[n_content:n_reasoning])
            ct = max(1, (len(content) + len(reasoning)) // 4)
            return {"choices": [{"message": {"content": content,
                                             "reasoning_content": reasoning},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": max(1, len(body["messages"][0]["content"]) // 4),
                              "completion_tokens": ct}}
        return responder

    def test_reasoning_only_answers_never_raise_recall_or_verdict(self):
        path, needles = self._synthetic_corpus(40)
        ep = FakeEndpoint(responder=self._split_responder(needles, 34, 40))
        try:
            rc = self._run(ep, ["--corpus", path])
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)  # must FAIL
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertEqual(g["verdict"], "FAIL")
            self.assertEqual(g["strict_recall"], 34)               # content-only basis
            self.assertEqual(g["recall_content_only"], 34)
            # the union is persisted as a DIAGNOSTIC -- visible, but not the basis
            self.assertEqual(g["recall_union"], 40)
            self.assertEqual(g["found_in"], {"both": 0, "content_only": 34,
                                             "reasoning_only": 6, "neither": 0})
            self.assertEqual(g["answer_omission_count"], 6)
            self.assertEqual(g["grading_stream"], "content-only")
            # and the operator SEES both numbers side by side, basis-labelled
            self.assertIn("recall_content_only=34/40", rc.stdout)
            self.assertIn("recall_union=40/40", rc.stdout)
            self.assertIn("diagnostic ONLY", rc.stdout)
        finally:
            ep.close()

    def test_merged_grading_is_caught_by_the_crosscheck(self):
        """Simulate a merge regression: if grade() were ever fed content+reasoning,
        the independent content-only parse disagrees and the client must refuse
        to score with GRADER_STREAM_MISMATCH (exit 9), not print merged recall."""
        # Directly exercise the guard's logic the way the client wires it:
        import test_needles_v2 as v2
        path, needles = self._synthetic_corpus(40)
        lines = [f"{x['word']} => {x['value']}" for x in needles]
        content = "\n".join(lines[:34]) + "\n"
        reasoning = "\n".join(lines[34:40])
        merged = content + "\n" + reasoning
        g_merged = v2.grade(merged, needles)          # what a merged grader would produce
        diag = v2.answer_omission_diagnostic(content, reasoning, needles)
        self.assertEqual(g_merged["strict_recall"], 40)               # the temptation
        self.assertEqual(diag["recall_content_only"], 34)            # the truth
        self.assertNotEqual(g_merged["strict_recall"], diag["recall_content_only"])
        # the client's contract: g = grade(ans) uses content, so equality holds:
        g_content = v2.grade(content, needles)
        self.assertEqual(g_content["strict_recall"], diag["recall_content_only"])


class TestIdleGate(NeedlesFixture):
    def test_waits_for_idle_then_measures(self):
        path, needles = self._synthetic_corpus(16)
        ep = FakeEndpoint(responder=echo_all_needles, running=[2, 2, 0])
        try:
            rc = self._run(ep, ["--corpus", path, "--idle-poll", "0.05"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertGreaterEqual(ep.metrics_calls, 3)   # busy, busy, then idle
            self.assertIn("lane busy", rc.stdout)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertEqual(g["timing"]["lane_running_before"], 0)
            self.assertEqual(g["idle_gate"], "idle")
        finally:
            ep.close()

    def test_persistent_busy_refuses_to_measure(self):
        path, _needles = self._synthetic_corpus(16)
        ep = FakeEndpoint(responder=echo_all_needles, running=[3])
        try:
            rc = self._run(ep, ["--corpus", path, "--idle-poll", "0.05",
                                "--idle-timeout", "0.3"])
            self.assertEqual(rc.returncode, 7, rc.stdout + rc.stderr)
            self.assertIn("LANE_BUSY_TIMEOUT", rc.stdout)
            self.assertEqual(ep.chat_bodies(), [])   # never sent a timed request
        finally:
            ep.close()

    def test_missing_metrics_degrades_to_unknown_not_block(self):
        path, _needles = self._synthetic_corpus(16)
        ep = FakeEndpoint(responder=echo_all_needles, metrics_available=False)
        try:
            rc = self._run(ep, ["--corpus", path])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("idle UNKNOWN", rc.stdout)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertIsNone(g["timing"]["lane_running_before"])
            self.assertIsNone(g["timing"]["timing_valid"])
        finally:
            ep.close()

    def test_co_tenant_appearing_after_the_run_marks_timing_invalid(self):
        path, _needles = self._synthetic_corpus(16)
        # before-idle (0), after-read (7): something ran CONCURRENTLY with us
        ep = FakeEndpoint(responder=echo_all_needles, running=[0, 7])
        try:
            rc = self._run(ep, ["--corpus", path])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            g = json.loads((Path(self.tmp.name) / "arm.grade.json").read_text())
            self.assertEqual(g["timing"]["lane_running_before"], 0)
            self.assertEqual(g["timing"]["lane_running_after"], 7)
            self.assertIs(g["timing"]["timing_valid"], False)
        finally:
            ep.close()


class TestConsistencyTiming(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, ep, extra=()):
        cmd = [sys.executable, str(ROOT / "test_consistency.py"),
               "--base-url", ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "cons"),
               "--target-tokens", "2048", "--max-tokens", "4096",
               "--save-result", str(Path(self.tmp.name) / "result.json")] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                              cwd=str(ROOT), env=_env())

    def test_repeats_stream_and_carry_pp_tg(self):
        ep = FakeEndpoint(responder=varying_reply(lambda i: ("THE ANSWER\n", "trace", None)))
        try:
            rc = self._run(ep)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            for b in ep.chat_bodies():
                self.assertIs(b["stream"], True)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(result["timing_method"], "stream")
            for pr in result["per_repeat"]:
                self.assertEqual(pr["timing"]["method"], "stream")
                self.assertGreater(pr["timing"]["pp_tps"], 0)
                self.assertGreater(pr["timing"]["tg_tps"], 0)
                self.assertIsNotNone(pr["timing"]["ttft_s"])
                self.assertEqual(pr["idle_gate"], "idle")
            self.assertEqual(result["pp_tps_stats"]["n"], 3)
            self.assertEqual(result["tg_tps_stats"]["n"], 3)
            self.assertIn("pp=", rc.stdout)
        finally:
            ep.close()

    def test_no_stream_still_gates_and_nulls_rates(self):
        ep = FakeEndpoint(responder=varying_reply(lambda i: ("THE ANSWER\n", "trace", None)))
        try:
            rc = self._run(ep, ["--no-stream"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            for b in ep.chat_bodies():
                self.assertIs(b["stream"], False)
            result = json.loads((Path(self.tmp.name) / "result.json").read_text())
            self.assertEqual(result["timing_method"], "non-stream")
            for pr in result["per_repeat"]:
                self.assertIsNone(pr["timing"]["pp_tps"])
        finally:
            ep.close()

    def test_busy_lane_is_waited_out(self):
        ep = FakeEndpoint(responder=varying_reply(lambda i: ("THE ANSWER\n", "trace", None)),
                          running=[1, 0])
        try:
            rc = self._run(ep, ["--idle-poll", "0.05"])
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            self.assertIn("lane busy", rc.stdout)
            self.assertGreaterEqual(ep.metrics_calls, 4)  # waits + 3x(before,after) reads
        finally:
            ep.close()


class TestRunAllOrdering(unittest.TestCase):
    def test_consistency_runs_before_every_needle_set(self):
        names = [s[0] for s in run_all.build_steps(True, True)]
        c = names.index("consistency")
        for n in ("needles", "needles-v2-common", "needles-v2-codeword"):
            self.assertLess(c, names.index(n), f"consistency must precede {n}")
        # and it is still after the cheap default gates
        self.assertLess(names.index("prefix-cache"), c)

    def test_flags_control_inclusion(self):
        self.assertEqual([s[0] for s in run_all.build_steps(False, False)],
                         ["endpoint", "coherence", "tool-leak", "multiturn",
                          "prefix-cache", "needles", "speed", "table-alignment"])
        self.assertNotIn("consistency", [s[0] for s in run_all.build_steps(True, False)])
        self.assertNotIn("needles-v2-common", [s[0] for s in run_all.build_steps(False, True)])

    def test_v2_steps_are_three_arms_at_operating_condition(self):
        steps = {s[0]: s[2] for s in run_all.build_steps(True, False)}
        for name in ("needles-v2-common", "needles-v2-codeword"):
            argv = steps[name]
            self.assertIn("--repeats", argv)
            self.assertEqual(argv[argv.index("--repeats") + 1], "3")
            self.assertIn("--temperature", argv)
            self.assertEqual(argv[argv.index("--temperature") + 1], "1.0")


class TestTemperatureProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, ep, extra=()):
        cmd = [sys.executable, str(ROOT / "test_temperature_probe.py"),
               "--base-url", ep.base_url, "--model", "fake-model",
               "--out-prefix", str(Path(self.tmp.name) / "probe"),
               "--target-tokens", "512", "--repeats", "2", "--temps", "0.01,1.0",
               "--save-result", str(Path(self.tmp.name) / "probe.json")] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                              cwd=str(ROOT), env=_env())

    def _shot(self, t, i, c, r):
        return {"temperature": t, "repeat": i, "content_sha256": c,
                "reasoning_sha256": r, "valid": True}

    def test_verdict_pure_ignored_and_honored(self):
        v = test_temperature_probe.temperature_verdict
        same = [self._shot(0.01, i, "aa", "bb") for i in range(2)] + \
               [self._shot(1.0, i, "aa", "bb") for i in range(2)]
        self.assertEqual(v(same)["verdict"], "TEMPERATURE_IGNORED")
        diff = [self._shot(0.01, i, "aa", "bb") for i in range(2)] + \
               [self._shot(1.0, i, f"c{i}", f"r{i}") for i in range(2)]
        self.assertEqual(v(diff)["verdict"], "TEMPERATURE_HONORED")
        one_temp = [self._shot(1.0, i, f"c{i}", f"r{i}") for i in range(2)]
        self.assertEqual(v(one_temp)["verdict"], "INVALID_NOT_ENOUGH_TEMPS")
        # empty shots never count
        mixed = diff + [{"temperature": 0.01, "repeat": 9, "content_sha256": "e3b0",
                         "reasoning_sha256": "e3b0", "valid": False}]
        self.assertEqual(v(mixed)["verdict"], "TEMPERATURE_HONORED")

    def test_engine_ignoring_temperature_is_caught_end_to_end(self):
        ep = FakeEndpoint(responder=varying_reply(
            lambda i: ("fixed answer\n", "fixed reasoning", None)))
        try:
            rc = self._run(ep)
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "probe.json").read_text())
            self.assertEqual(result["verdict"], "TEMPERATURE_IGNORED")
            self.assertGreaterEqual(len(result["cross_temperature_collisions"]), 1)
            self.assertIn("TEMPERATURE_IGNORED", rc.stdout)
            # operating condition really goes on the wire (the probe's premise)
            temps = [b["temperature"] for b in ep.chat_bodies()]
            self.assertEqual(sorted(temps), [0.01, 0.01, 1.0, 1.0])
            for b in ep.chat_bodies():
                self.assertNotIn("seed", b)               # seed field deliberately absent
                self.assertIs(b["stream"], True)
        finally:
            ep.close()

    def test_engine_honoring_temperature_passes(self):
        def responder(body, i):
            t = body.get("temperature")
            return {"choices": [{"message": {"content": f"t={t} reply {i}\n",
                                             "reasoning_content": f"think {t} {i}"},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        ep = FakeEndpoint(responder=responder)
        try:
            rc = self._run(ep)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "probe.json").read_text())
            self.assertEqual(result["verdict"], "TEMPERATURE_HONORED")
            self.assertEqual(result["cross_temperature_collisions"], [])
        finally:
            ep.close()


if __name__ == "__main__":
    unittest.main()
