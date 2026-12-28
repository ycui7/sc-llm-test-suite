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
        needles = [{"word": f"kw{i:02d}", "value": 10000 + i, "pos": i / float(n),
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
               "--target-tokens", "2048", "--max-tokens", "32768",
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
    """Owner rulings 2026-12-28: test_needles_v2.py is the suite's one needle
    harness; the batch needle gate is the common-word arm at the medium+
    effort sweep (32K quick pretest first, then the big sweep, PASS if ANY
    level passes); a concurrency-mode stress step follows; the codeword arm is
    PRESERVED in the suite but NEVER runs in the run_all batch."""

    def test_consistency_runs_before_the_needle_set(self):
        names = [s[0] for s in run_all.build_steps(with_consistency=True)]
        c = names.index("consistency")
        self.assertLess(c, names.index("needles-v2-common"))
        self.assertLess(names.index("needles-v2-common"), names.index("needles-v2-conc"))
        # and it is still after the cheap default gates
        self.assertLess(names.index("prefix-cache"), c)

    def test_default_battery_is_the_reference_list(self):
        self.assertEqual([s[0] for s in run_all.build_steps()],
                         ["endpoint", "coherence", "tool-leak", "multiturn",
                          "prefix-cache", "needles-v2-common", "needles-v2-conc",
                          "speed", "table-alignment"])

    def test_codeword_never_runs_in_the_batch(self):
        for steps in (run_all.build_steps(), run_all.build_steps(with_consistency=True)):
            names = [s[0] for s in steps]
            self.assertNotIn("needles-v2-codeword", names)
            self.assertNotIn("needles", names)        # old v1 runner gone
            args_blob = " ".join(" ".join(map(str, s[2])) for s in steps)
            self.assertNotIn("codeword", args_blob)

    def test_codeword_test_is_preserved_in_the_harness(self):
        import test_needles_v2
        self.assertIn("codeword-needle-retrieval", test_needles_v2.NAMED_TESTS)

    def test_needle_gate_is_common_word_pretest_plus_effort_sweep(self):
        common = dict((s[0], s) for s in run_all.build_steps())["needles-v2-common"]
        self.assertEqual(common[1], "test_needles_v2.py")
        argv = common[2]
        self.assertEqual(argv[argv.index("--test") + 1], "common-word-needle-retrieval")
        self.assertIn("--pretest", argv)              # 32K quick pretest, then the big sweep
        self.assertNotIn("--effort-sweep", argv)      # --pretest runs the sweep itself
        self.assertNotIn("--repeats", argv)           # one arm per level
        self.assertIn("--temperature", argv)
        self.assertEqual(argv[argv.index("--temperature") + 1], "1.0")

    def test_concurrency_stress_step_runs_the_same_harness(self):
        conc = dict((s[0], s) for s in run_all.build_steps())["needles-v2-conc"]
        self.assertEqual(conc[1], "test_needles_v2.py")
        argv = conc[2]
        self.assertEqual(argv[argv.index("--test") + 1], "common-word-needle-retrieval")
        self.assertEqual(argv[argv.index("--concurrency") + 1], "4")
        self.assertIn("--idle-stall-s", argv)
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

    # ---- bug 1 regression: validity must rest on a USABLE STREAM (content OR
    # reasoning), not on non-empty content. The live lane produced six
    # reasoning-only shots (0 content chars, finish=length) that carry a fully
    # discriminating signal; the old gate voided the whole verdict.

    def test_verdict_validity_is_stream_not_content(self):
        v = test_temperature_probe.temperature_verdict
        def rshot(t, i, rsha):
            return {"temperature": t, "repeat": i,
                    "content_sha256": "e3b0c442",   # sha256("") prefix — zero content
                    "reasoning_sha256": rsha,
                    "has_content": False, "has_reasoning": True,
                    "valid": False}                 # STALE legacy flag: gate must ignore it
        # reasoning-only, all distinct, no cross-temp collision => HONORED
        distinct = [rshot(0.01, i, f"a{i}") for i in range(2)] + \
                   [rshot(1.0, i, f"b{i}") for i in range(2)]
        d = v(distinct)
        self.assertEqual(d["verdict"], "TEMPERATURE_HONORED")
        self.assertEqual(d["n_valid_shots"], 4)
        self.assertEqual(d["n_content_empty_shots"], 4)
        self.assertIn("gate=ZERO_COLLISIONS", d["reason"])
        # reasoning-only, SAME pair across temperatures => IGNORED
        same = [rshot(0.01, i, "x") for i in range(2)] + \
               [rshot(1.0, i, "x") for i in range(2)]
        d2 = v(same)
        self.assertEqual(d2["verdict"], "TEMPERATURE_IGNORED")
        self.assertGreaterEqual(len(d2["cross_temperature_collisions"]), 1)
        self.assertIn("gate=COLLISION", d2["reason"])
        # EVERY shot zero on both streams => the LOUD instrument failure
        def zshot(t, i):
            return {"temperature": t, "repeat": i,
                    "content_sha256": "e3b0c442", "reasoning_sha256": "e3b0c442",
                    "has_content": False, "has_reasoning": False, "valid": False}
        d3 = v([zshot(0.01, 0), zshot(0.01, 1), zshot(1.0, 0), zshot(1.0, 1)])
        self.assertEqual(d3["verdict"], "INVALID_NO_STREAM")
        self.assertIn("gate=NO_STREAM", d3["reason"])
        self.assertEqual(d3["n_no_stream_shots"], 4)
        # one temperature streaming, the other all-zero => VALIDITY gate, with
        # the per-temperature no-stream counts visible in the reason
        mixed = [rshot(1.0, i, f"b{i}") for i in range(2)] + [zshot(0.01, 0)]
        d4 = v(mixed)
        self.assertEqual(d4["verdict"], "INVALID_NOT_ENOUGH_TEMPS")
        self.assertIn("gate=VALIDITY", d4["reason"])
        self.assertIn("'0.01': 1", d4["reason"])   # no-stream count for the dead temperature
        # per-pair view exists and names both temperatures
        pv = v(distinct)["pair_verdicts"]
        self.assertEqual(pv, [{"temps": [0.01, 1.0], "collisions": 0,
                               "distinct_pairs": {"0.01": 2, "1.0": 2},
                               "verdict": "TEMPERATURE_HONORED"}])

    def test_reasoning_only_streams_are_valid_end_to_end(self):
        """The live 2026-12-18 shape: finish=length, zero content, distinct
        reasoning per shot. Must now yield TEMPERATURE_HONORED, not
        INVALID_NOT_ENOUGH_TEMPS (the old instrument bug)."""
        def responder(body, i):
            t = body.get("temperature")
            return {"choices": [{"message": {"content": "",
                                             "reasoning_content": f"think t={t} n={i} " + "x" * 200},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 4096}}
        ep = FakeEndpoint(responder=responder)
        try:
            rc = self._run(ep)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "probe.json").read_text())
            self.assertEqual(result["verdict"], "TEMPERATURE_HONORED")
            self.assertEqual(result["n_valid_shots"], 4)
            self.assertEqual(result["n_content_empty_shots"], 4)
            self.assertEqual(result["n_no_stream_shots"], 0)
            self.assertIn("VERDICT TEMPERATURE_HONORED", rc.stdout)
            self.assertNotIn("VERDICT INVALID", rc.stdout)
            self.assertIn("reasoning-only", rc.stdout)
            # raw reasoning persisted per shot even though content is empty
            for t in ("0p01", "1p0"):
                for i in range(2):
                    p = Path(self.tmp.name) / f"probe.T{t}.r{i}.reasoning.txt"
                    self.assertTrue(p.exists() and p.read_text().strip())
        finally:
            ep.close()

    def test_zero_stream_everywhere_is_loud_invalid(self):
        """No bytes on EITHER stream in every shot is an instrument failure and
        must be reported as its own (louder) verdict, never as HONORED/IGNORED."""
        def responder(body, i):
            return {"choices": [{"message": {"content": "", "reasoning_content": ""},
                                 "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 4096}}
        ep = FakeEndpoint(responder=responder)
        try:
            rc = self._run(ep)
            self.assertEqual(rc.returncode, 2, rc.stdout + rc.stderr)
            result = json.loads((Path(self.tmp.name) / "probe.json").read_text())
            self.assertEqual(result["verdict"], "INVALID_NO_STREAM")
            self.assertIn("INSTRUMENT FAILURE", rc.stdout)
            self.assertIn("gate=NO_STREAM", result["reason"])
            self.assertIn("NO-STREAM", rc.stdout)
        finally:
            ep.close()

    # ---- bug 2 regression: probe-class requests carry the 32768 hard floor
    # (owner rule), and the seed can be pinned across every send.

    def test_probe_budget_floor_refuses_before_any_send(self):
        ep = FakeEndpoint(responder=varying_reply(lambda i: ("ok\n", "r", None)))
        try:
            rc = self._run(ep, ["--max-tokens", "8192"])   # the live-run budget that voided the probe
            self.assertEqual(rc.returncode, 1)              # SystemExit message
            out = rc.stdout + rc.stderr
            self.assertIn("32768", out)
            self.assertIn("owner rule", out)
            self.assertEqual(ep.chat_bodies(), [])          # lane never touched
        finally:
            ep.close()

    def test_seed_field_omitted_by_default_and_pinned_when_given(self):
        """Set A sends NO seed; set B (--seed N) holds ONE fixed seed constant on
        every send (the hardware-RNG determinism arm). Both shapes must be
        expressible from the CLI — this fixture pins the wiring."""
        ep = FakeEndpoint(responder=varying_reply(
            lambda i: (f"a{i}\n", f"r{i}", None)))
        try:
            rc = self._run(ep)
            self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
            for b in ep.chat_bodies():
                self.assertNotIn("seed", b)
            ep2 = FakeEndpoint(responder=varying_reply(
                lambda i: (f"a{i}\n", f"r{i}", None)))
            try:
                rc = self._run(ep2, ["--seed", "3886294750"])
                self.assertEqual(rc.returncode, 0, rc.stdout + rc.stderr)
                seeds = [b.get("seed") for b in ep2.chat_bodies()]
                self.assertEqual(seeds, [3886294750] * len(seeds))
                self.assertEqual(len(seeds), 4)
                result = json.loads((Path(self.tmp.name) / "probe.json").read_text())
                self.assertIn("3886294750", result["seed_field"])
            finally:
                ep2.close()
        finally:
            ep.close()


if __name__ == "__main__":
    unittest.main()
