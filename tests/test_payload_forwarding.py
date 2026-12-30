#!/usr/bin/env python3
"""Temperature/seed forwarding regression (requirement 3).

The historical incident: the runner never passed temperature and the client
default of 1.0 silently governed every 'operating condition' claim. These
tests pin that the value the CALLER asked for is the value that goes on the
WIRE, through the real client script against a local fake endpoint — and also
inspect the payload builder itself.

Run: python3 -m unittest discover -s tests -v
"""
import inspect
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

import qc_common                      # noqa: E402
import test_needles_v2                # noqa: E402
from fake_endpoint import FakeEndpoint, static_reply  # noqa: E402


def run_v2(argv, base_url, out_dir, timeout=120):
    cmd = [sys.executable, str(ROOT / "test_needles_v2.py"),
           "--base-url", base_url, "--model", "fake-model",
           "--out-prefix", str(Path(out_dir) / "arm"),
           "--body-chars", "40000"] + argv
    env = dict(os.environ)
    env.pop("QC_API_KEY", None)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          cwd=str(ROOT), env=env)


class TestBuilder(unittest.TestCase):
    """Unit level: the one place that assembles the request body."""

    def test_builder_exists_and_keeps_explicit_zero_temperature(self):
        p = qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                         temperature=0.0, max_tokens=4096)
        # temperature=0.0 is a REAL value (greedy); a `if temperature:` truthiness
        # bug drops exactly this case — the bug class we are guarding.
        self.assertIn("temperature", p)
        self.assertEqual(p["temperature"], 0.0)

    def test_builder_forwards_seed_only_when_given(self):
        p = qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                         temperature=0.7, max_tokens=4096, seed=1234)
        self.assertEqual(p.get("seed"), 1234)
        p2 = qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                          temperature=0.7, max_tokens=4096)
        self.assertNotIn("seed", p2)          # existing behaviour: no seed field unless asked

    def test_builder_rejects_missing_temperature(self):
        with self.assertRaises(ValueError):
            qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                         temperature=None, max_tokens=4096)

    def test_builder_stream_and_optional_max_tokens(self):
        p = qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                         temperature=1.0, max_tokens=99, stream=False)
        self.assertIs(p["stream"], False)
        self.assertEqual(p["max_tokens"], 99)
        # Owner directive 2026-12-30: max_tokens=None means OMIT the key
        # (let engine/model decide; no requester-side output limit).
        p2 = qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                          temperature=1.0, max_tokens=None, stream=True)
        self.assertNotIn("max_tokens", p2)

    def test_code_inspection_temperature_forwarded_unconditionally(self):
        src = inspect.getsource(qc_common.build_chat_payload)
        self.assertIn('"temperature": temperature', src.replace("'", '"'),
                      "temperature must be an unconditional dict entry, not gated on truthiness")
        # the request-issuing function (run_arm since the 2026-12-17 timing
        # refactor) must forward the CALLER's temperature -- not a default
        # (the runner-never-passed-it incident)
        req_src = inspect.getsource(test_needles_v2.run_arm)
        self.assertIn("temperature=args.temperature", req_src,
                      "test_needles_v2.run_arm must forward the CALLER's temperature")
        # and every timed arm goes through that one request site
        main_src = inspect.getsource(test_needles_v2.main)
        self.assertIn("run_arm(", main_src)


class TestWireForwarding(unittest.TestCase):
    """Behavior level: drive the real client, assert on the captured request body."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_temperature_and_seed_reach_the_wire(self):
        # Default path is the streamed, timed one (2026-12-17): temperature and
        # seed must reach the wire there too -- the incident this file guards
        # was a runner that silently defaulted the operating condition.
        ep = FakeEndpoint(responder=static_reply("nothing matching\n", "thinking..."))
        try:
            rc = run_v2(["--test", "common-word-needle-retrieval",
                         "--temperature", "0.25", "--seed", "777"],
                        ep.base_url, self.tmp.name)
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)  # grade FAIL is fine here
            bodies = ep.chat_bodies()
            self.assertEqual(len(bodies), 1)
            body = bodies[0]
            self.assertEqual(body.get("temperature"), 0.25,
                             "caller's temperature did not reach the wire")
            self.assertEqual(body.get("seed"), 777,
                             "caller's seed did not reach the wire")
            self.assertEqual(body["model"], "fake-model")
            self.assertIs(body["stream"], True)   # timing default
            self.assertNotIn("max_tokens", body)  # engine/model decides; no requester cap
        finally:
            ep.close()

    def test_no_stream_flag_keeps_the_legacy_body(self):
        ep = FakeEndpoint(responder=static_reply("nothing matching\n", "thinking..."))
        try:
            rc = run_v2(["--test", "common-word-needle-retrieval", "--no-stream",
                         "--temperature", "0.25", "--seed", "777"],
                        ep.base_url, self.tmp.name)
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
            body = ep.chat_bodies()[0]
            self.assertIs(body["stream"], False)          # pre-timing behaviour preserved
            self.assertEqual(body.get("temperature"), 0.25)
            self.assertEqual(body.get("seed"), 777)
            self.assertNotIn("max_tokens", body)  # engine/model decides; no requester cap
        finally:
            ep.close()

    def test_zero_temperature_is_not_dropped(self):
        ep = FakeEndpoint(responder=static_reply("nothing matching\n", "thinking..."))
        try:
            rc = run_v2(["--test", "common-word-needle-retrieval",
                         "--temperature", "0.0"], ep.base_url, self.tmp.name)
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
            body = ep.chat_bodies()[0]
            self.assertIn("temperature", body)          # key present...
            self.assertEqual(body["temperature"], 0.0)   # ...and actually zero
        finally:
            ep.close()

    def test_seed_absent_when_not_requested(self):
        ep = FakeEndpoint(responder=static_reply("nothing matching\n", "thinking..."))
        try:
            rc = run_v2(["--test", "common-word-needle-retrieval",
                         "--temperature", "1.0"], ep.base_url, self.tmp.name)
            self.assertEqual(rc.returncode, 1, rc.stdout + rc.stderr)
            body = ep.chat_bodies()[0]
            self.assertNotIn("seed", body)               # preserve existing behaviour
            self.assertEqual(body["temperature"], 1.0)
        finally:
            ep.close()

    def test_guard_catches_a_silently_dropped_temperature(self):
        """Prove the assertion style above would actually fail on the old bug:
        a builder that drops temperature (truthiness gate) must be caught."""
        def buggy_build(model, messages, temperature, max_tokens, seed=None,
                        stream=False):
            payload = {"model": model, "messages": messages,
                       "max_tokens": max_tokens, "stream": stream}
            if temperature:                       # <- the historical bug shape
                payload["temperature"] = temperature
            if seed:
                payload["seed"] = seed
            return payload
        body = buggy_build("m", [{"role": "user", "content": "x"}], 0.0, 4096)
        # Same assertions as the wire tests, applied to the buggy builder:
        with self.assertRaises(AssertionError):
            self.assertEqual(body.get("temperature"), 0.0)   # dropped by truthiness gate
        with self.assertRaises(AssertionError):
            self.assertIn("temperature", body)
        # And the real builder survives the identical assertions:
        good = qc_common.build_chat_payload("m", [{"role": "user", "content": "x"}],
                                            temperature=0.0, max_tokens=4096)
        self.assertIn("temperature", good)
        self.assertEqual(good["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
