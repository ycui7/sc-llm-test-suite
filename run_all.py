#!/usr/bin/env python3
"""Run the full qualification suite in order and print the verdict table.

Order follows the qualification gate:
  1 test_endpoint   (is it even up + routed right)
  2 test_coherence  (deterministic quality, temp 0)
  3 test_tool_leak  (no tool JSON / prompt echo leak; tool round-trip)
  4 test_multiturn  (agentic continuity across turns)
  5 test_prefix_cache (prefix caching really works: cold vs warm TTFT
                    delta + cached_tokens evidence; engines without a
                    prefix cache FAIL — added 2026-11-25 after the
                    bonsai lane audit)
  [5a consistency   — WHEN ENABLED, runs HERE, before every needle set: it
                    needs an idle lane (a long needle arm running first can
                    disturb it via a co-tenant) and its T=0 32K-token short
                    prompt doubles as the cheap pp/tg baseline for the heavy
                    arms. It reports pp and tg per repeat like every arm.]
  6 test_needles    (story-haystack needle retrieval, single inference;
                    needles uniform to min(2/3 ctx, 512K); 1024 needles if
                    ctx<=64K else 2048 — spec 2026-10-05)
  7 test_speed      (pp2048/tg512 @ conc 1,2,4 — run LAST of the default
                    battery, zero interference)
  8 test_table_alignment (INFORMATIONAL: ASCII-table alignment probe;
                    reports the count of misaligned lines, no pass/fail bar,
                    never affects the verdict)
  [9/10 needles-v2-* — WHEN ENABLED, run after the default battery: two
                    registered named corpus sets, 3 timed arms each at
                    T=1.0 thinking-on. Every arm reports pp_tps/tg_tps with
                    raw timers; the set summary reports per-arm values plus
                    mean and spread across arms.]

Any FAIL = deployment NOT verified. Results JSONs land in --out-dir.

Named corpus tests (require --with-needles-v2; corpora vendored in corpora/
with sha256 pinned in test_needles_v2.NAMED_TESTS, verified before any call):
  needles-v2-common    common-word-needle-retrieval  (2048 common words)
  needles-v2-codeword  codeword-needle-retrieval     (token-stratified codewords,
                       miss rate by token-length bin + per-position decile table)
Consistency gate (require --with-consistency; ordered BEFORE the needle sets):
  consistency          test_consistency.py           (32768-token prompt +/-3%,
                       3x temp-0 sends, PASS only on byte-hash identity of
                       content AND reasoning_content; see NOTES.md before
                       quoting the verdict as 'deterministic')

Usage:
  python3 run_all.py --model ds4f-gb10 --ctx 1048576
  python3 run_all.py --model ds4f-gb10 --skip speed        # quality only
  python3 run_all.py --model ds4f-gb10 --with-needles-v2 --with-consistency
"""
import argparse
import json
import os
import subprocess
import sys
import time

STEPS_HEAD = [
    ("endpoint", "test_endpoint.py", []),
    ("coherence", "test_coherence.py", []),
    ("tool-leak", "test_tool_leak.py", []),
    ("multiturn", "test_multiturn.py", []),
    ("prefix-cache", "test_prefix_cache.py", []),
]
STEPS_TAIL = [
    ("needles", "test_needles.py",
     ["--ctx", "{ctx}", "--timeout", "1800",
      "--temperature", "1.0", "--reasoning-effort", "medium"]),
    ("speed", "test_speed.py", []),
    ("table-alignment", "test_table_alignment.py", ["--rounds", "1"]),
]
# Opt-in additions (2026-12-17): heavy arms that gate only when explicitly
# requested, so the default battery's runtime and verdict keep their existing
# meaning. The corpus sha is verified by the client BEFORE any engine call.
# Each named set runs 3 timed arms (--repeats 3) at its normal operating
# condition (T=1.0, thinking on); the per-set summary carries pp/tg per arm
# plus mean and spread.
V2_NEEDLE_STEPS = [
    ("needles-v2-common", "test_needles_v2.py",
     ["--test", "common-word-needle-retrieval", "--out-prefix",
      "{out_dir}/needles-v2-common", "--ctx", "{ctx}", "--temperature", "1.0",
      "--repeats", "3", "--timeout", "7200"]),
    # --per-line-allow 128 (2026-12-18): the verified-good config for this
    # corpus is prompt_tokens=264,687 with a completion budget ~258,607 at
    # ctx 524,288. The default allow (40 -> budget 81,920) let thinking
    # consume the whole answer in all 3 arms (finish=length, zero content).
    # 2048 needles x 128 saturates the ctx room so the arm gets the
    # known-good budget; test_needles_v2's preflight refuses anything smaller.
    ("needles-v2-codeword", "test_needles_v2.py",
     ["--test", "codeword-needle-retrieval", "--out-prefix",
      "{out_dir}/needles-v2-codeword", "--ctx", "{ctx}", "--temperature", "1.0",
      "--per-line-allow", "128", "--repeats", "3", "--timeout", "7200"]),
]
CONSISTENCY_STEPS = [
    ("consistency", "test_consistency.py",
     ["--out-prefix", "{out_dir}/consistency", "--max-tokens", "32768",
      "--repeats", "3", "--timeout", "1800"]),
]
INFORMATIONAL = {"table-alignment"}  # counted as INFO, never gates the verdict


def build_steps(with_needles_v2=False, with_consistency=False):
    """Ordered step list. The 32K consistency gate runs BEFORE every needle
    set (legacy and v2) when enabled -- not cosmetic: it needs an idle lane
    (its client refuses to measure a busy one) and must not be disturbed by
    long needle arms running first, and its T=0 short-prompt run doubles as
    the cheap pp/tg baseline the ~250K-token needle arms are compared against.
    """
    steps = list(STEPS_HEAD)
    if with_consistency:
        steps += CONSISTENCY_STEPS
    steps += list(STEPS_TAIL)
    if with_needles_v2:
        steps += V2_NEEDLE_STEPS
    return steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default=os.environ.get("QC_BASE_URL", ""))
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("QC_API_KEY", ""))
    p.add_argument("--ctx", type=int, default=1048576,
                   help="served context length for the needle depth math")
    p.add_argument("--out-dir", default="results/" + time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--skip", nargs="*", default=[],
                   help="step names to skip: " + " ".join(
                       s[0] for s in build_steps(True, True)))
    p.add_argument("--with-needles-v2", action="store_true",
                   help="also run the two registered named corpus tests "
                        "(common-word-needle-retrieval, codeword-needle-retrieval; "
                        "sha-verified vendored corpora)")
    p.add_argument("--with-consistency", action="store_true",
                   help="also run the 32768-token temperature-0 byte-exact consistency gate")
    args = p.parse_args()
    if not args.base_url:
        sys.exit("no base URL: set QC_BASE_URL or pass --base-url "
                 "(the fleet gateway URL is deliberately not committed)")

    steps = build_steps(with_needles_v2=args.with_needles_v2,
                        with_consistency=args.with_consistency)

    os.makedirs(args.out_dir, exist_ok=True)
    verdicts = {}
    for name, script, extra in steps:
        if name in args.skip:
            print(f"== {name}: SKIPPED")
            continue
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), script),
               "--base-url", args.base_url, "--model", args.model,
               "--api-key", args.api_key,
               "--save-result", os.path.join(args.out_dir, name + ".json")]
        for e in extra:
            cmd.append(e.replace("{ctx}", str(args.ctx))
                        .replace("{out_dir}", args.out_dir))
        print(f"\n===== {name} =====\n$ " + " ".join(cmd), flush=True)
        t0 = time.monotonic()
        rc = subprocess.call(cmd)
        if name in INFORMATIONAL:
            verdicts[name] = "INFO"
        else:
            verdicts[name] = "PASS" if rc == 0 else "FAIL"
        print(f"===== {name}: {verdicts[name]} ({time.monotonic()-t0:.0f}s)", flush=True)

    print("\n--- qualification verdict ---")
    for k, v in verdicts.items():
        print(f"  {k:12s} {v}")
    ok = all(v == "PASS" for k, v in verdicts.items() if v != "INFO")
    print(f"\n{'VERIFIED' if ok else 'NOT VERIFIED'} — {args.model}")
    with open(os.path.join(args.out_dir, "verdict.json"), "w") as f:
        json.dump({"model": args.model, "base_url": args.base_url,
                   "verdicts": verdicts, "verified": ok}, f, indent=2)
    print("results: " + args.out_dir)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
