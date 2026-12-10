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
  6 test_needles    (story-haystack needle retrieval, single inference;
                    needles uniform to min(2/3 ctx, 512K); 1024 needles if
                    ctx<=64K else 2048 — spec 2026-10-05)
  7 test_speed      (pp2048/tg512 @ conc 1,2,4 — run LAST, zero interference)
  8 test_table_alignment (INFORMATIONAL: ASCII-table alignment probe;
                    reports the count of misaligned lines, no pass/fail bar,
                    never affects the verdict)

Any FAIL = deployment NOT verified. Results JSONs land in --out-dir.

Usage:
  python3 run_all.py --model ds4f-gb10 --ctx 1048576
  python3 run_all.py --model ds4f-gb10 --skip speed        # quality only
"""
import argparse
import json
import os
import subprocess
import sys
import time

STEPS = [
    ("endpoint", "test_endpoint.py", []),
    ("coherence", "test_coherence.py", []),
    ("tool-leak", "test_tool_leak.py", []),
    ("multiturn", "test_multiturn.py", []),
    ("prefix-cache", "test_prefix_cache.py", []),
    ("needles", "test_needles.py",
     ["--ctx", "{ctx}", "--timeout", "1800",
      "--temperature", "1.0", "--reasoning-effort", "medium"]),
    ("speed", "test_speed.py", []),
    ("table-alignment", "test_table_alignment.py", ["--rounds", "1"]),
]
INFORMATIONAL = {"table-alignment"}  # counted as INFO, never gates the verdict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default=os.environ.get("QC_BASE_URL", ""))
    p.add_argument("--model", required=True)
    p.add_argument("--api-key", default=os.environ.get("QC_API_KEY", ""))
    p.add_argument("--ctx", type=int, default=1048576,
                   help="served context length for the needle depth math")
    p.add_argument("--out-dir", default="results/" + time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--skip", nargs="*", default=[],
                   help="step names to skip: " + " ".join(s[0] for s in STEPS))
    args = p.parse_args()
    if not args.base_url:
        sys.exit("no base URL: set QC_BASE_URL or pass --base-url "
                 "(the fleet gateway URL is deliberately not committed)")

    os.makedirs(args.out_dir, exist_ok=True)
    verdicts = {}
    for name, script, extra in STEPS:
        if name in args.skip:
            print(f"== {name}: SKIPPED")
            continue
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), script),
               "--base-url", args.base_url, "--model", args.model,
               "--api-key", args.api_key,
               "--save-result", os.path.join(args.out_dir, name + ".json")]
        for e in extra:
            cmd.append(e.replace("{ctx}", str(args.ctx)))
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
