#!/usr/bin/env python3
"""Run the prompt-length needle ladder (128K/192K/256K/384K) on one model.

Each rung is its own registered named test with its own vendored corpus and
target_prompt_tokens pin; test_needles_v2.py calibrates the prompt against
the live tokenizer to +/-0.5% before sending. This runner records per-rung
verdicts into one ladder JSON so the failing context length is explicit.

Exit 0 only if every rung PASS (any effort >= medium); 1 if any rung FAILs;
2 if no rung produced a usable result (instrument / launch error).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_needles_v2 as v2  # noqa: E402
import needle_report as nr  # noqa: E402
import plot_missrate_context as pm  # noqa: E402


def derive_tokenize_url(base_url):
    b = base_url.rstrip("/")
    if b.endswith("/v1"):
        b = b[:-3]
    return b + "/tokenize"


def summarize_summary(summary, target):
    pre = summary.get("precheck") or {}
    levels = summary.get("levels") or {}
    arms = summary.get("arms") or []
    prompt_tokens = pre.get("prompt_tokens")
    if prompt_tokens is None:
        for arm in arms:
            t = (arm or {}).get("timing") or {}
            if t.get("prompt_tokens"):
                prompt_tokens = t["prompt_tokens"]
                break
    verdict = summary.get("verdict") or ("PASS" if summary.get("ok") else "FAIL")
    timing = {}
    for a in arms:
        lv = a.get("effort")
        t = (a.get("timing") or {}).get("total_s")
        if lv is not None and isinstance(t, (int, float)):
            timing[lv] = t
    return {
        "verdict": verdict,
        "passed_at": summary.get("passed_at") or [],
        "prompt_tokens": prompt_tokens,
        "target_prompt_tokens": target,
        "levels": {lv: {"recall": r.get("recall"), "n_expected": r.get("n_expected"),
                        "verdict": r.get("verdict"), "finish_reason": r.get("finish_reason"),
                        "exit": r.get("exit"), "elapsed_s": timing.get(lv)}
                   for lv, r in levels.items()},
        "pretest_passed_level": (summary.get("pretest") or {}).get("passed_level"),
        "pretest_rows": (summary.get("pretest") or {}).get("rows"),
        "big_run_skipped": bool((summary.get("pretest") or {}).get("big_run_skipped")),
        "mode": summary.get("mode"),
        "corpus": summary.get("corpus"),
        "corpus_sha256": summary.get("corpus_sha256"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--tokenize-url", default=None,
                    help="engine /tokenize URL (default: base-url without /v1 + /tokenize)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY"))
    ap.add_argument("--ctx", type=int, default=1_048_576)
    ap.add_argument("--lengths", default="128k,192k,256k,384k")
    ap.add_argument("--effort-list", default=None,
                    help="comma list for --effort-sweep (e.g. <model>: high,xhigh; "
                         "<engine>: medium,high,xhigh,max); omit = engine discovery")
    ap.add_argument("--pretest", action="store_true", default=True,
                    help="run the 32K pretest ramp before each big length arm (default on)")
    ap.add_argument("--no-pretest", dest="pretest", action="store_false")
    ap.add_argument("--per-line-allow", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--idle-stall-s", type=float, default=1800.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plot-title", default=None,
                    help="title for missrate.png (e.g. 'vendor/repo [quant] [ctx]')")
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()

    tokenize_url = args.tokenize_url or derive_tokenize_url(args.base_url)
    by_label = {x[0]: x for x in v2.LENGTH_LADDER}
    selected = [x.strip().lower() for x in args.lengths.split(",") if x.strip()]
    missing = [x for x in selected if x not in by_label]
    if missing:
        raise SystemExit(f"FATAL: unknown length label(s): {missing}; choose from {sorted(by_label)}")

    out_dir = args.out_dir or os.path.join(
        HERE, "results", "needle-length-ladder-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["QC_TOKENIZE_URL"] = tokenize_url
    ladder_path = os.path.join(out_dir, "ladder.json")

    runs = []
    for idx, label in enumerate(selected, 1):
        _, name, file, sha, target = by_label[label]
        save_path = os.path.join(out_dir, f"{name}.json")
        prefix = os.path.join(out_dir, f"{name}")
        log_path = os.path.join(out_dir, f"{name}.log")
        cmd = [sys.executable, os.path.join(HERE, "test_needles_v2.py"),
               "--test", name, "--base-url", args.base_url, "--model", args.model,
               "--ctx", str(args.ctx), "--per-line-allow", str(args.per_line_allow),
               "--temperature", str(args.temperature), "--seed", str(args.seed),
               "--repeats", str(args.repeats), "--timeout", str(args.timeout),
               "--idle-stall-s", str(args.idle_stall_s),
               "--out-prefix", prefix, "--save-result", save_path]
        if args.api_key:
            cmd += ["--api-key", args.api_key]
        if args.pretest:
            cmd += ["--pretest"]
        if args.effort_list:
            cmd += ["--effort-sweep", "--effort-list", args.effort_list]
        else:
            cmd += ["--effort-sweep"]
        print(f"=== LADDER RUNG {idx}/{len(selected)}: {label.upper()} "
              f"(target prompt_tokens={target}) ===", flush=True)
        print("CMD: " + " ".join(cmd), flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                  env=env, text=True)
        elapsed = round(time.time() - t0, 1)
        run = {"label": label.upper(), "test": name, "corpus_file": file,
               "corpus_sha256": sha, "target_prompt_tokens": target,
               "exit_code": proc.returncode, "elapsed_s": elapsed,
               "log": log_path, "result_json": save_path}
        if os.path.exists(save_path):
            try:
                summary = json.load(open(save_path, encoding="utf-8"))
                run.update(summarize_summary(summary, target))
                run["instrument"] = False
            except Exception as e:
                run.update({"verdict": "INSTRUMENT", "instrument": True,
                            "error": f"could not parse result json: {e}"})
        else:
            # no result json: calibration refusal / crash; read the log tail
            run.update({"verdict": "INSTRUMENT", "instrument": True,
                        "instrument_error": "no result json written"})
            try:
                tail = open(log_path, encoding="utf-8", errors="replace").read()[-600:]
                run["log_tail"] = tail
            except OSError:
                pass
        run["failed"] = run["verdict"] != "PASS"
        runs.append(run)
        ladder = {"suite": "needle-length-ladder", "model": args.model,
                  "base_url": args.base_url, "tokenize_url": tokenize_url,
                  "ctx": args.ctx, "effort_list": args.effort_list,
                  "lengths_run": [r["label"] for r in runs],
                  "runs": runs,
                  "failed_context_lengths": [r["label"] for r in runs if r["failed"]],
                  "instrument_errors": [r["label"] for r in runs if r.get("instrument")],
                  "all_pass": all(r["verdict"] == "PASS" for r in runs)}
        with open(ladder_path, "w", encoding="utf-8") as f:
            json.dump(ladder, f, indent=2)
        print(f"RUNG {label.upper()}: exit={proc.returncode} verdict={run['verdict']} "
              f"passed_at={run.get('passed_at')} prompt_tokens={run.get('prompt_tokens')} "
              f"elapsed={elapsed}s log={log_path}", flush=True)
        if args.stop_on_fail and run["failed"]:
            break

    print("\nNEEDLE PROMPT-LENGTH LADDER SUMMARY:", flush=True)
    rows = [nr.best_arm_row(r["label"], {"levels": r.get("levels") or {}})
            for r in runs]
    print(nr.format_best_table(rows), flush=True)
    try:
        plot_path = os.path.join(out_dir, "missrate.png")
        pm.plot_results_dir(
            out_dir, plot_path,
            args.plot_title or f"{args.model} - needle miss rate vs context")
        print(f"missrate plot: {plot_path}", flush=True)
    except Exception as e:
        print(f"WARN: missrate plot not written: {e}", flush=True)
    failed = [r["label"] for r in runs if r["failed"]]
    print(f"LADDER RESULT: {'PASS' if not failed else 'FAIL'} "
          f"({len(runs) - len(failed)}/{len(runs)} rungs PASS; failed context lengths: {failed})",
          flush=True)
    print(f"ladder json: {ladder_path}", flush=True)
    if all(r.get("instrument") for r in runs):
        return 2
    if not runs:
        return 2
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
