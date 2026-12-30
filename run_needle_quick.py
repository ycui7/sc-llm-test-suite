#!/usr/bin/env python3
"""Run quick 8K/16K/32K/64K needle tests (excerpts of the longest 384K corpus).

These are standalone sanity checks outside the prompt-length ladder: the
planted needle count is exact (8K -> 64, 16K -> 128, 32K -> 256, 64K -> 512)
at the same density (1024 needles per 128K prompt tokens); context length is
approximate and is not calibrated. Each rung is a registered named test in
test_needles_v2.py.

Exit 0 if all selected quick tests PASS (any effort >= medium); 1 if any FAIL;
2 if no rung produced a usable result.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--tokenize-url", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY"))
    ap.add_argument("--ctx", type=int, default=1_048_576)
    ap.add_argument("--lengths", default="8k,16k,32k,64k")
    ap.add_argument("--effort-list", default=None,
                    help="comma list for --effort-sweep; omit = engine discovery")
    ap.add_argument("--per-line-allow", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--idle-stall-s", type=float, default=1800.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plot-title", default=None,
                    help="title for missrate.png (e.g. 'vendor/repo [quant] [ctx]')")
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()

    tokenize_url = args.tokenize_url or derive_tokenize_url(args.base_url)
    by_label = {x[0]: x[1] for x in v2.QUICK_EXCERPT_TESTS}
    selected = [x.strip().lower() for x in args.lengths.split(",") if x.strip()]
    missing = [x for x in selected if x not in by_label]
    if missing:
        raise SystemExit(f"FATAL: unknown quick label(s): {missing}; "
                         f"choose from {sorted(by_label)}")

    out_dir = args.out_dir or os.path.join(
        HERE, "results", "quick-needle-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["QC_TOKENIZE_URL"] = tokenize_url
    summary_path = os.path.join(out_dir, "quick.json")

    runs = []
    for idx, label in enumerate(selected, 1):
        name = by_label[label]
        meta = v2.NAMED_TESTS[name]
        save_path = os.path.join(out_dir, f"{name}.json")
        prefix = os.path.join(out_dir, name)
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
        if args.effort_list:
            cmd += ["--effort-sweep", "--effort-list", args.effort_list]
        else:
            cmd += ["--effort-sweep"]
        print(f"=== QUICK NEEDLE RUNG {idx}/{len(selected)}: {label.upper()} "
              f"(needles={meta['excerpt_needles']} exact; context ~approx_tokens) ===",
              flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                  env=env, text=True)
        elapsed = round(time.time() - t0, 1)
        run = {"label": label.upper(), "test": name,
               "source_corpus": meta["corpus"], "source_corpus_sha256": meta["sha256"],
               "excerpt_needles": meta["excerpt_needles"],
               "approx_prompt_tokens": meta.get("approx_prompt_tokens"),
               "context_length_exact": False,
               "exit_code": proc.returncode, "elapsed_s": elapsed,
               "log": log_path, "result_json": save_path}
        if os.path.exists(save_path):
            try:
                s = json.load(open(save_path, encoding="utf-8"))
                run["verdict"] = s.get("verdict") or ("PASS" if s.get("ok") else "FAIL")
                run["passed_at"] = s.get("passed_at") or []
                timing = {}
                for a in (s.get("arms") or []):
                    lv = a.get("effort")
                    t = (a.get("timing") or {}).get("total_s")
                    if lv is not None and isinstance(t, (int, float)):
                        timing[lv] = t
                run["levels"] = {lv: {"recall": r.get("recall"),
                                      "n_expected": r.get("n_expected"),
                                      "verdict": r.get("verdict"),
                                      "finish_reason": r.get("finish_reason"),
                                      "elapsed_s": timing.get(lv)}
                                 for lv, r in (s.get("levels") or {}).items()}
            except Exception as e:
                run["verdict"] = "INSTRUMENT"
                run["error"] = f"could not parse result json: {e}"
        else:
            run["verdict"] = "INSTRUMENT"
            run["error"] = "no result json written"
        run["failed"] = run["verdict"] != "PASS"
        runs.append(run)
        quick = {"suite": "needle-quick", "model": args.model,
                 "base_url": args.base_url, "tokenize_url": tokenize_url,
                 "ctx": args.ctx, "effort_list": args.effort_list,
                 "lengths_run": [r["label"] for r in runs], "runs": runs,
                 "failed_labels": [r["label"] for r in runs if r["failed"]],
                 "all_pass": all(r["verdict"] == "PASS" for r in runs),
                 "note": "quick excerpt tests: needle count exact; context length approximate"}
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(quick, f, indent=2)
        print(f"QUICK {label.upper()}: exit={proc.returncode} verdict={run['verdict']} "
              f"passed_at={run.get('passed_at')} elapsed={elapsed}s log={log_path}",
              flush=True)
        if args.stop_on_fail and run["failed"]:
            break

    print("\nQUICK NEEDLE SUMMARY:", flush=True)
    rows = [nr.best_arm_row(r["label"], {"levels": r.get("levels") or {}})
            for r in runs]
    print(nr.format_best_table(rows), flush=True)
    try:
        plot_path = os.path.join(out_dir, "missrate.png")
        pm.plot_results_dir(
            out_dir, plot_path,
            args.plot_title or f"{args.model} - quick needle miss rate vs context")
        print(f"missrate plot: {plot_path}", flush=True)
    except Exception as e:
        print(f"WARN: missrate plot not written: {e}", flush=True)
    failed = [r["label"] for r in runs if r["failed"]]
    print(f"QUICK RESULT: {'PASS' if not failed else 'FAIL'} "
          f"({len(runs) - len(failed)}/{len(runs)} quick rungs PASS; failed: {failed})",
          flush=True)
    print(f"quick json: {summary_path}", flush=True)
    if runs and all(r.get("error", "").startswith("no result json") for r in runs):
        return 2
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
