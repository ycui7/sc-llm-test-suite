#!/usr/bin/env python3
"""Run the needle context-length ladder (8K..384K) on one model.

The 8K/16K/32K/64K rungs are the vendored quick excerpt tests (exact planted
needle counts 64/128/256/512, approximate context length, no calibration pin);
the 128K/192K/256K/384K rungs are the calibrated prompt-length ladder. One run
covers the full 8K-384K plot axis; not-run rungs are omitted from the curve
contexts. Each rung's verdict is recorded into one ladder JSON so failing
context lengths are explicit. Quick rungs skip the 32K pretest ramp (they are
already short-context checks).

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


DEFAULT_LENGTHS = "8k,16k,32k,64k,128k,192k,256k,384k"


def build_rung_map():
    """Return label -> rung metadata for quick excerpt + calibrated ladder.

    Quick rungs come from test_needles_v2.QUICK_EXCERPT_TESTS (8k/16k/32k/64k;
    no calibration pin, pretest skipped). Ladder rungs come from
    test_needles_v2.LENGTH_LADDER (128k/192k/256k/384k; calibrated, pretest ok).
    """
    out = {}
    for label, name, file, sha, target in v2.LENGTH_LADDER:
        out[label] = {"kind": "ladder", "name": name, "corpus_file": file,
                      "corpus_sha256": sha, "target_prompt_tokens": target}
    for label, name, needles, approx_tokens in v2.QUICK_EXCERPT_TESTS:
        meta = v2.NAMED_TESTS[name]
        out[label] = {"kind": "quick", "name": name,
                      "corpus_file": meta["subset_corpus"],
                      "corpus_sha256": meta["subset_sha256"],
                      "target_prompt_tokens": approx_tokens,
                      "excerpt_needles": needles}
    return out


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
    ap.add_argument("--model", default=None,
                    help="served model id (required unless --replot)")
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY"))
    ap.add_argument("--ctx", type=int, default=1_048_576)
    ap.add_argument("--lengths", default=DEFAULT_LENGTHS,
                    help="comma list: quick 8k,16k,32k,64k + ladder 128k,192k,256k,384k "
                         "(default: all eight = clean 8K-384K plot)")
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
    ap.add_argument("--replot", action="store_true",
                    help="regenerate missrate.png from an existing --out-dir (saved rung JSONs); "
                         "NO requests are sent to the engine")
    args = ap.parse_args()

    if args.replot:
        if not args.out_dir:
            raise SystemExit("FATAL: --replot needs --out-dir <existing ladder results dir>")
        out_dir = args.out_dir
        ladder_path = os.path.join(out_dir, "ladder.json")
        model = args.model
        saved_title = None
        if os.path.exists(ladder_path):
            try:
                ladder_d = json.load(open(ladder_path, encoding="utf-8"))
                model = model or ladder_d.get("model")
                saved_title = ladder_d.get("plot_title")
            except Exception as e:
                print(f"WARN: could not read {ladder_path}: {e}", flush=True)
        title = args.plot_title or saved_title or f"{model or 'model'} - needle miss rate vs context"
        plot_path = os.path.join(out_dir, "missrate.png")
        pm.plot_results_dir(out_dir, plot_path, title)
        print(f"missrate plot (replot, no API calls): {plot_path}", flush=True)
        return 0

    if not args.model:
        raise SystemExit("FATAL: --model is required unless --replot is used")

    tokenize_url = args.tokenize_url or derive_tokenize_url(args.base_url)
    by_label = build_rung_map()
    selected = [x.strip().lower() for x in args.lengths.split(",") if x.strip()]
    missing = [x for x in selected if x not in by_label]
    if missing:
        raise SystemExit(f"FATAL: unknown length label(s): {missing}; "
                         f"choose from {sorted(by_label)}")

    out_dir = args.out_dir or os.path.join(
        HERE, "results", "needle-length-ladder-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    env["QC_TOKENIZE_URL"] = tokenize_url
    ladder_path = os.path.join(out_dir, "ladder.json")

    runs = []
    for idx, label in enumerate(selected, 1):
        meta = by_label[label]
        name = meta["name"]
        target = meta["target_prompt_tokens"]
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
        # The 32K pretest ramp applies to calibrated long-context ladder rungs
        # only; quick rungs are already short-context checks.
        if meta["kind"] == "ladder" and args.pretest:
            cmd += ["--pretest"]
        if args.effort_list:
            cmd += ["--effort-sweep", "--effort-list", args.effort_list]
        else:
            cmd += ["--effort-sweep"]
        print(f"=== LADDER RUNG {idx}/{len(selected)}: {label.upper()} "
              f"({meta['kind']}, target prompt_tokens={target}) ===", flush=True)
        print("CMD: " + " ".join(cmd), flush=True)
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                  env=env, text=True)
        elapsed = round(time.time() - t0, 1)
        run = {"label": label.upper(), "test": name,
               "kind": meta["kind"],
               "corpus_file": meta["corpus_file"],
               "corpus_sha256": meta["corpus_sha256"],
               "target_prompt_tokens": target,
               "exit_code": proc.returncode, "elapsed_s": elapsed,
               "log": log_path, "result_json": save_path}
        if meta["kind"] == "quick":
            run["excerpt_needles"] = meta["excerpt_needles"]
            run["context_length_exact"] = False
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
        ladder = {"suite": "needle-length-ladder", "plot_title": args.plot_title,
                  "model": args.model,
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
