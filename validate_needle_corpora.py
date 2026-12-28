#!/usr/bin/env python3
"""Validate the needle prompt-length corpora before any LLM request.

For each registered length ladder entry (common-word-needle-128k / -192k /
-256k / -384k):
  1. verify the vendored corpus sha256 against test_needles_v2.NAMED_TESTS;
  2. calibrate body_chars against the engine tokenizer (/tokenize, no LLM
     generation) until the built prompt is within +/-0.5% of the length target;
  3. run the deterministic needle_guard over the exact built prompt;
  4. run `corpus-gen prove --corpus FILE --document DOCUMENT` and require
     VERDICT CORPUS_UNAMBIGUOUS;
  5. write a validation receipt (json) — no chat/completion request is sent.

Exit 0 only if every selected corpus validates.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_needles_v2 as v2  # noqa: E402
import needle_guard as ng  # noqa: E402
from qc_consistency import calibrate_body_chars  # noqa: E402


def slug(s):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-") or "model"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenize-url", required=True,
                    help="engine /tokenize URL (e.g. http://host:8000/tokenize)")
    ap.add_argument("--model", required=True, help="served model name for /tokenize")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "corpora", "validation"),
                    help="receipt output directory")
    ap.add_argument("--lengths", default="128k,192k,256k,384k",
                    help="comma list of ladder labels to validate (default all four)")
    ap.add_argument("--tol-frac", type=float, default=v2.TARGET_PROMPT_TOL_FRAC,
                    help="prompt-token calibration tolerance (default 0.005 = 0.5%%)")
    ap.add_argument("--corpus-gen-bin",
                    default=os.path.join(HERE, "corpus-gen", "target", "release", "corpus-gen"),
                    help="corpus-gen binary used for prove")
    ap.add_argument("--document-dir", default=None,
                    help="directory for built prompt documents (default: fresh temp dir)")
    ap.add_argument("--show-guard-counts", action="store_true",
                    help="print raw guard counters for debugging (default: only 'verified')")
    args = ap.parse_args()

    selected = [x.strip().lower() for x in args.lengths.split(",") if x.strip()]
    by_label = {x[0]: x for x in v2.LENGTH_LADDER}
    missing = [x for x in selected if x not in by_label]
    if missing:
        raise SystemExit(f"FATAL: unknown length label(s): {missing}; "
                         f"choose from {sorted(by_label)}")
    if not os.path.exists(args.corpus_gen_bin):
        raise SystemExit(f"FATAL: corpus-gen binary missing: {args.corpus_gen_bin} "
                         f"(build it in corpus-gen/ first)")

    os.makedirs(args.out_dir, exist_ok=True)
    doc_dir = args.document_dir or tempfile.mkdtemp(prefix="needle-corpus-validation-")
    os.makedirs(doc_dir, exist_ok=True)
    os.environ["QC_TOKENIZE_URL"] = args.tokenize_url
    slug_model = slug(args.model)
    story = v2.load_story()

    receipts = []
    failures = []
    for label in selected:
        _, name, file, sha, target = by_label[label]
        corpus_path = os.path.join(HERE, "corpora", file)
        row = {"test": name, "length": label.upper(), "corpus_file": file,
               "corpus_sha256": sha, "target_prompt_tokens": target,
               "tokenizer_model": args.model, "tokenize_url": args.tokenize_url,
               "llm_requests_sent": 0}
        try:
            got_sha = v2.verify_corpus_sha(corpus_path, sha)
            corpus = v2.load_corpus(corpus_path)
            needles = corpus["needles"]

            def measure(chars):
                h, _ = v2.build_haystack(needles, story, chars)
                p = h + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
                return v2.count_tokens("http://unused/v1", args.model, p,
                                       api_key=None, timeout=300.0)

            cal = calibrate_body_chars(measure, target=target, tol_frac=args.tol_frac,
                                       initial=max(1000, int(target * 4.3)))
            row["body_chars"] = cal["body_chars"]
            row["prompt_tokens"] = cal["prompt_tokens"]
            row["calibration_iters"] = cal["iters"]
            row["tol_frac"] = args.tol_frac
            if not cal["ok"]:
                row["ok"] = False
                row["error"] = ("prompt calibration failed: "
                                f"last measured {cal['prompt_tokens']} vs target {target}")
                failures.append(row)
                receipts.append(row)
                print(f"[{label.upper()}] FAIL calibration: prompt_tokens={cal['prompt_tokens']} "
                      f"target={target}", flush=True)
                continue

            hay, receipt = v2.build_haystack(needles, story, cal["body_chars"])
            prompt = hay + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
            row["hay_chars"] = len(hay)
            row["placement"] = {k: receipt[k] for k in
                                ("first", "last", "gap_mean", "gap_max", "gap_min")}
            doc_path = os.path.join(doc_dir, f"{label}.document")
            with open(doc_path, "w", encoding="utf-8") as f:
                f.write(prompt)
            row["document_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            row["document_chars"] = len(prompt)

            g = ng.guard(needles, prompt)
            row["needle_guard_verified"] = bool(g["ok"])
            if args.show_guard_counts:
                row["needle_guard_counts"] = {
                    "corpus": g["n_corpus"], "extracted": g["n_extracted"],
                    "occurrences_total": g["occurrences_total"],
                    "duplicate_keys": len(g["duplicate_keys"]),
                    "contained": len(g["contained"]),
                    "missing": len(g["missing"]), "extra": len(g["extra"]),
                    "duplicate_in_prompt": len(g["duplicate_in_prompt"]),
                    "not_once": len(g["not_once"]),
                }
            if not g["ok"]:
                row["ok"] = False
                row["error"] = "needle guard failed"
                failures.append(row)
                receipts.append(row)
                print(f"[{label.upper()}] FAIL needle guard: missing={g['missing'][:5]} "
                      f"extra={g['extra'][:5]} not_once={g['not_once'][:5]}", flush=True)
                continue

            proc = subprocess.run(
                [args.corpus_gen_bin, "prove", "--corpus", corpus_path,
                 "--document", doc_path],
                capture_output=True, text=True)
            prove_ok = proc.returncode == 0 and "VERDICT CORPUS_UNAMBIGUOUS" in proc.stdout
            row["prove_verdict"] = ("CORPUS_UNAMBIGUOUS" if prove_ok else "CORPUS_AMBIGUOUS")
            row["prove_rc"] = proc.returncode
            # keep only the compact check summary in the receipt, not the full log
            check_lines = [ln for ln in proc.stdout.splitlines() if "[PASS]" in ln or "[FAIL]" in ln]
            row["prove_checks_passed"] = sum(1 for ln in check_lines if "[PASS]" in ln)
            row["prove_checks_failed"] = sum(1 for ln in check_lines if "[FAIL]" in ln)
            row["ok"] = bool(prove_ok and g["ok"] and cal["ok"])
            if not prove_ok:
                row["error"] = "corpus-gen prove failed"
                failures.append(row)
            receipts.append(row)
            out_path = os.path.join(args.out_dir,
                                    f"{name}.{slug_model}.validation.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(row, f, indent=2)
            print(f"[{label.upper()}] target={target} prompt_tokens={cal['prompt_tokens']} "
                  f"body_chars={cal['body_chars']} needle guard "
                  f"{'verified' if g['ok'] else 'FAILED'} | prove={row['prove_verdict']} "
                  f"| receipt={out_path}", flush=True)
        except SystemExit as e:
            row["ok"] = False
            row["error"] = str(e)
            failures.append(row)
            receipts.append(row)
            print(f"[{label.upper()}] FAIL: {e}", flush=True)

    print("\nCORPUS LENGTH VALIDATION SUMMARY:", flush=True)
    for r in receipts:
        print(f"  {r['length']:5} target={r['target_prompt_tokens']} "
              f"prompt_tokens={r.get('prompt_tokens')} "
              f"guard={'verified' if r.get('needle_guard_verified') else 'FAILED'} "
              f"prove={r.get('prove_verdict')} ok={r.get('ok')}", flush=True)
    failed_labels = [r["length"] for r in receipts if not r.get("ok")]
    print(f"VALIDATION VERDICT {'PASS' if not failed_labels else 'FAIL'} "
          f"({len(receipts) - len(failed_labels)}/{len(receipts)} corpora validated; "
          f"LLM requests sent: 0)", flush=True)
    return 0 if not failed_labels else 1


if __name__ == "__main__":
    sys.exit(main())
