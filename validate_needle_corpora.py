#!/usr/bin/env python3
"""Validate the needle prompt-length corpora before any LLM request.

Ladder corpora (common-word-needle-128k / -192k / -256k / -384k):
  1. verify the vendored corpus sha256 against test_needles_v2.NAMED_TESTS;
  2. calibrate body_chars against the engine tokenizer (/tokenize, no LLM
     generation) until the built prompt is within +/-0.5% of the length target;
  3. run the deterministic needle_guard over the exact built prompt;
  4. run `python3 corpus-gen/corpus_gen.py prove --corpus FILE --document DOCUMENT`
     and require VERDICT CORPUS_UNAMBIGUOUS;
  5. write a validation receipt (json) — no chat/completion request is sent.

Quick excerpt corpora (quick-needle-8k / -16k / -32k / -64k):
  Derived from the longest ladder corpus (384K, 3072 needles) by the saved
  text-file offset vs needle-count record. Needle count is exact (64 / 128 /
  256 / 512); context length is approximate and NOT calibrated. Validation
  checks the source sha, reference sha, exact planted-needle count, needle
  guard, and corpus-gen prove — all offline (zero network / LLM requests).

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


def guard_counts_text(g):
    return {"corpus": g["n_corpus"], "extracted": g["n_extracted"],
            "occurrences_total": g["occurrences_total"],
            "duplicate_keys": len(g["duplicate_keys"]),
            "contained": len(g["contained"]),
            "missing": len(g["missing"]), "extra": len(g["extra"]),
            "duplicate_in_prompt": len(g["duplicate_in_prompt"]),
            "not_once": len(g["not_once"])}


def run_prove(script, corpus_path, doc_path):
    proc = subprocess.run(
        [sys.executable, script, "prove", "--corpus", corpus_path,
         "--document", doc_path],
        capture_output=True, text=True)
    prove_ok = proc.returncode == 0 and "VERDICT CORPUS_UNAMBIGUOUS" in proc.stdout
    check_lines = [ln for ln in proc.stdout.splitlines()
                   if "[PASS]" in ln or "[FAIL]" in ln]
    cpass = sum(1 for ln in check_lines if "[PASS]" in ln)
    cfail = sum(1 for ln in check_lines if "[FAIL]" in ln)
    return prove_ok, proc.returncode, cpass, cfail


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenize-url", required=False, default=None,
                    help="engine /tokenize URL (required for ladder corpora; "
                         "NOT used by quick excerpt validation)")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "corpora", "validation"),
                    help="receipt output directory")
    ap.add_argument("--lengths", default="128k,192k,256k,384k,8k,16k,32k,64k",
                    help="comma list of corpus labels to validate "
                         "(ladder: 128k,192k,256k,384k; quick: 8k,16k,32k,64k)")
    ap.add_argument("--tol-frac", type=float, default=v2.TARGET_PROMPT_TOL_FRAC,
                    help="prompt-token calibration tolerance (default 0.005 = 0.5%%; ladder only)")
    ap.add_argument("--corpus-gen-script",
                    default=os.path.join(HERE, "corpus-gen", "corpus_gen.py"),
                    help="corpus-gen Python script used for prove")
    ap.add_argument("--document-dir", default=None,
                    help="directory for built prompt documents (default: fresh temp dir)")
    ap.add_argument("--show-guard-counts", action="store_true",
                    help="print raw guard counters for debugging (default: only 'verified')")
    args = ap.parse_args()

    selected = [x.strip().lower() for x in args.lengths.split(",") if x.strip()]
    ladder_by_label = {x[0]: x for x in v2.LENGTH_LADDER}
    quick_by_label = {x[0]: x[1] for x in v2.QUICK_EXCERPT_TESTS}
    all_labels = set(ladder_by_label) | set(quick_by_label)
    missing = [x for x in selected if x not in all_labels]
    if missing:
        raise SystemExit(f"FATAL: unknown length label(s): {missing}; "
                         f"choose from {sorted(all_labels)}")
    if any(x in ladder_by_label for x in selected) and not args.tokenize_url:
        raise SystemExit("FATAL: --tokenize-url is required for ladder corpora validation")
    if not os.path.exists(args.corpus_gen_script):
        raise SystemExit(f"FATAL: corpus-gen script missing: {args.corpus_gen_script}")

    os.makedirs(args.out_dir, exist_ok=True)
    doc_dir = args.document_dir or tempfile.mkdtemp(prefix="needle-corpus-validation-")
    os.makedirs(doc_dir, exist_ok=True)
    if args.tokenize_url:
        os.environ["QC_TOKENIZE_URL"] = args.tokenize_url
    slug_model = slug(args.model)
    story = None

    receipts = []
    failures = []

    def receipt_path(name):
        return os.path.join(args.out_dir, f"{name}.{slug_model}.validation.json")

    def write_receipt(row, name):
        with open(receipt_path(name), "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2)

    for label in selected:
        if label in quick_by_label:
            # ---------------- quick excerpt corpus (offline, exact needles) ----------------
            name = quick_by_label[label]
            meta = v2.NAMED_TESTS[name]
            corpus_path = os.path.join(HERE, "corpora", meta["corpus"])
            row = {"test": name, "length": label.upper(), "quick_excerpt": True,
                   "source_corpus_file": meta["corpus"],
                   "source_corpus_sha256": meta["sha256"],
                   "subset_corpus_file": meta.get("subset_corpus"),
                   "subset_sha256": meta.get("subset_sha256"),
                   "expected_needles": meta["excerpt_needles"],
                   "approx_prompt_tokens": meta.get("approx_prompt_tokens"),
                   "context_length_exact": False,
                   "tokenizer_model": args.model,
                   "tokenize_url": args.tokenize_url,
                   "llm_requests_sent": 0}
            try:
                v2.verify_corpus_sha(corpus_path, meta["sha256"])
                corpus = v2.load_corpus(corpus_path)
                prefix, words, ex_target, _idx = v2.load_excerpt_reference(meta)
                needles = [x for x in corpus["needles"] if x["word"] in words]
                if len(needles) != int(meta["excerpt_needles"]):
                    raise SystemExit(f"excerpt subset has {len(needles)} needles, "
                                     f"expected {meta['excerpt_needles']}")
                needles.sort(key=lambda x: x["pos"])
                prompt = prefix + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
                row["needle_count_exact"] = len(needles)
                row["prefix_end_byte"] = ex_target.get("prefix_end_byte")
                row["prefix_chars"] = len(prefix)
                doc_path = os.path.join(doc_dir, f"{label}.document")
                with open(doc_path, "w", encoding="utf-8") as f:
                    f.write(prompt)
                row["document_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                row["document_chars"] = len(prompt)

                g = ng.guard(needles, prompt)
                row["needle_guard_verified"] = bool(g["ok"])
                if args.show_guard_counts:
                    row["needle_guard_counts"] = guard_counts_text(g)
                if not g["ok"]:
                    row["ok"] = False
                    row["error"] = "needle guard failed"
                    failures.append(row)
                    receipts.append(row)
                    write_receipt(row, name)
                    print(f"[{label.upper()}] FAIL needle guard: missing={g['missing'][:5]} "
                          f"extra={g['extra'][:5]} not_once={g['not_once'][:5]}", flush=True)
                    continue

                # The excerpted subset corpus is vendored in the repo; verify it
                # against the source-derived needles, then prove it directly.
                sub_path = os.path.join(HERE, "corpora", meta["subset_corpus"])
                v2.verify_corpus_sha(sub_path, meta["subset_sha256"])
                sub_corpus = v2.load_corpus(sub_path)
                if sub_corpus["needles"] != needles:
                    raise SystemExit(f"vendored subset corpus {meta['subset_corpus']} "
                                     f"does not match the excerpt needles")
                prove_ok, prove_rc, cpass, cfail = run_prove(
                    args.corpus_gen_script, sub_path, doc_path)
                row["prove_verdict"] = "CORPUS_UNAMBIGUOUS" if prove_ok else "CORPUS_AMBIGUOUS"
                row["prove_rc"] = prove_rc
                row["prove_checks_passed"] = cpass
                row["prove_checks_failed"] = cfail
                row["ok"] = bool(prove_ok and g["ok"])
                if not prove_ok:
                    row["error"] = "corpus-gen prove failed"
                    failures.append(row)
                receipts.append(row)
                write_receipt(row, name)
                print(f"[{label.upper()}] quick excerpt needles={len(needles)} "
                      f"prefix_end_byte={ex_target.get('prefix_end_byte')} "
                      f"approx_prompt_tokens={meta.get('approx_prompt_tokens')} "
                      f"needle guard {'verified' if g['ok'] else 'FAILED'} | "
                      f"prove={row['prove_verdict']} | receipt={receipt_path(name)}", flush=True)
            except SystemExit as e:
                row["ok"] = False
                row["error"] = str(e)
                failures.append(row)
                receipts.append(row)
                write_receipt(row, name)
                print(f"[{label.upper()}] FAIL: {e}", flush=True)
            continue

        # ---------------- ladder corpus (tokenizer-calibrated) ----------------
        if story is None:
            story = v2.load_story()
        _, name, file, sha, target = ladder_by_label[label]
        corpus_path = os.path.join(HERE, "corpora", file)
        row = {"test": name, "length": label.upper(), "quick_excerpt": False,
               "corpus_file": file, "corpus_sha256": sha,
               "target_prompt_tokens": target,
               "tokenizer_model": args.model, "tokenize_url": args.tokenize_url,
               "llm_requests_sent": 0}
        try:
            v2.verify_corpus_sha(corpus_path, sha)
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
                write_receipt(row, name)
                print(f"[{label.upper()}] FAIL calibration: prompt_tokens={cal['prompt_tokens']} "
                      f"target={target}", flush=True)
                continue

            hay, receipt = v2.build_haystack(needles, story, cal["body_chars"])
            prompt = hay + "\n\n" + v2.ASK_TEMPLATE.format(n=len(needles)) + "\n"
            row["hay_chars"] = len(hay)
            row["placement"] = {k: receipt[k] for k in
                                ("first", "last", "gap_mean", "gap_max", "gap_min")}
            row["placement"]["uniform"] = bool(receipt.get("uniform"))
            doc_path = os.path.join(doc_dir, f"{label}.document")
            with open(doc_path, "w", encoding="utf-8") as f:
                f.write(prompt)
            row["document_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            row["document_chars"] = len(prompt)

            g = ng.guard(needles, prompt)
            row["needle_guard_verified"] = bool(g["ok"])
            if args.show_guard_counts:
                row["needle_guard_counts"] = guard_counts_text(g)
            if not g["ok"]:
                row["ok"] = False
                row["error"] = "needle guard failed"
                failures.append(row)
                receipts.append(row)
                write_receipt(row, name)
                print(f"[{label.upper()}] FAIL needle guard: missing={g['missing'][:5]} "
                      f"extra={g['extra'][:5]} not_once={g['not_once'][:5]}", flush=True)
                continue

            prove_ok, prove_rc, cpass, cfail = run_prove(
                args.corpus_gen_script, corpus_path, doc_path)
            row["prove_verdict"] = "CORPUS_UNAMBIGUOUS" if prove_ok else "CORPUS_AMBIGUOUS"
            row["prove_rc"] = prove_rc
            row["prove_checks_passed"] = cpass
            row["prove_checks_failed"] = cfail
            row["ok"] = bool(prove_ok and g["ok"] and cal["ok"])
            if not prove_ok:
                row["error"] = "corpus-gen prove failed"
                failures.append(row)
            receipts.append(row)
            write_receipt(row, name)
            print(f"[{label.upper()}] target={target} prompt_tokens={cal['prompt_tokens']} "
                  f"body_chars={cal['body_chars']} needle guard "
                  f"{'verified' if g['ok'] else 'FAILED'} | prove={row['prove_verdict']} "
                  f"| receipt={receipt_path(name)}", flush=True)
        except SystemExit as e:
            row["ok"] = False
            row["error"] = str(e)
            failures.append(row)
            receipts.append(row)
            write_receipt(row, name)
            print(f"[{label.upper()}] FAIL: {e}", flush=True)

    print("\nCORPUS LENGTH VALIDATION SUMMARY:", flush=True)
    for r in receipts:
        cheap = r.get("quick_excerpt")
        tgt = (r.get("approx_prompt_tokens") if cheap else r.get("target_prompt_tokens"))
        ptok = "excerpt" if cheap else r.get("prompt_tokens")
        print(f"  {r['length']:5} {'quick' if cheap else 'ladder'} target={tgt} "
              f"prompt_tokens={ptok} "
              f"guard={'verified' if r.get('needle_guard_verified') else 'FAILED'} "
              f"prove={r.get('prove_verdict')} ok={r.get('ok')}", flush=True)
    failed_labels = [r["length"] for r in receipts if not r.get("ok")]
    print(f"VALIDATION VERDICT {'PASS' if not failed_labels else 'FAIL'} "
          f"({len(receipts) - len(failed_labels)}/{len(receipts)} corpora validated; "
          f"LLM requests sent: 0)", flush=True)
    return 0 if not failed_labels else 1


if __name__ == "__main__":
    sys.exit(main())
