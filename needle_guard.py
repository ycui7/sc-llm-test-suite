#!/usr/bin/env python3
"""Needle soundness guard (owner directive 2026-12-28).

Deterministic, engine-free gate that must PASS before the needle test prompt is
sent to an LLM:

  1. every needle key is unique in the needle list (no duplicates, no key is a
     substring of another key);
  2. every needle embedded in the prompt is retrievable deterministically from
     the prompt text itself (archive sentence form) -- ALL corpus needles are
     found exactly once, with the exact value, and nothing extra is found;
  3. every needle key occurs EXACTLY ONCE as a whole key token in the prompt
     sent out (a key that also appears in the story prose -- e.g. a single
     common word like 'beauty' -- would make any hit unattributable: an
     "incorrect hit").

CLI:
  python3 needle_guard.py --corpus corpora/x.json --document prompt.txt
  python3 needle_guard.py --corpus corpora/x.json --list-needles
  python3 needle_guard.py --corpus corpora/x.json --document prompt.txt --json
Exit 0 = PASS, 1 = FAIL, 2 = usage/IO error.
"""
import argparse
import json
import re
import sys

NEEDLE_SENT_RE = re.compile(
    r"The archive entry for (\S+) carries the number (\d{5})\.")
ANSWER_LINE_RE = re.compile(r"^[ \t]*(\S+)[ \t]*=>[ \t]*(\d{5})[ \t]*$", re.M)


def load_corpus_needles(path):
    """Return the corpus needle list as [(word, value_str), ...] in corpus order."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = []
    for x in d.get("needles", []):
        out.append((str(x["word"]), str(x["value"])))
    return out


def extract_needles_from_prompt(prompt):
    """Deterministically extract every embedded archive needle from the prompt."""
    return NEEDLE_SENT_RE.findall(prompt)


def _token_occurrences(prompt, word):
    pat = re.compile(r"(?<![A-Za-z0-9-])" + re.escape(word) + r"(?![A-Za-z0-9-])")
    return len(pat.findall(prompt))


def guard(needles, prompt):
    """Check the needle corpus and the built prompt; return a verdict dict.

    `needles` may be [(word, value), ...] or the corpus JSON needle dicts
    [{"word": ..., "value": ...}, ...].
    """
    pairs = []
    for x in needles:
        if isinstance(x, dict):
            pairs.append((str(x["word"]), str(x["value"])))
        else:
            pairs.append((str(x[0]), str(x[1])))
    corpus_pairs = pairs
    words = [w for w, _ in corpus_pairs]
    n = len(words)

    # (1) uniqueness within the needle list
    seen = set()
    duplicate_keys = []
    for w in words:
        if w in seen:
            duplicate_keys.append(w)
        seen.add(w)
    contained = []
    for i, a in enumerate(words):
        if not a:
            continue
        for j, b in enumerate(words):
            if i != j and a in b:
                contained.append([a, b])
                break

    # (2) deterministic retrieval of every needle from the prompt text
    extracted = extract_needles_from_prompt(prompt)
    ex_words = [w for w, _ in extracted]
    ex_distinct = set(extracted)
    want = set(corpus_pairs)
    missing = sorted([list(p) for p in (want - ex_distinct)])
    extra = sorted([list(p) for p in (ex_distinct - want)])
    ex_counts = {}
    for p in extracted:
        ex_counts[p] = ex_counts.get(p, 0) + 1
    duplicate_in_prompt = sorted([[w, v, c] for (w, v), c in ex_counts.items() if c > 1])

    # (3) whole-token occurrence of every key in the whole prompt == 1
    not_once = []
    occ_total = 0
    for w in words:
        if not w or any(ch.isspace() for ch in w):
            not_once.append([w, -1])
            continue
        c = _token_occurrences(prompt, w)
        occ_total += c
        if c != 1:
            not_once.append([w, c])

    ok = (not duplicate_keys and not contained and not missing and not extra
          and not duplicate_in_prompt and not not_once
          and len(extracted) == n)
    return {
        "ok": ok, "verdict": "PASS" if ok else "FAIL",
        "n_corpus": n, "n_extracted": len(extracted),
        "duplicate_keys": duplicate_keys, "contained": contained,
        "missing": missing, "extra": extra,
        "duplicate_in_prompt": duplicate_in_prompt,
        "not_once": not_once, "occurrences_total": occ_total,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True, help="needle corpus JSON")
    ap.add_argument("--document", help="the exact prompt text sent to the model")
    ap.add_argument("--list-needles", action="store_true",
                    help="print every needle from the corpus as '<word> => <value>' and exit")
    ap.add_argument("--json", action="store_true", help="print the verdict dict as JSON")
    args = ap.parse_args(argv)

    try:
        needles = load_corpus_needles(args.corpus)
    except Exception as e:
        print(f"NEEDLE-GUARD: ERROR cannot read corpus {args.corpus}: {e}", flush=True)
        return 2

    if args.list_needles:
        for w, v in needles:
            print(f"{w} => {v}")
        print(f"NEEDLE-GUARD: LISTED n={len(needles)}", flush=True)
        return 0

    if not args.document:
        print("NEEDLE-GUARD: ERROR pass --document (or --list-needles)", flush=True)
        return 2
    try:
        with open(args.document, encoding="utf-8") as f:
            prompt = f.read()
    except Exception as e:
        print(f"NEEDLE-GUARD: ERROR cannot read document {args.document}: {e}", flush=True)
        return 2

    r = guard(needles, prompt)
    if args.json:
        print(json.dumps(r))
    else:
        print(f"NEEDLE-GUARD: {r['verdict']} | corpus={r['n_corpus']} extracted={r['n_extracted']} "
              f"occurrences_total={r['occurrences_total']} "
              f"duplicate_keys={len(r['duplicate_keys'])} contained={len(r['contained'])} "
              f"missing={len(r['missing'])} extra={len(r['extra'])} "
              f"duplicate_in_prompt={len(r['duplicate_in_prompt'])} not_once={len(r['not_once'])}",
              flush=True)
        for w, c in r["not_once"][:12]:
            print(f"  NOT-ONCE KEY: {w!r} occurs {c} time(s) in the prompt (must be exactly 1)", flush=True)
        for a, b in r["contained"][:8]:
            print(f"  CONTAINED KEY: {a!r} is a substring of {b!r}", flush=True)
        if r["missing"]:
            print(f"  MISSING FROM PROMPT: {r['missing'][:8]}", flush=True)
        if r["extra"]:
            print(f"  EXTRA IN PROMPT: {r['extra'][:8]}", flush=True)
        if r["duplicate_in_prompt"]:
            print(f"  DUPLICATE IN PROMPT: {r['duplicate_in_prompt'][:8]}", flush=True)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
