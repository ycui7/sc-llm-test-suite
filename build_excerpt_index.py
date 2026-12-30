#!/usr/bin/env python3
"""Build the longest-corpus reference haystack and its excerpt offset record.

Owner directive 2026-12-28: quick short-context needle tests are derived by
excerpting the longest ladder corpus (same density: 1024 needles / 128K prompt
tokens). Context length of an excerpt need not be exact; the number of
planted needles must be exact.

Outputs:
  corpora/reference/common-word-needle-384k.haystack.txt
      Deterministic reference haystack text for the 384K corpus (all 3072 needles).
  corpora/reference/common-word-needle-384k.excerpt-index.json
      Offset record: for every planted needle count k = 1..3072, the byte offset
      in the reference text just after the k-th needle line (prefix_end_byte).
      Future excerpt action: bytes[0:prefix_end_byte] + ask(n=k) contains exactly
      k planted needles, no calibration or rebuild required.

Stdlib only; no network or LLM calls.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_needles_v2 as v2  # noqa: E402

SOURCE_CORPUS = os.path.join(HERE, "corpora", "corpus-3072-common-key-384k-s384.json")
REF_DIR = os.path.join(HERE, "corpora", "reference")
REF_TEXT = os.path.join(REF_DIR, "common-word-needle-384k.haystack.txt")
INDEX_PATH = os.path.join(REF_DIR, "common-word-needle-384k.excerpt-index.json")
# Canonical reference build size (model-independent; context length need not be
# exact for excerpts). 1,841,044 chars was the validated 384K-corpus body_chars
# on the Qwen3.8-27B tokenizer (383,166 prompt tokens).
BODY_CHARS_DEFAULT = 1_841_044
QUICK_TARGETS = {"8k": 64, "16k": 128, "32k": 256, "64k": 512}


def main():
    body_chars = BODY_CHARS_DEFAULT
    if len(sys.argv) > 1:
        body_chars = int(sys.argv[1])

    with open(SOURCE_CORPUS, "rb") as f:
        source_bytes = f.read()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    corpus = json.loads(source_bytes.decode("utf-8"))
    needles = corpus["needles"]

    story = v2.load_story()
    hay, receipt = v2.build_haystack(needles, story, body_chars)
    os.makedirs(REF_DIR, exist_ok=True)
    with open(REF_TEXT, "w", encoding="utf-8") as f:
        f.write(hay)
    hay_b = hay.encode("utf-8")
    ref_sha = hashlib.sha256(hay_b).hexdigest()

    entries = []
    for x in needles:
        line = v2.needle_line(x).encode("utf-8")
        start = hay_b.find(line)
        if start < 0:
            raise SystemExit(f"FATAL: needle line not found in reference haystack: {x['word']}")
        if hay_b.find(line, start + 1) >= 0:
            raise SystemExit(f"FATAL: needle line occurs more than once: {x['word']}")
        end = hay_b.find(b"\n\n", start)
        if end < 0:
            end = len(hay_b)
        entries.append({"word": x["word"], "value": x["value"],
                        "line_start_byte": start, "prefix_end_byte": end})
    if len(entries) != len(needles):
        raise SystemExit("FATAL: entry count mismatch")
    entries.sort(key=lambda e: e["line_start_byte"])
    for i, e in enumerate(entries, 1):
        e["needle_count"] = i

    targets = {}
    for label, k in QUICK_TARGETS.items():
        end = entries[k - 1]["prefix_end_byte"]
        prefix = hay_b[:end]
        # Exact planted-needle count in the prefix: k, and no (k+1)-th line.
        present = sum(1 for e in entries if e["line_start_byte"] < end)
        if present != k:
            raise SystemExit(f"FATAL: prefix for {label} has {present} needles, expected {k}")
        if k < len(entries) and entries[k]["line_start_byte"] < end:
            raise SystemExit(f"FATAL: prefix for {label} swallowed needle {k + 1}")
        targets[label] = {
            "needle_count": k,
            "prefix_end_byte": end,
            "prefix_chars": len(hay_b[:end].decode("utf-8")),
            "prefix_has_needles": present,
            "approx_prompt_tokens": int(round(384000 * k / len(entries))),
        }

    index = {
        "generator": "build_excerpt_index.py v1",
        "source_corpus": os.path.basename(SOURCE_CORPUS),
        "source_sha256": source_sha,
        "reference_text": os.path.relpath(REF_TEXT, HERE),
        "reference_sha256": ref_sha,
        "reference_body_chars": body_chars,
        "reference_hay_chars": len(hay),
        "reference_hay_bytes": len(hay_b),
        "offset_encoding": "utf-8",
        "offset_units": "bytes",
        "total_needles": len(entries),
        "excerpt_targets": targets,
        "entries": entries,
        "build_note": "prefix_end_byte is the offset just after a needle line; "
                      "text[0:prefix_end_byte] contains exactly needle_count planted needles",
    }
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
        f.write("\n")
    print(f"wrote {os.path.relpath(REF_TEXT, HERE)} bytes={len(hay_b)} sha256={ref_sha}")
    print(f"wrote {os.path.relpath(INDEX_PATH, HERE)} entries={len(entries)}")
    for label, t in targets.items():
        print(f"  {label}: needle_count={t['needle_count']} prefix_end_byte={t['prefix_end_byte']} "
              f"prefix_chars={t['prefix_chars']} approx_prompt_tokens={t['approx_prompt_tokens']}")
    print(f"haystack receipt: {json.dumps(receipt, sort_keys=True)}")


if __name__ == "__main__":
    main()
