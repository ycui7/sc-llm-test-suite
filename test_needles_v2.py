#!/usr/bin/env python3
"""The needle test: THE one needle harness in the suite (owner ruling 2026-12-28).

It carries four jobs in one pass:
  1. needle retrieval gate -- corpus-gen needles planted uniformly across the
     context, `The secret codeword for <word> is the number <number>.` haystack
     sentence, `<word>: <number>` grader contract, strict grading (ABSENT / WRONG-VALUE /
     FABRICATED / DUPLICATE) by needle class and document decile;
  2. long-context validation -- preflight refuses prompt+budget > served ctx
     (PRECHECK_CTX_FIT); every arm records the engine-measured prompt_tokens
     against ctx, so the summary's long_context block proves the long context
     was actually served and accepted;
  3. engine speed benchmark -- every arm is a timed streaming request; pp_tps =
     prompt_tokens/ttft and tg_tps = completion_tokens/(total-ttft) with raw
     timers, and the multi-arm summary prints mean/spread across arms;
  4. KV-cache stress -- `--repeats N` sends N needle prompts back-to-back on the
     same lane; the kv_cache block records cached_tokens/prompt_tokens per arm
     (warm vs cold) so cache pressure and warm-replay behavior stay visible
     (--vary-prompt gives cold-prefill arms).

The story-haystack runner (test_needles.py) was removed 2026-12-28; this file
is the only needle harness. Filler provenance is unchanged (load_story below).
The corpus needs three things the legacy harness lacked:

  1. needles come from a corpus-gen JSON file (word, value, pos, kind, group), not from index
     arithmetic, and are planted uniformly across the context;
  2. the answer contract is `<word>: <number>`, matching the legacy grader LINE_RE, and
     the haystack sentence is `The secret codeword for <word> is the number <number>.`;
  3. grading separates ABSENT / WRONG-VALUE / FABRICATED / DUPLICATE and reports them BY NEEDLE CLASS
     (word, compound, invented, interference-group) and by document decile, so a spatial defect and a
     class defect are distinguishable instead of both reading as "one family lost".

GRADING CONTRACT (owner directive 2026-12-18, verified form): the PASS/FAIL and the recall of an
arm are computed from the assistant CONTENT stream ONLY. That is what the verified-good instrument
did: the original maxcodeword grader took `ans = msg.get("content") or ""` (HEAD
test_needles_v2.py:448), read reasoning_content only for persistence/accounting (:452), and scored
`g = grade(ans, needles)` (:508); the 1217q head copy (sha256 6388d481...) is identical at those
lines. A merged content+reasoning grader would credit answers the reply never actually gave, so
reasoning is parsed ONLY as an auditable diagnostic (found_in / answer_omission / recall_union)
that must never feed the recall denominator or the verdict. The two parses are cross-checked at
runtime: if grade()'s strict_recall ever disagrees with the independent content-only diagnostic
parse, the run aborts with GRADER_STREAM_MISMATCH instead of quietly grading the wrong stream.

TIMING (added 2026-12-17): every arm is also a free engine speed test. The request is streamed
(qc_stream.stream_chat -- the suite's ONE timing style, same ttft approach as the recipe tools'
bench/exact prior art) and the grade JSON + verdict line carry pp_tps = prompt_tokens/ttft and
tg_tps = completion_tokens/(total-ttft) alongside the raw timers so the derivation is auditable.
`--no-stream` restores the legacy non-streaming request (timers degrade: no ttft, pp/tg null,
never faked from round-trip time). `--repeats N` runs N timed arms of the same corpus (the named
sets operate at 3 arms) with a per-set summary giving mean and spread of pp/tg -- spread matters
on a shared lane. `tensorfold:num_requests_running == 0` is asserted from /metrics before each arm
and re-read after; a persistently busy lane aborts the arm (LANE_BUSY_TIMEOUT) rather than measure
it, and an arm whose gauge was non-zero around it carries timing_valid=False.

Pass criterion is strict: zero absent, zero wrong-value, zero fabricated, zero duplicates
-- counted from CONTENT only.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import needle_report as nr  # noqa: E402
from qc_common import (build_chat_payload, lane_running_requests,  # noqa: E402
                       wait_lane_idle, numeric_summary, build_timing, timing_line,
                       openai_base)
from qc_stream import stream_chat, StreamStall  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(HERE, "corpus")
# concatenation order for the story haystack
CORPUS_FILES = ["pride_and_prejudice.txt", "sherlock_holmes.txt",
                "great_expectations.txt", "moby_dick.txt"]


def load_story(corpus_dir=CORPUS_DIR, files=CORPUS_FILES):
    """Coherent novel prose as paragraphs. Strips the Gutenberg header/footer;
    keeps only substantial paragraphs (>=200 chars) so TOC / advertisement
    cruft never enters the haystack."""
    paras = []
    for fn in files:
        p = os.path.join(corpus_dir, fn)
        if not os.path.exists(p):
            raise SystemExit(f"FATAL: corpus file missing: {p} — run fetch_corpus.sh")
        raw = open(p, encoding="utf-8", errors="replace").read()
        m = re.search(r"\*\*\*\s*START OF (THIS |THE )?PROJECT GUTENBERG.*", raw)
        if m:
            raw = raw[m.end():]
        m = re.search(r"\*\*\*\s*END OF (THIS |THE )?PROJECT GUTENBERG.*", raw)
        if m:
            raw = raw[:m.start()]
        ps = [x.strip().replace("\n", " ") for x in re.split(r"\n\s*\n", raw)]
        paras.extend(x for x in ps if len(x) >= 200)
    total = sum(len(p) for p in paras)
    print(f"story corpus: {len(paras)} paragraphs, {total} chars "
          f"(~{int(total/5.0)} tokens est) from {', '.join(files)}", flush=True)
    return paras
CORPORA_DIR = os.path.join(HERE, "corpora")

# ---------------------------------------------------------------------------
# Named tests (registered 2026-12-17). Vendor layout: corpora/<file>.json with
# the sha256 pinned here; the suite verifies the sha BEFORE any engine call,
# so a silently edited corpus can never produce a comparable arm.
#   * common-word-needle-retrieval: 2048 common English words (7/8 real +
#     1/8 codeword), corpus-gen seed 314159 (seed 42 is banned: models default to it).
#   * codeword-needle-retrieval: 2048 codewords stratified uniform over
#     ENGINE TOKEN count 5..64 (fields: tokens, letters, pos), seed 5150.
# N1-N5 lesson: arms that saved only grades became unprovable. Every run of a
# named test persists raw content AND reasoning_content next to the grade.
# Exit codes: 0 PASS, 1 FAIL, 3 REQUEST_FAILED, 4 EMPTY_CONTENT,
#             5 PARTIAL_TRUNCATED (graded partial), 6 TOKEN_ACCOUNTING_MISMATCH,
#             7 LANE_BUSY_TIMEOUT, 8 STREAM_STALL, 9 GRADER_STREAM_MISMATCH,
#             10 PRECHECK (instrument guard refused to run: calibration drift,
#                ctx fit, or thinking-budget floor -- fired BEFORE any send).
# ---------------------------------------------------------------------------
NAMED_TESTS = {
    "common-word-needle-retrieval": {
        "corpus": "corpus-2048-common-key-s314159.json",
        "sha256": "80281064c210aaad2ad13d7cb3682af09e3082efcc8169d00683ac38c3a79f21",
        "reports": ["recall", "absent", "fabricated", "duplicates", "position_deciles"],
    },
    "codeword-needle-retrieval": {
        "corpus": "corpus-maxcodeword-tokens-s5150.json",
        "sha256": "a3b426ffec9f180b4a17d3acf197fb65658691e3520aa0269290cdfedf11d34a",
        "reports": ["recall", "absent", "fabricated", "duplicates",
                    "token_length_bins", "position_deciles"],
    },
}

# ---------------------------------------------------------------------------
# PROMPT-LENGTH LADDER (owner directive 2026-12-28): the future needle gate is
# run at 128K, 192K, 256K and 384K prompt tokens to expose the context-length
# failure point. Each target length has its OWN vendored corpus (fresh seed,
# disjoint needle words across the ladder) and a target_prompt_tokens pin. The
# harness calibrates --body-chars against the live tokenizer to hit the target
# within 0.5% BEFORE any generation request. K = decimal thousand tokens.
#
# DENSITY IS HELD CONSTANT across the ladder: 1024 needles per 128K prompt
# tokens (owner directive 2026-12-28: 2048 needles at 128K is too dense).
# 128K -> 1024, 192K -> 1536, 256K -> 2048, 384K -> 3072.
# ---------------------------------------------------------------------------
LENGTH_NEEDLES_PER_128K = 1024
LENGTH_LADDER = [
    ("128k", "common-word-needle-128k", "corpus-1024-common-key-128k-s128.json",
     "d691ce8da1d127d5a5545857c01a9799537a7046c7e83d461721b6ab2ff0d440", 128_000),
    ("192k", "common-word-needle-192k", "corpus-1536-common-key-192k-s192.json",
     "70b2bea18eb5968c09efc25c2f2c369c79f38eabf048b8ff1d90331c8c9ef78a", 192_000),
    ("256k", "common-word-needle-256k", "corpus-2048-common-key-256k-s256.json",
     "79db17817f139b6e81c0382db3cc670cca2dd03bd72d724d281d81d8290a3aa3", 256_000),
    ("384k", "common-word-needle-384k", "corpus-3072-common-key-384k-s384.json",
     "0aa8a595c822b35162d22cfb1386df137d608aa85aa518480b5b79108b0b3b4a", 384_000),
]
for _label, _name, _file, _sha, _target in LENGTH_LADDER:
    _n = _target * LENGTH_NEEDLES_PER_128K // 128_000
    NAMED_TESTS[_name] = {
        "corpus": _file,
        "sha256": _sha,
        "target_prompt_tokens": _target,
        "expected_needles": _n,
        "length_label": _label.upper(),
        "reports": ["recall", "absent", "fabricated", "duplicates", "position_deciles"],
    }
LENGTH_TEST_NAMES = [x[1] for x in LENGTH_LADDER]

# ---------------------------------------------------------------------------
# QUICK NEEDLE TESTS (owner directives 2026-12-28, 8K/16K added for tiny
# models 2026-12-30): quick short-context sanity checks derived by EXCERPTING
# the longest ladder corpus (384K, 3072 needles). Density is the same (1024
# needles per 128K prompt tokens), so a prefix with exactly 64 / 128 / 256 /
# 512 planted needles is the ~8K / ~16K / ~32K / ~64K version. Context length
# need not be exact; the planted needle count is exact. Offsets (text-file byte
# offset vs needle count) live in corpora/reference/*.excerpt-index.json and
# are generated by build_excerpt_index.py. These are registered named tests
# but NOT part of LENGTH_LADDER and are NOT run by the ladder runner.
# ---------------------------------------------------------------------------
QUICK_EXCERPT_TESTS = [
    ("8k", "quick-needle-8k", 64, 8_000),
    ("16k", "quick-needle-16k", 128, 16_000),
    ("32k", "quick-needle-32k", 256, 32_000),
    ("64k", "quick-needle-64k", 512, 64_000),
]
QUICK_SUBSET_CORPORA = {
    "quick-needle-8k": ("corpus-64-common-key-8k-s384.json",
                        "39292f38ca38229ef663f4d1879ac365c459d3ede2da1f13a8fff4487c5ce5d2"),
    "quick-needle-16k": ("corpus-128-common-key-16k-s384.json",
                         "4493c71e622a0699fb18ad9f24caf385c14080be20988366ab4897407a07da1d"),
    "quick-needle-32k": ("corpus-256-common-key-32k-s384.json",
                         "3a9629fe31e5b61edf508063c12b9ad266ebf9275f43069432b3adaa4644cd0b"),
    "quick-needle-64k": ("corpus-512-common-key-64k-s384.json",
                         "834ce944b0c21fd72c00c1abbb34d12cb6c845eca31dac0c56728ed5bee5f1b0"),
}
for _label, _name, _excerpt_needles, _approx_tokens in QUICK_EXCERPT_TESTS:
    _subset = QUICK_SUBSET_CORPORA[_name]
    NAMED_TESTS[_name] = {
        "corpus": "corpus-3072-common-key-384k-s384.json",
        "sha256": "0aa8a595c822b35162d22cfb1386df137d608aa85aa518480b5b79108b0b3b4a",
        "subset_corpus": _subset[0],
        "subset_sha256": _subset[1],
        "excerpt_needles": _excerpt_needles,
        "excerpt_index": "reference/common-word-needle-384k.excerpt-index.json",
        "excerpt_reference": "reference/common-word-needle-384k.haystack.txt",
        "approx_prompt_tokens": _approx_tokens,
        "expected_needles": _excerpt_needles,
        "quick_label": _label.upper(),
        "reports": ["recall", "absent", "fabricated", "duplicates", "position_deciles"],
    }
QUICK_TEST_NAMES = [x[1] for x in QUICK_EXCERPT_TESTS]

TARGET_PROMPT_TOL_FRAC = 0.005   # calibration must land within 0.5% of target

TOKEN_ACCOUNTING_TOL = 0.20   # |parsed - usage.completion_tokens| / completion

# ---------------------------------------------------------------------------
# PRE-FLIGHT INSTRUMENT GUARDS (owner rules, encoded 2026-12-18)
# The live codeword battery produced three empty-content arms because the
# prompt was built at 369,385 tokens (the verified arms for this corpus build
# prompt_tokens=264,687) with only 81,920 tokens of answer budget left at a
# served context of 524,288 -- thinking consumed the WHOLE budget in every
# arm (reasoning 192k-228k chars, finish=length, zero content). That is an
# INSTRUMENT failure: the run must abort with a named verdict BEFORE any send,
# never quietly measure a different prompt than every prior arm and then
# self-answer FAIL three times.
#   * PROBE_MIN_ANSWER_TOKENS: generic floor -- with thinking on, an arm needs
#     at least this much completion room or its answer does not exist.
#   * CALIBRATION_PINS: per named test, the prompt_tokens the verified arms
#     reproduce and the completion budget they used. Drift beyond tol_frac (or
#     a budget meaningfully below the known-good one) aborts with a named
#     PRECHECK_* verdict; --allow-calibration-drift is the explicit diagnostic
#     escape (never for qualification) and does NOT bypass the generic floors.
PROBE_MIN_ANSWER_TOKENS = 32_768
CALIBRATION_PINS = {
    "codeword-needle-retrieval": {
        "prompt_tokens": 264_687,        # reproduced by every verified arm
        "tol_frac": 0.01,                # >1% drift => abort, do not measure
        "min_completion_budget": 258_607,  # known-good budget at prompt 264,687
    },
}
# Prompt-length targets are calibrated per live tokenizer, so a named length
# test needs pinned prompt tokens (1% window) and a density-scaled thinking
# budget: per-line-allow 128 -> n * 128 tokens (1024 needles at 128K = 131,072;
# 1536 at 192K = 196,608; 2048 at 256K = 262,144; 3072 at 384K = 393,216).
for _label, _name, _file, _sha, _target in LENGTH_LADDER:
    _n = _target * LENGTH_NEEDLES_PER_128K // 128_000
    CALIBRATION_PINS[_name] = {
        "prompt_tokens": _target,
        "tol_frac": 0.01,
        "min_completion_budget": _n * 128,
    }

def completion_budget(n_needles, per_line_allow, prompt_tokens, ctx,
                      out_margin=1024, max_tokens=0,
                      floor=PROBE_MIN_ANSWER_TOKENS):
    """Reserve answer budget: max(n * per-line-allow, thinking floor), ctx-capped.

    The floor keeps very short quick tests (8K/16K: 64/128 needles) from being
    refused by preflight_guard's generic thinking-budget floor.
    """
    room = int(ctx - prompt_tokens - out_margin)
    budget = min(max(n_needles * per_line_allow, floor), room)
    if max_tokens > 0:
        budget = min(max_tokens, budget)
    return budget, room


def preflight_guard(test_name, prompt_tokens, budget, ctx, out_margin=1024,
                    min_answer_tokens=PROBE_MIN_ANSWER_TOKENS,
                    pins=CALIBRATION_PINS, enforce_calibration=True):
    """Decide BEFORE any send whether this arm can measure anything.

    Pure function (fixture-testable). Returns
    {ok, verdict, reason, prompt_tokens, budget, ctx, ...}. Named verdicts:
      PRECHECK_CALIBRATION_DRIFT -- pinned named test measured a prompt >1%
        off the prompt_tokens every verified arm reproduced.
      PRECHECK_BUDGET_FLOOR      -- completion budget cannot hold a thinking
        answer (pinned known-good budget, or the generic 32768 floor).
      PRECHECK_CTX_FIT           -- prompt + budget exceeds the served context.
    Generic floors fire for EVERY run (ad-hoc corpora included); the pinned
    checks fire only for registered named tests and are skippable solely via
    enforce_calibration=False (the --allow-calibration-drift diagnostic).
    """
    checks = {"test": test_name, "prompt_tokens": prompt_tokens, "budget": budget,
              "ctx": ctx, "out_margin": out_margin, "pin": None}
    pin = pins.get(test_name) if test_name else None
    if pin and enforce_calibration:
        target = pin["prompt_tokens"]
        drift = abs(prompt_tokens - target) / target
        checks["pin"] = {"prompt_tokens_target": target, "tol_frac": pin["tol_frac"],
                         "min_completion_budget": pin["min_completion_budget"],
                         "drift_frac": round(drift, 6)}
        if drift > pin["tol_frac"]:
            return dict(checks, ok=False, verdict="PRECHECK_CALIBRATION_DRIFT",
                        reason=(f"prompt_tokens={prompt_tokens} is {drift:.1%} from the "
                                f"pinned {target} (tolerance {pin['tol_frac']:.0%}). The "
                                f"verified arms for this corpus reproduce prompt_tokens="
                                f"{target}; measuring a prompt more than {pin['tol_frac']:.0%} "
                                f"away means measuring a DIFFERENT prompt than every prior "
                                f"arm -- not comparable. Fix --body-chars / corpus "
                                f"provenance and re-run, or pass --allow-calibration-drift "
                                f"for an explicitly diagnostic run (never for "
                                f"qualification)."))
        min_ok_budget = pin["min_completion_budget"] * (1.0 - pin["tol_frac"])
        if budget < min_ok_budget:
            return dict(checks, ok=False, verdict="PRECHECK_BUDGET_FLOOR",
                        reason=(f"completion budget {budget} < the pinned known-good "
                                f"{pin['min_completion_budget']} (within {pin['tol_frac']:.0%}: "
                                f"{min_ok_budget:.0f}) for prompt {target}. A thinking model "
                                f"spends the whole answer budget on reasoning and returns "
                                f"empty content (observed live 2026-12-17: reasoning "
                                f"192k-228k chars, finish=length, zero content in all 3 "
                                f"arms). Raise --per-line-allow so the arm gets the "
                                f"known-good room."))
    # generic floors: always enforced, no flag bypasses them
    if prompt_tokens + budget > ctx:
        return dict(checks, ok=False, verdict="PRECHECK_CTX_FIT",
                    reason=(f"prompt_tokens={prompt_tokens} + completion budget {budget} "
                            f"= {prompt_tokens + budget} exceeds the served context {ctx}; "
                            f"never answer from a truncated prompt. Lower --body-chars."))
    if budget < min_answer_tokens:
        return dict(checks, ok=False, verdict="PRECHECK_BUDGET_FLOOR",
                    reason=(f"completion budget {budget} < {min_answer_tokens}: with thinking "
                            f"on, an arm has no room to finish a reasoning pass AND emit "
                            f"content (standing owner rule: >= {min_answer_tokens} tokens). "
                            f"Raise --per-line-allow or lower --body-chars."))
    return dict(checks, ok=True, verdict="PRECHECK_OK", reason="all pre-flight gates passed")


def corpus_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def verify_corpus_sha(path, expected):
    """Gate the corpus bytes BEFORE running: a mismatch is fatal, not a warning."""
    got = corpus_sha256(path)
    if got != expected:
        raise SystemExit(
            f"FATAL: corpus sha256 mismatch for {path}\n"
            f"  expected {expected}\n  got      {got}\n"
            f"  The vendored corpus must not be edited; re-vendor or update the "
            f"registry in test_needles_v2.NAMED_TESTS with a deliberate decision.")
    return got


def resolve_named_test(name):
    t = NAMED_TESTS.get(name)
    if t is None:
        raise SystemExit(f"FATAL: unknown test {name!r}; registered: "
                         f"{', '.join(sorted(NAMED_TESTS))}")
    path = os.path.join(CORPORA_DIR, t["corpus"])
    if not os.path.exists(path):
        raise SystemExit(f"FATAL: vendored corpus missing: {path} "
                         f"(git clone incomplete or corpora/ deleted)")
    return path, t["sha256"], t


def load_excerpt_reference(meta):
    """Load the saved longest-corpus excerpt record and return the exact-needle
    prefix for a quick excerpt test. Offsets are byte offsets into the saved
    reference haystack text; no rebuild or tokenizer calibration is needed.
    Returns (prefix_text, word_set, target_info, index_dict)."""
    count = int(meta["excerpt_needles"])
    idx_path = os.path.join(CORPORA_DIR, meta["excerpt_index"])
    ref_path = os.path.join(CORPORA_DIR, meta["excerpt_reference"])
    if not os.path.exists(idx_path) or not os.path.exists(ref_path):
        raise SystemExit(f"FATAL: excerpt reference missing: {idx_path} / {ref_path}")
    with open(idx_path, encoding="utf-8") as f:
        idx = json.load(f)
    with open(ref_path, "rb") as f:
        ref_bytes = f.read()
    ref_sha = hashlib.sha256(ref_bytes).hexdigest()
    if idx.get("source_sha256") != meta["sha256"]:
        raise SystemExit("FATAL: excerpt index source_sha256 does not match registered corpus sha")
    if idx.get("reference_sha256") != ref_sha:
        raise SystemExit(f"FATAL: excerpt reference sha256 mismatch: "
                         f"index {idx.get('reference_sha256')} != file {ref_sha}")
    entries = idx.get("entries") or []
    if count < 1 or count > len(entries):
        raise SystemExit(f"FATAL: excerpt needle count {count} outside 1..{len(entries)}")
    end = entries[count - 1]["prefix_end_byte"]
    present = sum(1 for e in entries if e["line_start_byte"] < end)
    if present != count:
        raise SystemExit(f"FATAL: excerpt prefix has {present} needles, expected {count}")
    if count < len(entries) and entries[count]["line_start_byte"] < end:
        raise SystemExit(f"FATAL: excerpt prefix swallowed needle {count + 1}")
    prefix = ref_bytes[:end].decode("utf-8")
    target_info = {"needle_count": count, "prefix_end_byte": end,
                   "prefix_chars": len(prefix),
                   "approx_prompt_tokens": meta.get("approx_prompt_tokens")}
    for t in (idx.get("excerpt_targets") or {}).values():
        if t.get("needle_count") == count:
            target_info = t
            break
    words = {e["word"] for e in entries[:count]}
    return prefix, words, target_info, idx


def check_needle_uniqueness(needles, prompt):
    """Back-compat wrapper: delegates to needle_guard.guard (the deterministic
    needle guard: unique list, exact retrieval of every needle from the prompt,
    and exactly-once whole-token occurrence of every key in the prompt)."""
    import needle_guard
    return needle_guard.guard(needles, prompt)


def check_token_accounting(parsed_tokens, completion_tokens, tol=TOKEN_ACCOUNTING_TOL):
    """Grader-blind-spot gate. A grader that read only 'content' once reported
    10,555 tokens while the request consumed 98,223: the text the grade was
    based on could not account for what the engine said it generated. If the
    tokenized assistant text (content + reasoning_content) diverges from
    usage.completion_tokens by MORE THAN tol, the measurement is void — the
    grader is blind to something, or usage is lying. Fail loudly.

    NOTE: this gate ACCOUNTS FOR GENERATION VOLUME (both streams) and is not a
    grading path. Grading itself is content-only; see the module docstring."""
    if not completion_tokens or completion_tokens <= 0:
        return {"ok": True, "status": "skipped-no-usage", "parsed_tokens": parsed_tokens,
                "completion_tokens": completion_tokens, "divergence": None,
                "tolerance": tol}
    divergence = abs(parsed_tokens - completion_tokens) / completion_tokens
    return {"ok": divergence <= tol, "status": "ok" if divergence <= tol else "mismatch",
            "parsed_tokens": parsed_tokens, "completion_tokens": completion_tokens,
            "divergence": round(divergence, 4), "tolerance": tol}


def token_length_bins(needles, grade_result, width=8, lo=5, hi=64):
    """Miss rate per engine-token-length bin (codeword corpus stratifies over
    `tokens`). miss = absent + wrong-value. Empty bins report miss_rate=None
    (unknown), never 0.0 — 0 and None are different claims."""
    missed = set(grade_result["absent"]) | set(grade_result["wrong_value"])
    bins = []
    start = lo
    while start <= hi:
        end = min(start + width - 1, hi)
        bins.append({"lo": start, "hi": end, "expected": 0, "missed": 0})
        start = end + 1
    outside = {"lo": None, "hi": None, "expected": 0, "missed": 0}
    for x in needles:
        t = x.get("tokens")
        row = None
        if t is not None and lo <= t <= hi:
            row = bins[(t - lo) // width]
        if row is None:
            row = outside
        row["expected"] += 1
        if x["word"] in missed:
            row["missed"] += 1
    out = []
    for r in bins + ([outside] if outside["expected"] else []):
        out.append({"lo": r["lo"], "hi": r["hi"],
                    "label": "out-of-range" if r["lo"] is None else f"{r['lo']}-{r['hi']}",
                    "expected": r["expected"], "missed": r["missed"],
                    "miss_rate": (round(r["missed"] / r["expected"], 4)
                                  if r["expected"] else None)})
    return out


def position_decile_table(needles, grade_result):
    """Miss rate per document-position decile WITH denominators (the legacy
    failures_by_decile only counted misses — 5 misses in a 200-needle decile
    and 5 in a 2-needle decile are different defects)."""
    missed = set(grade_result["absent"]) | set(grade_result["wrong_value"])
    rows = [{"decile": d, "range": f"{d / 10:.1f}-{(d + 1) / 10:.1f}",
             "expected": 0, "missed": 0} for d in range(10)]
    for x in needles:
        d = min(9, max(0, int(float(x["pos"]) * 10)))
        rows[d]["expected"] += 1
        if x["word"] in missed:
            rows[d]["missed"] += 1
    for r in rows:
        r["miss_rate"] = (round(r["missed"] / r["expected"], 4)
                          if r["expected"] else None)
    return rows


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Legacy contract: '<word>: <digits>' matched anywhere in the content stream.
ANSWER_RE = re.compile(r"(?<![-\w])([A-Za-z][A-Za-z0-9-]*):\s*(\d{5})")

ASK_TEMPLATE = (
    "Below is a long story archive. Some entries state: The secret codeword for <word> is the number "
    "<number>. Report EVERY such entry exactly once, each on its own line, in the form "
    "<word>: <number>. Produce {n} lines. Do not omit entries, do not invent entries, do not "
    "reorder words, and add no commentary."
)


def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if "needles" not in d or not d["needles"]:
        raise SystemExit(f"FATAL: {path} has no needles")
    for k in ("word", "value", "pos"):
        if k not in d["needles"][0]:
            raise SystemExit(f"FATAL: corpus {path} missing field {k!r}")
    return d


def _fill_story_text(story_paras, budget):
    """Return exactly `budget` chars of story prose (cycling paragraphs)."""
    if not story_paras or budget <= 0:
        return ""
    parts, chars, pi, nparas = [], 0, 0, len(story_paras)
    guard = 0
    while chars < budget and guard < 2_000_000:
        guard += 1
        p = story_paras[pi % nparas]
        pi += 1
        sep = 2 if parts else 0
        avail = budget - chars - sep
        if avail <= 0:
            break
        if len(p) <= avail:
            parts.append(p)
            chars += sep + len(p)
        else:
            parts.append(p[:avail])
            chars += sep + avail
            break
    return "\n\n".join(parts)


def build_haystack(needles, story_paras, body_chars):
    """Plant needles UNIFORMLY across the context.

    The haystack is cut into n equal character chunks of the story text; needle i
    (ordered by corpus pos) is planted at the start of chunk i. Every needle gap
    is therefore one chunk plus one needle line, independent of story paragraph
    length. Receipt `uniform` proves max gap <= 2x the expected 1/n gap.
    """
    n = len(needles)
    lines = [needle_line(x) for x in needles]
    if n == 0:
        story = _fill_story_text(story_paras, max(1000, body_chars))
        return story, {"first": 0.0, "last": 0.0, "gap_mean": 0.0, "gap_max": 0.0,
                       "gap_min": 0.0, "hay_chars": len(story), "uniform": False}
    ordered = sorted(range(n), key=lambda i: needles[i]["pos"])
    nl_total = sum(len(lines[i]) for i in ordered)
    # 2n segments joined by "\n\n": 2n-1 separators, each 2 chars.
    story_budget = max(1000, body_chars - nl_total - 2 * (2 * n - 1))
    story_text = _fill_story_text(story_paras, story_budget)
    L = len(story_text)
    parts = []
    for k, i in enumerate(ordered):
        parts.append(lines[i])
        a = k * L // n
        b = (k + 1) * L // n
        parts.append(story_text[a:b])
    hay = "\n\n".join(parts)

    nlset = set(lines)
    pos, run = [], 0
    for seg in parts:
        if seg in nlset:
            pos.append(run / max(1, len(hay)))
        run += len(seg) + 2
    gaps = [b - a for a, b in zip(pos, pos[1:])] if len(pos) >= 2 else [0.0]
    expected = 1.0 / len(pos) if pos else 0.0
    receipt = {
        "first": pos[0] if pos else 0.0,
        "last": pos[-1] if pos else 0.0,
        "gap_mean": sum(gaps) / len(gaps) if gaps else 0.0,
        "gap_max": max(gaps) if gaps else 0.0,
        "gap_min": min(gaps) if gaps else 0.0,
        "hay_chars": len(hay),
        "uniform": bool(pos) and max(gaps) <= 2.0 * expected,
    }
    return hay, receipt


def count_tokens(base_url, model, text, timeout=120.0, api_key=None):
    """Exact prompt-token count from the engine's /v1/tokenize.

    Used instead of a chars/5 estimate so the new arm is sized like the legacy arms (which measured
    prompt=491,946) rather than approximately like them.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    # QC_TOKENIZE_URL (2026-12-19): engines that serve /tokenize at the ROOT
    # (FLARE: /tokenize, no /v1) and clients whose gateway does not proxy the
    # route at all — point the oracle directly at the engine. Token counts
    # still come from the served engine's own tokenizer (pin fidelity intact);
    # chat/completion traffic continues to ride the gateway base_url.
    url = os.environ.get("QC_TOKENIZE_URL",
                         base_url.rstrip("/") + "/tokenize")
    tok_model = model
    if os.environ.get("QC_TOKENIZE_URL") and "/" in model:
        # gateway 'provider/model' naming is meaningless to the bare engine —
        # the engine matches its served model name only.
        tok_model = model.split("/", 1)[1]
    req = urllib.request.Request(
        url,
        data=json.dumps({"model": tok_model, "prompt": text}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())["count"]


def grade(answer_text, needles):
    """Strict grade of ONE text stream -- the caller MUST pass the assistant
    CONTENT only (owner contract 2026-12-18, matching the verified-good
    grader at HEAD test_needles_v2.py:448/:508). Never concatenate reasoning
    into this argument: words answered only in reasoning_content are NOT
    answers the model gave, and crediting them manufactures recall."""
    exp = {x["word"]: str(x["value"]) for x in needles}
    meta = {x["word"]: x for x in needles}
    seen = {}
    dups = 0
    for m in ANSWER_RE.finditer(answer_text):
        w, v = m.group(1), m.group(2)
        if w in seen:
            dups += 1
        else:
            seen[w] = v
    absent = sorted(w for w in exp if w not in seen)
    wrong = sorted(w for w in exp if w in seen and seen[w] != exp[w])
    fabricated = sorted(w for w in seen if w not in exp)

    def by_class(words):
        c = collections.Counter()
        for w in words:
            x = meta.get(w)
            if x is None:
                c["fabricated"] += 1
            else:
                c[x["kind"]] += 1
                if x.get("group") is not None:
                    c["in_interference_group"] += 1
        return dict(c)

    deciles = collections.Counter()
    for w in absent + wrong:
        x = meta.get(w)
        if x is not None:
            deciles[int(float(x["pos"]) * 10)] += 1
    return {
        "n_expected": len(exp),
        "n_parsed": len(seen),
        "parsed": seen,
        "strict_recall": len(exp) - len(absent) - len(wrong),
        "absent": absent,
        "wrong_value": wrong,
        "fabricated": fabricated,
        "duplicates": dups,
        "failures_by_class": by_class(absent + wrong),
        "failures_by_decile": {str(k): v for k, v in sorted(deciles.items())},
        "verdict": "PASS" if not absent and not wrong and not fabricated and dups == 0 else "FAIL",
    }


def parse_correct_words(text, needles):
    """Set of needle words CORRECTLY answered (<word>: <value>) in one text stream."""
    exp = {x["word"]: str(x["value"]) for x in needles}
    seen = {}
    for m in ANSWER_RE.finditer(text or ""):
        w, v = m.group(1), m.group(2)
        if w not in seen:
            seen[w] = v
    return {w for w, v in seen.items() if exp.get(w) == v}


def answer_omission_diagnostic(content, reasoning, needles):
    """Diagnostics ONLY: where did correct answers actually appear?

    If the answer text omits words that the reasoning answered, that is an
    ANSWER OMISSION: the retrieval worked but the report dropped it. It is
    persisted (found_in / answer_omission / recall_union) so the omission is
    visible instead of hidden -- and it must never feed the recall denominator
    or the verdict (the client cross-checks grade(content).strict_recall
    against recall_content_only and aborts on disagreement)."""
    cc = parse_correct_words(content, needles)
    rc = parse_correct_words(reasoning, needles)
    union = cc | rc
    n = len(needles)
    return {
        "grading_stream": "content-only",
        "found_in": {"both": len(cc & rc), "content_only": len(cc - rc),
                     "reasoning_only": len(rc - cc), "neither": n - len(union)},
        "recall_content_only": len(cc),
        "recall_union": len(union),
        "answer_omission_count": len(union - cc),
        "answer_omission": sorted(union - cc),
    }


def persist_text(base, ans, reason, raw_doc):
    """Persist the RAW assistant text BEFORE any early exit (N1-N5 rule):
    content, reasoning and the raw response are kept even when a later check
    refuses to score, so the postmortem never has to guess what the engine
    actually said. The reasoning file is written even when empty so 'absent'
    and 'empty' stay distinguishable."""
    with open(base + ".answer.txt", "w", encoding="utf-8") as f:
        f.write(ans)
    with open(base + ".reasoning.txt", "w", encoding="utf-8") as f:
        f.write(reason)
    with open(base + ".raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_doc, f, ensure_ascii=False)


def run_arm(args, prompt, needles, budget, base, arm_i, n_arms):
    """One timed, idle-gated arm. Returns (exit_code, record) where record has
    'grade' and 'timing' when the arm reached grading."""
    messages = [{"role": "user", "content": prompt}]
    tag = f"arm {arm_i}" if n_arms > 1 else "arm"

    # ---- idle-lane gate (owner rule: a concurrent measurement is worthless)
    running_before, idle_state = None, "skipped"
    if not args.no_idle_gate:
        gate = wait_lane_idle(args.base_url, args.api_key,
                              timeout=args.idle_timeout, poll_s=args.idle_poll)
        running_before, idle_state = gate["running"], gate["state"]
        if gate["state"] == "timeout":
            print(f"LANE_BUSY_TIMEOUT {tag}: tensorfold:num_requests_running={gate['running']:g} "
                  f"persisted {gate['waited_s']}s over {gate['polls']} polls; refusing to measure "
                  f"a non-idle lane (waiting, never killing anything)", flush=True)
            return 7, {"arm": arm_i, "fatal": "lane_busy_timeout"}
        if gate["state"] == "unknown":
            print(f"WARN: /metrics or tensorfold:num_requests_running unavailable -- lane idle "
                  f"UNKNOWN; timings will not be provable idle", flush=True)

    payload = build_chat_payload(args.model, messages, temperature=args.temperature,
                                 max_tokens=budget, seed=args.seed,
                                 stream=not args.no_stream)
    apply_think_fields(payload, args.thinking, getattr(args, "reasoning_effort", None))

    st = None
    if not args.no_stream:
        # Streaming is how the timing is taken: ttft must come from the wire,
        # not be faked as round-trip time (qc_stream is the proven style).
        try:
            st = stream_chat(args.base_url, args.api_key, args.model, None,
                             payload=payload, timeout=args.timeout,
                             idle_stall_s=args.idle_stall_s)
        except StreamStall as e:
            p = e.partial
            persist_text(base, p.get("content", ""), p.get("reasoning", ""),
                         {"object": "chat.completion.partial-from-SSE",
                          "error": "stream_stall", "usage": p.get("usage"),
                          "finish_reason": p.get("finish"), "telemetry": p})
            print(f"STREAM_STALL {tag}: {e} -- partial text persisted to {base}.* "
                  f"(n_chunks={p.get('n_chunks')}); refusing to score a cut stream", flush=True)
            return 8, {"arm": arm_i, "fatal": "stream_stall", "detail": str(e)[:200]}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            detail = ""
            reader = getattr(e, "read", None)
            if callable(reader):
                try:
                    detail = reader().decode()[:600]
                except Exception:
                    detail = ""
            print(f"REQUEST_FAILED {tag}: {type(e).__name__}: {e} {detail}", flush=True)
            return 3, {"arm": arm_i, "fatal": "request_failed", "detail": str(e)[:200]}
        ans = st["content"]
        reason = st["reasoning"]
        usage = st["usage"] or {}
        finish = st["finish"]
        el = st["total_s"]
        raw_doc = {"object": "chat.completion(assembled-from-SSE)",
                   "choices": [{"message": {"content": ans, "reasoning_content": reason},
                                "finish_reason": finish}],
                   "usage": usage,
                   "stream_telemetry": {k: st[k] for k in
                                        ("ttft_s", "total_s", "decode_s", "pp_tps",
                                         "tg_tps", "n_chunks")}}
    else:
        # Legacy non-streaming path kept alive behind --no-stream: no ttft is
        # observable, so pp/tg are null (never faked from round-trip time).
        headers = {"Content-Type": "application/json"}
        if args.api_key:
            headers["Authorization"] = "Bearer " + args.api_key
        req = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(), headers=headers)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                body = json.loads(r.read().decode())
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            detail = ""
            reader = getattr(e, "read", None)
            if callable(reader):
                try:
                    detail = reader().decode()[:600]
                except Exception:
                    detail = ""
            print(f"REQUEST_FAILED {tag}: {type(e).__name__}: {e} {detail}", flush=True)
            return 3, {"arm": arm_i, "fatal": "request_failed", "detail": str(e)[:200]}
        el = time.time() - t0
        choice = body["choices"][0]
        msg = choice.get("message", {}) or {}
        ans = msg.get("content") or ""
        # Read BOTH reasoning keys (qc_common.chat reads both): a stack that folds
        # CoT into 'reasoning' must not become invisible to the accounting guard or
        # the persisted artifacts -- that invisibility IS the grader blind spot.
        reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = body.get("usage", {}) or {}
        finish = choice.get("finish_reason")
        raw_doc = body

    running_after = lane_running_requests(args.base_url, args.api_key) \
        if not args.no_idle_gate else None

    persist_text(base, ans, reason, raw_doc)
    if not ans.strip():
        print(f"EMPTY_CONTENT {tag}: finish={finish} reasoning_chars={len(reason)} "
              f"elapsed={el:.0f}s -- raise --max-tokens", flush=True)
        return 4, {"arm": arm_i, "fatal": "empty_content"}
    truncated = finish == "length"
    if truncated:
        print(f"PARTIAL_TRUNCATED {tag}: completion hit max_tokens={budget} "
              f"(completion_tokens={usage.get('completion_tokens')}, "
              f"reasoning_chars={len(reason)}); grading observed content "
              f"(partial unique-hit recall, verdict FAIL if incomplete)", flush=True)

    # ---- token accounting (generation VOLUME across both streams; NOT grading)
    try:
        content_tokens = count_tokens(args.base_url, args.model, ans, api_key=args.api_key,
                                      timeout=min(args.timeout, 120.0)) if ans else 0
        reason_tokens = (count_tokens(args.base_url, args.model, reason, api_key=args.api_key,
                                      timeout=min(args.timeout, 120.0)) if reason else 0)
        parsed_tokens = content_tokens + reason_tokens
        tok_method = "tokenize"
        rsrc = "tokenize(content)+tokenize(reasoning)"
    except Exception as e:
        # /tokenize unavailable (some gateways drop it): coarse estimate, marked as such.
        content_tokens, reason_tokens = len(ans) // 4, len(reason) // 4
        parsed_tokens = content_tokens + reason_tokens
        tok_method = f"chars/4-fallback({type(e).__name__})"
        rsrc = tok_method
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning_tokens is None and st is not None:
        reasoning_tokens = st.get("reasoning_tokens")
    if reasoning_tokens is None:
        reasoning_tokens, rsrc = reason_tokens, f"{rsrc}; reasoning estimate"
    acc = check_token_accounting(parsed_tokens, usage.get("completion_tokens"))
    acc["method"] = tok_method
    if not acc["ok"]:
        print(f"TOKEN_ACCOUNTING_MISMATCH {tag}: tokenized assistant text = {acc['parsed_tokens']} "
              f"tokens ({tok_method}) but usage.completion_tokens = {acc['completion_tokens']} "
              f"-- divergence {acc['divergence']:.1%} > {acc['tolerance']:.0%}. The grader "
              f"cannot account for what the engine says it generated (same blind spot as the "
              f"10,555-vs-98,223 arm). Raw text was persisted to {base}.answer.txt / "
              f".reasoning.txt / .raw.json BEFORE this failure; refusing to score.", flush=True)
        return 6, {"arm": arm_i, "fatal": "token_accounting", "accounting": acc}

    # ---- GRADE: content stream ONLY (owner contract). reasoning is a
    # diagnostic parsed independently; the cross-check below is the loud guard
    # against any future merge of the two streams into the verdict.
    g = grade(ans, needles)
    diag = answer_omission_diagnostic(ans, reason, needles)
    if g["strict_recall"] != diag["recall_content_only"]:
        print(f"GRADER_STREAM_MISMATCH {tag}: grade() scored {g['strict_recall']} but the "
              f"independent content-only parse says {diag['recall_content_only']}. "
              f"Something merged the streams. Refusing to score.", flush=True)
        return 9, {"arm": arm_i, "fatal": "grader_stream_mismatch"}

    timing = build_timing(st, usage, el, running_before, running_after,
                          reasoning_tokens, rsrc)
    g.update({
        "elapsed_s": round(el, 1),
        "finish_reason": finish,
        "usage": usage,
        "temperature": args.temperature,
        "thinking": args.thinking,
        "idle_gate": idle_state,
        "test": args.test,
        "corpus": os.path.basename(args.corpus_path),
        "corpus_sha256": args.corpus_sha,
        "answer_sha256": sha256_text(ans),
        "reasoning_sha256": sha256_text(reason),
        "artifacts": {"content": base + ".answer.txt", "reasoning": base + ".reasoning.txt",
                      "raw": base + ".raw.json", "grade": base + ".grade.json"},
        "token_accounting": acc,
        "haystack": args.haystack_receipt,
        "out_tokens_approx": len(ans) // 4,
        "timing": timing,
    })
    if truncated:
        g["truncated"] = True
        g["partial"] = True
    g.update(diag)
    if any("tokens" in x for x in needles):
        g["token_length_bins"] = token_length_bins(needles, g)
    g["position_deciles"] = position_decile_table(needles, g)
    with open(base + ".grade.json", "w", encoding="utf-8") as f:
        json.dump(g, f, indent=2)

    n = g["n_expected"]
    print(f"strict_recall={g['strict_recall']}/{n} parsed={g['n_parsed']} "
          f"absent={len(g['absent'])} wrong_value={len(g['wrong_value'])} "
          f"fabricated={len(g['fabricated'])} dups={g['duplicates']} "
          f"finish={g['finish_reason']} elapsed={g['elapsed_s']}s "
          f"prompt_tokens={usage.get('prompt_tokens')} completion_tokens={usage.get('completion_tokens')} "
          f"token_accounting={acc['status']}", flush=True)
    print(f"recall_content_only={diag['recall_content_only']}/{n} "
          f"({diag['recall_content_only'] / n:.3f})  [VERDICT BASIS]   "
          f"recall_union={diag['recall_union']}/{n} ({diag['recall_union'] / n:.3f}) "
          f"[diagnostic ONLY]  found_in={diag['found_in']} "
          f"answer_omission={diag['answer_omission_count']}", flush=True)
    print(timing_line(f"{tag.upper()}", timing), flush=True)
    print(f"failures_by_class={g['failures_by_class']}", flush=True)
    print(f"failures_by_decile={g['failures_by_decile']}", flush=True)
    if "token_length_bins" in g:
        print("token-length-bin miss table (engine tokens per needle):", flush=True)
        for b in g["token_length_bins"]:
            rate = "n/a " if b["miss_rate"] is None else f"{b['miss_rate']:.1%}"
            print(f"  tokens {b['label']:>12}  expected={b['expected']:<5} "
                  f"missed={b['missed']:<4} miss_rate={rate}", flush=True)
    print("per-position decile table (miss rate with denominators):", flush=True)
    for r in g["position_deciles"]:
        rate = "n/a " if r["miss_rate"] is None else f"{r['miss_rate']:.1%}"
        print(f"  decile {r['decile']} [{r['range']}] expected={r['expected']:<5} "
              f"missed={r['missed']:<4} miss_rate={rate}", flush=True)
    if g["absent"]:
        print("absent sample:", g["absent"][:12], flush=True)
    if g["wrong_value"]:
        exp_map = {x["word"]: str(x["value"]) for x in needles}
        print("wrong_value sample:",
              [(w, f"expected={exp_map[w]}", f"got={g['parsed'].get(w)}") for w in g["wrong_value"][:6]],
              flush=True)
    if g["fabricated"]:
        print("fabricated sample:", g["fabricated"][:12], flush=True)
    print(f"VERDICT {g['verdict']}" + (" (PARTIAL/TRUNCATED)" if truncated else ""), flush=True)
    ret = 5 if truncated else (0 if g["verdict"] == "PASS" else 1)
    return ret, {"arm": arm_i, "grade": g, "timing": timing}


def jobs_summary(records, ctx):
    """The needle test's other three jobs, derived from the arm records (pure).

    long_context -- engine-measured prompt_tokens per arm against the served
                    ctx; accepted only when EVERY arm carries a timing block
                    with prompt_tokens > 0 (a failed/rejected arm can never read
                    as 'long context validated').
    speed        -- pp/tg numeric_summary across arms (the same rates the grade
                    records carry; spread matters on a shared lane).
    kv_cache     -- per-arm cached_tokens/prompt_tokens classification: warm
                    (>= 50% of the prompt cached) vs cold, with recall and
                    finish alongside so warm-replay behavior stays visible.
    """
    arms = []
    prompts, pps, tgs, recalls, verdicts, finishes = [], [], [], [], [], []
    warm = cold = 0
    for r in records:
        t = r.get("timing") or {}
        g = r.get("grade") or {}
        pt = t.get("prompt_tokens")
        ct = t.get("cached_tokens")
        if pt is None or pt <= 0:
            pt = None
        if pt is not None:
            prompts.append(pt)
            if t.get("pp_tps") is not None:
                pps.append(t["pp_tps"])
            if t.get("tg_tps") is not None:
                tgs.append(t["tg_tps"])
        frac = (ct / pt) if (pt and ct is not None) else None
        is_warm = bool(frac is not None and frac >= 0.5)
        if pt is not None:
            warm += 1 if is_warm else 0
            cold += 0 if is_warm else 1
        finishes.append(g.get("finish_reason"))
        recalls.append(g.get("strict_recall"))
        verdicts.append(g.get("verdict"))
        arms.append({"arm": r.get("arm"), "prompt_tokens": pt,
                     "cached_tokens": ct, "cached_fraction": frac,
                     "warm": is_warm,
                     "finish_reason": g.get("finish_reason"),
                     "recall": g.get("strict_recall"),
                     "verdict": g.get("verdict")})
    maxpt = max(prompts) if prompts else None
    accepted = bool(records) and len(prompts) == len(records) and maxpt is not None
    return {
        "needle_gate": {"arms_total": len(records),
                        "arms_passed": sum(1 for v in verdicts if v == "PASS"),
                        "recalls": recalls, "verdicts": verdicts},
        "long_context": {"ctx": ctx, "prompt_tokens": prompts,
                         "max_prompt_tokens": maxpt,
                         "pct_of_ctx": round(maxpt / ctx * 100.0, 1) if maxpt else None,
                         "accepted": accepted,
                         "finish_reasons": finishes},
        "speed": {"pp_tps": numeric_summary(pps), "tg_tps": numeric_summary(tgs)},
        "kv_cache": {"warm_arms": warm, "cold_arms": cold, "arms": arms},
    }


def apply_think_fields(payload, thinking, reasoning_effort=None):
    """Thinking mode + optional reasoning effort on the request body.

    thinking="off" -> payload["thinking"] = False (the engine's own off switch).
    reasoning_effort set -> forwarded verbatim; the harness does NOT pick a
    default: FLARE advertises xhigh/high/low/off, other engines differ, and a
    400 on an unsupported level is reported, never silently remapped.
    """
    if thinking == "off":
        payload["thinking"] = False
        # vLLM / HF chat templates (Ling, Qwen, DeepSeek) use
        # chat_template_kwargs.enable_thinking; FLARE uses top-level thinking.
        ctk = payload.get("chat_template_kwargs")
        if not isinstance(ctk, dict):
            ctk = {}
        ctk["enable_thinking"] = False
        payload["chat_template_kwargs"] = ctk
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


# ---- reasoning-effort sweep + concurrency stress (owner rulings 2026-12-28) ----
EFFORT_RANK = {"off": 0, "minimal": 1, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5}
EFFORT_FLOOR_RANK = 2            # medium: gate arms never run below medium
EFFORT_FLOOR_NAME = "medium"


def effort_rank(level):
    """Rank on the effort ladder; unknown engine-named levels count as >= medium."""
    return EFFORT_RANK.get((level or "").strip().lower(), EFFORT_FLOOR_RANK)


def parse_supported_efforts(text):
    """Extract the supported reasoning-effort set from an engine's 400 body.

    Handles FLARE: 'unexpected reasoning effort medium. supported efforts are
    xhigh, high, low and off.' and other engines: 'reasoning_effort must be
    ... or low, high, xhigh, or max' / 'must be one of ...'."""
    if not text:
        return None
    # JSON error bodies: parse the message field first, else the trailing JSON
    # keys (e.g. "param") contaminate the level list ("param" bogus level).
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            err = obj.get("error")
            msg = (err.get("message") if isinstance(err, dict) else None) or obj.get("message")
            if isinstance(msg, str) and msg:
                text = msg
    except Exception:
        pass
    m = re.search(r"supported (?:reasoning )?efforts? (?:are|is)\s+([^\n]+)", text, re.I)
    if not m:
        m = re.search(r"reasoning[_ ]effort[^.\n]*?(?:must be one of|must be|allowed[^:]*:)\s*([^\n]+)", text, re.I)
    if not m:
        m = re.search(r"reasoning[_ ]effort[^\n]*?one of\s+([^\n]+)", text, re.I)
    if not m:
        m = re.search(r"expected one of\s+([^\n]+)", text, re.I)
    if not m:
        return None
    # start at the first letter (skip '(' / quote wrapping) and cut at the
    # first char that cannot belong to a level list (JSON brace, null byte, ...)
    raw = m.group(1).strip()
    start = re.search(r"[A-Za-z]", raw)
    raw = raw[start.start():] if start else ""
    seg = re.split(r"[^A-Za-z0-9_,\s'\"]", raw)[0]
    parts = re.split(r"\s*(?:,|\band\b|\bor\b)\s*", seg)
    out = []
    for part in parts:
        tok = part.strip().strip("'\"`").lower()
        if tok and re.fullmatch(r"[a-z][a-z0-9_-]*", tok) and tok not in out:
            out.append(tok)
    return out or None


def find_effort_lists(obj):
    """Hunt a /v1/models JSON tree for any advertised list of effort levels."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "effort" in str(k).lower():
                if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                    found.append(v)
                elif isinstance(v, dict):
                    found.extend(find_effort_lists(v))
                elif isinstance(v, str):
                    found.append([v])
            else:
                found.extend(find_effort_lists(v))
    elif isinstance(obj, list):
        for it in obj:
            found.extend(find_effort_lists(it))
    return found


def discover_supported_efforts(base_url, api_key, model, timeout=120.0):
    """Capability-aware discovery: (levels, source); levels None if unknown.

    1) an advertised list with 'effort' in its key anywhere under /v1/models;
    2) a forced 400 (send reasoning_effort='__probe__') parsed for the engine's
       own supported-set message. Nothing is assumed per model family."""
    try:
        headers = {}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        url = openai_base(base_url) + "/models"
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            models = json.loads(r.read().decode())
        lists = find_effort_lists(models or {})
        if lists:
            return [x.lower() for x in lists[0]], "/v1/models"
    except Exception:
        pass
    hdr = {"Content-Type": "application/json"}
    if api_key:
        hdr["Authorization"] = "Bearer " + api_key
    last_err = None
    for probe in ("__probe__", "medium"):
        body = {"model": model, "messages": [{"role": "user", "content": "ok"}],
                "max_tokens": 16, "temperature": 1.0, "reasoning_effort": probe}
        req = urllib.request.Request(openai_base(base_url) + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                json.loads(r.read().decode())
            return None, f"unknown (engine accepted probe {probe!r} silently)"
        except urllib.error.HTTPError as e:
            text = ""
            try:
                text = e.read().decode("utf-8", "replace")
            except Exception:
                pass
            levels = parse_supported_efforts(text)
            if levels:
                return levels, "error-message"
            last_err = f"HTTP {e.code} without an effort list (probe {probe!r})"
        except Exception as e:
            last_err = f"probe {probe!r} failed: {e}"
    return None, last_err or "probe failed"


def effort_levels_filter(supported, include_subfloor=False):
    """Split supported levels into (to_run, skipped): floor = medium+ unless
    --include-subfloor (diagnostic only). Deterministic low->high order."""
    inc, skip = [], []
    for lv in supported:
        if include_subfloor or effort_rank(lv) >= EFFORT_FLOOR_RANK:
            inc.append(lv)
        else:
            skip.append(lv)
    inc.sort(key=effort_rank)
    skip.sort(key=effort_rank)
    return inc, skip


PRETEST_TOKENS_DEFAULT = 32000
PRETEST_LEVEL_ORDER = ["off", "low", "medium", "high", "xhigh", "max"]


def needle_line(x):
    """The exact planted line for one needle (same template as build_haystack)."""
    return f"The secret codeword for {x['word']} is the number {x['value']}."


def build_excerpt(needles, hay, est_full, tok, target_tokens=PRETEST_TOKENS_DEFAULT,
                  tol_frac=0.02, max_iter=8):
    """32K quick pretest document: the FIRST ~target_tokens of the main
    haystack (a literal excerpt of the main needle test), with the ask
    rendered for exactly the needles whose planted line lies fully inside the
    excerpt. `tok(text)` is the engine tokenizer count; `est_full` is the
    already-measured full-prompt token count (used as the first ratio).

    Returns (prompt, subset, prompt_tokens, receipt)."""
    full_chars = max(1, len(hay))
    cut = int(full_chars * target_tokens / max(1, est_full))
    lines = {needle_line(x): x for x in needles}
    receipt = {"target_tokens": target_tokens, "hay_chars": full_chars, "cut_chars": cut}
    prompt, subset, ptok = None, [], None
    for _ in range(max_iter):
        cut2 = hay.rfind("\n\n", 0, cut)
        if cut2 < 1000:
            cut2 = cut
        prefix = hay[:cut2]
        subset = [x for x in needles if needle_line(x) in prefix]
        ask = ASK_TEMPLATE.format(n=len(subset))
        prompt = prefix + "\n\n" + ask + "\n"
        ptok = tok(prompt)
        if not subset:
            cut = min(full_chars, int(cut * 1.5) + 1000)
            continue
        if abs(ptok - target_tokens) <= target_tokens * tol_frac:
            receipt.update({"cut_chars": cut2, "prompt_tokens": ptok,
                            "subset_needles": len(subset)})
            return prompt, subset, ptok, receipt
        cut = max(1000, min(full_chars, int(cut2 * target_tokens / ptok)))
    receipt.update({"cut_chars": len(prompt), "prompt_tokens": ptok,
                    "subset_needles": len(subset), "converged": False})
    return prompt, subset, ptok, receipt


def pretest_level_sequence(supported):
    """Climb the supported reasoning levels from low to high, restricted to the
    engine-supported set: off -> low -> medium -> high -> xhigh -> max.
    No pseudo 'off' level is prepended for engines that do not name 'off': the
    top-level `thinking` payload field is FLARE-specific (vLLM ignores it, so a
    pseudo-off arm would silently run the default effort and burn budget)."""
    seq = []
    sup = list(supported)
    for lvl in PRETEST_LEVEL_ORDER:
        if lvl in sup:
            seq.append(lvl)
    for lvl in sup:
        if lvl not in seq and lvl not in PRETEST_LEVEL_ORDER:
            seq.append(lvl)
    return seq


def run_pretest_gate(args, prompt, needles, budget, est_full):
    """32K quick sanity pre-test at concurrency 1, starting from no thinking
    and climbing the supported reasoning levels until the model retrieves the
    excerpt's needles. Only on PRETEST PASS does it run the big one (the full
    effort sweep on the main haystack; PASS if any >= medium level passes).
    If no level retrieves the 32K excerpt, the big run is skipped."""
    if args.effort_list:
        levels = [x.strip().lower() for x in args.effort_list.split(",") if x.strip()]
        source = "--effort-list"
    else:
        levels, source = discover_supported_efforts(args.base_url, args.api_key, args.model)
    if not levels:
        print(f"PRETEST-FATAL: engine did not advertise or report its supported reasoning "
              f"efforts (source={source})", flush=True)
        return 2

    def tok(text):
        return count_tokens(args.base_url, args.model, text, api_key=args.api_key)

    ex_prompt, ex_needles, ex_tok, ex_receipt = build_excerpt(
        needles, prompt.split("\n\n" + ASK_TEMPLATE.format(n=len(needles)))[0],
        est_full, tok, target_tokens=args.pretest_tokens)
    if not ex_needles:
        print("PRETEST-FATAL: excerpt built with zero needles", flush=True)
        return 2
    print(f"PRETEST 32K: excerpt prompt_tokens={ex_tok} needles={len(ex_needles)} "
          f"({ex_receipt.get('prompt_tokens')} tok, cut={ex_receipt.get('cut_chars')} chars; "
          f"excerpt of the main haystack) source={source}", flush=True)
    # pretest budget: answer lines + thinking head-room, ctx-capped (no ctx risk at 32K)
    ptok = ex_tok if isinstance(ex_tok, int) else ex_tok
    room = int(args.ctx - ptok - args.out_margin)
    ex_budget = max(32768, len(ex_needles) * args.per_line_allow)
    ex_budget = min(ex_budget, room)
    if args.max_tokens > 0:
        ex_budget = min(ex_budget, args.max_tokens)
    if ex_budget < 32768:
        print(f"PRETEST-FATAL: excerpt budget {ex_budget} < 32768 thinking floor", flush=True)
        return 2
    print(f"PRETEST 32K: completion_budget={ex_budget} ctx={args.ctx} "
          f"levels={pretest_level_sequence(levels)}", flush=True)

    seq = pretest_level_sequence(levels)
    pretest_rows, pretest_records = [], []
    passed_level = None
    for j, lvl in enumerate(seq):
        a = __import__("copy").copy(args)
        if lvl == "off" and "off" not in levels:
            a.thinking = "off"
            a.reasoning_effort = None
        else:
            a.reasoning_effort = lvl
        print(f"\n----- PRETEST 32K: effort {lvl} (1 arm, concurrency 1) -----", flush=True)
        base = f"{args.out_prefix}.pretest.{lvl}"
        arm_prompt = ex_prompt
        if args.vary_prompt:
            arm_prompt = f"[arm-{j}-nonce {uuid.uuid4().hex}] " + ex_prompt
            print(f"  (pretest effort {lvl}: prompt nonce prepended)", flush=True)
        code, rec = run_arm(a, arm_prompt, ex_needles, ex_budget, base, j, len(seq))
        rec["effort"] = lvl
        pretest_records.append(rec)
        g = rec.get("grade")
        verdict = g.get("verdict") if g else "FAIL"
        n_exp = g.get("n_expected") if g else len(ex_needles)
        pretest_rows.append({"effort": lvl, "recall": (g.get("strict_recall") if g else None),
                             "n_expected": n_exp, "verdict": verdict,
                             "finish_reason": (g.get("finish_reason") if g else None),
                             "fatal": rec.get("fatal"), "exit": code})
        print(f"PRETEST 32K effort={lvl}: recall={pretest_rows[-1]['recall']}/{n_exp} "
              f"verdict={verdict} finish={pretest_rows[-1]['finish_reason']} exit={code}",
              flush=True)
        if verdict == "PASS":
            passed_level = lvl
            break

    print("\nPRETEST 32K TABLE:", flush=True)
    for row in pretest_rows:
        print(f"  {row['effort']:7} recall={row['recall']}/{row['n_expected']} "
              f"verdict={row['verdict']}", flush=True)
    if passed_level is None:
        print("PRETEST 32K VERDICT FAIL (no level retrieved the short-context needles; "
              "big needle run SKIPPED)", flush=True)
        summary = {"suite": "needles-v2", "mode": "pretest32k", "ok": False,
                   "verdict": "FAIL", "pretest_rows": pretest_rows,
                   "pretest_passed_level": None, "big_run_skipped": True,
                   "model": args.model, "base_url": args.base_url,
                   "temperature": args.temperature, "seed": args.seed,
                   "supported_efforts": levels, "excerpt": ex_receipt}
        if args.save_result:
            with open(args.save_result, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print("saved: " + args.save_result, flush=True)
        return 1
    print(f"PRETEST 32K VERDICT PASS at effort={passed_level} -> running the big one "
          f"(full {len(needles)}-needle haystack, effort sweep >= {EFFORT_FLOOR_NAME})", flush=True)

    # the big one: full haystack effort sweep (PASS if any >= medium level passes)
    rc = run_effort_sweep(args, prompt, needles, budget)
    if args.save_result:
        try:
            with open(args.save_result, encoding="utf-8") as f:
                summary = json.load(f)
            summary["pretest"] = {"excerpt": ex_receipt, "rows": pretest_rows,
                                  "passed_level": passed_level,
                                  "level_sequence": seq}
            summary["mode"] = "pretest32k+effort-sweep"
            with open(args.save_result, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print("saved: " + args.save_result, flush=True)
        except Exception as e:
            print(f"WARN: could not attach pretest block to {args.save_result}: {e}", flush=True)
    return rc


def run_effort_sweep(args, prompt, needles, budget):
    """Run the arm ONCE at every engine-supported reasoning level (>= medium
    floor; low/off skipped unless --include-subfloor). PASS if ANY level passes
    the needle gate -- the model+engine passes the gate at a supported level."""
    if args.effort_list:
        levels = [x.strip().lower() for x in args.effort_list.split(",") if x.strip()]
        source = "--effort-list"
    else:
        levels, source = discover_supported_efforts(args.base_url, args.api_key, args.model)
    if not levels:
        print(f"EFFORT-SWEEP-FATAL: engine did not advertise or report its supported reasoning "
              f"efforts (source={source}); pass --effort-list high,xhigh explicitly", flush=True)
        return 2
    inc, skip = effort_levels_filter(levels, args.include_subfloor)
    print(f"EFFORT SWEEP: supported={levels} (source={source}) floor={EFFORT_FLOOR_NAME}+ "
          f"run={inc} skipped={skip}", flush=True)
    if not inc:
        print(f"EFFORT-SWEEP-FATAL: no supported level meets the {EFFORT_FLOOR_NAME} floor "
              f"(use --include-subfloor for a diagnostic only)", flush=True)
        return 2
    per, records = {}, []
    label = args.test or os.path.basename(args.corpus_path)
    for j, lvl in enumerate(inc):
        print(f"\n----- {label}: EFFORT {lvl} (1 arm) -----", flush=True)
        args.reasoning_effort = lvl
        base = f"{args.out_prefix}.{lvl}"
        arm_prompt = prompt
        if getattr(args, "vary_prompt", False):
            arm_prompt = f"[arm-{j}-nonce {uuid.uuid4().hex}] " + prompt
            print(f"  (effort {lvl}: prompt nonce prepended, cache invalidation ON)", flush=True)
        code, rec = run_arm(args, arm_prompt, needles, budget, base, j, len(inc))
        rec["effort"] = lvl
        records.append(rec)
        g = rec.get("grade")
        n_exp = g.get("n_expected") if g else len(needles)
        verdict = g.get("verdict") if g else "FAIL"
        per[lvl] = {"recall": (g.get("strict_recall") if g else None),
                    "n_expected": n_exp, "verdict": verdict,
                    "finish_reason": (g.get("finish_reason") if g else None),
                    "fatal": rec.get("fatal"), "exit": code,
                    "elapsed_s": (rec.get("timing") or {}).get("total_s")}
        print(f"EFFORT {lvl}: recall={per[lvl]['recall']}/{n_exp} verdict={verdict} "
              f"finish={per[lvl]['finish_reason']} exit={code}", flush=True)
    passed = [lv for lv in inc if per[lv]["verdict"] == "PASS"]
    ok = bool(passed)
    meta = NAMED_TESTS.get(args.test) or {}
    ctx_label = meta.get("length_label") or meta.get("quick_label") or label
    print("\nBEST RESULT TABLE:", flush=True)
    print(nr.format_best_table([nr.best_arm_row(ctx_label, {"levels": per})]), flush=True)
    print(f"EFFORT-SWEEP VERDICT {'PASS' if ok else 'FAIL'} (passed_at={passed})", flush=True)
    summary = {"suite": "needles-v2", "mode": "effort-sweep",
               "test": label, "ok": ok, "verdict": "PASS" if ok else "FAIL",
               "model": args.model, "base_url": args.base_url,
               "temperature": args.temperature, "seed": args.seed,
               "thinking": args.thinking,
               "supported_efforts": levels, "effort_source": source,
               "effort_floor": EFFORT_FLOOR_NAME,
               "included_efforts": inc, "skipped_efforts": skip,
               "levels": per, "passed_at": passed,
               "n_arms": len(records), "arms": [arm_record_out(r) for r in records],
               "jobs": jobs_summary(records, args.ctx),
               "grading_stream": "content-only",
               "precheck": getattr(args, "precheck", None),
               "corpus": os.path.basename(args.corpus_path),
               "corpus_sha256": args.corpus_sha}
    if args.save_result:
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("saved: " + args.save_result, flush=True)
    return 0 if ok else 1


def run_concurrent_batch(args, prompt, needles, budget):
    """KV-cache / memory stress test: send `--concurrency N` needle arms at the
    same time (each with its own first-token nonce = N cold 371K prefills
    against the same lane). PASS only if EVERY arm passes the needle gate."""
    import copy as _copy
    from concurrent.futures import ThreadPoolExecutor
    n = args.concurrency
    print(f"CONCURRENCY STRESS: {n} arms in parallel (T={args.temperature}, "
          f"thinking={args.thinking}, effort={args.reasoning_effort or 'engine-default'}); "
          f"idle gate disabled for concurrent arms", flush=True)

    def _one(i):
        a = _copy.copy(args)
        a.no_idle_gate = True
        base = f"{args.out_prefix}.c{i}"
        arm_prompt = f"[arm-{i}-nonce {uuid.uuid4().hex}] " + prompt
        return run_arm(a, arm_prompt, needles, budget, base, i, n)

    results = [None] * n
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(_one, i) for i in range(n)]
        for i, fut in enumerate(futs):
            try:
                code, rec = fut.result()
            except Exception as e:
                code, rec = 99, {"arm": i, "fatal": f"exception: {e}"}
            rec["arm"] = i
            results[i] = (code, rec)
    per, records, ok = {}, [], True
    print("\nCONCURRENCY STRESS TABLE:", flush=True)
    for i, (code, rec) in enumerate(results):
        g = rec.get("grade")
        t = rec.get("timing") or {}
        verdict = g.get("verdict") if g else "FAIL"
        records.append(rec)
        per[f"c{i}"] = {"recall": (g.get("strict_recall") if g else None),
                        "n_expected": (g.get("n_expected") if g else len(needles)),
                        "verdict": verdict,
                        "finish_reason": (g.get("finish_reason") if g else None),
                        "fatal": rec.get("fatal"), "exit": code,
                        "cached_tokens": t.get("cached_tokens"),
                        "pp_tps": t.get("pp_tps"), "tg_tps": t.get("tg_tps")}
        if verdict != "PASS":
            ok = False
        print(f"  c{i}: recall={per[f'c{i}']['recall']}/{per[f'c{i}']['n_expected']} "
              f"verdict={verdict} finish={per[f'c{i}']['finish_reason']} exit={code} "
              f"cached={per[f'c{i}']['cached_tokens']}", flush=True)
    passed_n = sum(1 for v in per.values() if v["verdict"] == "PASS")
    print(f"CONCURRENCY STRESS VERDICT {'PASS' if ok else 'FAIL'} "
          f"(all {n} arms must pass; {passed_n}/{n} passed)", flush=True)
    summary = {"suite": "needles-v2", "mode": "concurrency-stress",
               "test": args.test or os.path.basename(args.corpus_path),
               "ok": ok, "verdict": "PASS" if ok else "FAIL",
               "model": args.model, "base_url": args.base_url,
               "temperature": args.temperature, "seed": args.seed,
               "thinking": args.thinking, "reasoning_effort": args.reasoning_effort,
               "concurrency": n, "n_arms": n, "arms_passed": passed_n,
               "per_concurrency_arm": per,
               "arms": [arm_record_out(r) for r in records],
               "jobs": jobs_summary(records, args.ctx),
               "grading_stream": "content-only",
               "precheck": getattr(args, "precheck", None),
               "corpus": os.path.basename(args.corpus_path),
               "corpus_sha256": args.corpus_sha}
    if args.save_result:
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("saved: " + args.save_result, flush=True)
    return 0 if ok else 1


def arm_record_out(r):
    """JSON-safe view of an arm record: no 'parsed' dict (kept in grade.json)."""
    out = {k: v for k, v in r.items() if k != "grade"}
    g = r.get("grade")
    if g:
        out["grade"] = {k: v for k, v in g.items() if k != "parsed"}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default=None,
                    help="corpus-gen JSON file (ad hoc; prefer --test for the registered named tests)")
    ap.add_argument("--test", default=None, choices=sorted(NAMED_TESTS),
                    help="registered named test: resolves the vendored corpus in corpora/ "
                         "and verifies its sha256 BEFORE any engine call")
    ap.add_argument("--list-tests", action="store_true",
                    help="print the named-test registry (with pinned sha256) and exit")
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY"),
                    help="bearer token (default env QC_API_KEY; house rule: chmod-600 file)")
    ap.add_argument("--save-result", default=None,
                    help="write JSON summary to this path")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="qualification runs at 1.0 (owner rule); 0.0 is a diagnostic only")
    ap.add_argument("--seed", type=int, default=None,
                    help="per-request seed forwarded to the engine; omit to send no seed field. "
                         "Whether the engine honors it must be verified by probe, not assumed.")
    ap.add_argument("--repeats", type=int, default=1,
                    help="timed arms to run of the same corpus (the named sets operate at 3; "
                         "with N>1 artifacts get a .arm<i> suffix and a summary with mean and "
                         "spread of pp/tg is printed and saved)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="0 = use the legacy reservation min(n*per-line-allow, ctx-prompt-margin)")
    ap.add_argument("--ctx", type=int, default=1_048_576, help="served context window")
    ap.add_argument("--per-line-allow", type=int, default=40,
                    help="tokens reserved per needle line (test_needles.PER_LINE_ALLOW)")
    ap.add_argument("--allow-calibration-drift", action="store_true",
                    help="DIAGNOSTIC ONLY: skip the pinned calibration checks "
                         "(prompt_tokens must reproduce the verified arms' value within "
                         "1%%, and the budget the known-good completion room). The generic "
                         "floors (ctx fit, >=32768 thinking-answer budget) stay enforced "
                         "either way. Never use for qualification.")
    ap.add_argument("--out-margin", type=int, default=1024, help="safety margin under ctx")
    ap.add_argument("--dry-run", action="store_true",
                    help="build + tokenize only; report prompt size, no generation")
    ap.add_argument("--dump-document", default=None,
                    help="write the built haystack+ask here and exit (for `corpus_gen.py prove`)")
    ap.add_argument("--body-chars", type=int, default=None,
                    help="filler size (total hay chars); default 1,720,000 for legacy named "
                         "tests, or the calibration starting point when a prompt-length target "
                         "is active")
    ap.add_argument("--target-prompt-tokens", type=int, default=None,
                    help="calibrate body_chars against the live /tokenize oracle until the "
                         "measured prompt is within 0.5%% of this target BEFORE any send; the "
                         "common-word-needle-* length tests set their target automatically "
                         "(128K/192K/256K/384K = 128000/192000/256000/384000 tokens)")
    ap.add_argument("--timeout", type=float, default=4000.0)
    ap.add_argument("--idle-stall-s", type=float, default=300.0,
                    help="max seconds with no SSE chunk; raise when requests queue "
                         "behind long prefills in concurrency batteries (12-20)")
    ap.add_argument("--thinking", default="on", choices=["on", "off"],
                    help="normal operating condition is thinking on")
    ap.add_argument("--reasoning-effort", default=None,
                    help="forwarded verbatim as reasoning_effort (FLARE: xhigh|high|low|off; "
                         "omitted = engine default). A rejected level is reported, never remapped.")
    ap.add_argument("--pretest", action="store_true",
                    help="quick 32K excerpt pre-test at concurrency 1: start from no thinking and "
                         "climb the supported reasoning levels until the excerpt's needles are "
                         "retrieved; only on PASS run the big effort sweep (the gate). No level "
                         "retrieving the 32K excerpt SKIPS the big run")
    ap.add_argument("--pretest-tokens", type=int, default=PRETEST_TOKENS_DEFAULT,
                    help="excerpt size in prompt tokens (32K default)")
    ap.add_argument("--effort-sweep", action="store_true",
                    help="run the arm ONCE at every engine-supported reasoning level (>= medium "
                         "floor; low/off skipped unless --include-subfloor) and report which levels "
                         "pass; VERDICT PASS if ANY level passes the needle gate")
    ap.add_argument("--effort-list", default=None,
                    help="explicit comma list of reasoning levels for --effort-sweep "
                         "(skips engine discovery)")
    ap.add_argument("--include-subfloor", action="store_true",
                    help="DIAGNOSTIC ONLY: also sweep levels below the medium floor (low/off)")
    ap.add_argument("--concurrency", type=int, default=1,
                    help=">1: concurrency stress test -- send this many needle arms at the same "
                         "time (N cold prefills); VERDICT PASS only if EVERY arm passes")
    ap.add_argument("--out-prefix", required=True, help="artifact basename (no extension)")
    ap.add_argument("--vary-prompt", action="store_true", default=False,
                    help="prepend a unique per-arm nonce at the FIRST token of the prompt so "
                         "every arm is a cold prefill — invalidates the engine prefix/KV cache "
                         "reuse across arms (user ruling 12-19: warm-replay arms confound "
                         "qualification behaviour and speed).")
    ap.add_argument("--no-stream", action="store_true", default=False,
                    help="legacy non-streaming request: no ttft observable, pp/tg are null "
                         "(streaming is the default BECAUSE it is how timing is taken)")
    ap.add_argument("--idle-timeout", type=float, default=3600.0,
                    help="max seconds to wait for tensorfold:num_requests_running==0 before "
                         "aborting an arm (LANE_BUSY_TIMEOUT); the lane is never killed")
    ap.add_argument("--idle-poll", type=float, default=15.0,
                    help="seconds between /metrics re-checks while waiting for an idle lane")
    ap.add_argument("--no-idle-gate", action="store_true",
                    help="skip the busy-gauge gate (gateways without /metrics; timings then "
                         "carry lane_running=unknown and are not provable idle)")
    args = ap.parse_args()

    if args.repeats < 1:
        raise SystemExit("FATAL: --repeats must be >= 1")
    if args.concurrency < 1:
        raise SystemExit("FATAL: --concurrency must be >= 1")
    if args.effort_sweep and args.concurrency > 1:
        raise SystemExit("FATAL: --effort-sweep and --concurrency>1 are separate modes "
                         "(run the sweep as the gate and a concurrency batch as the stress test)")
    if args.pretest and args.concurrency > 1:
        raise SystemExit("FATAL: --pretest is concurrency 1 by definition; run the concurrency "
                         "batch as its own stress step")
    if args.list_tests:
        print(json.dumps(NAMED_TESTS, indent=2))
        sys.exit(0)
    if bool(args.corpus) == bool(args.test):
        raise SystemExit("FATAL: pass exactly one of --corpus (ad hoc) / --test (registered "
                         "named test); --list-tests shows the registry")
    meta = {}
    if args.test:
        corpus_path, expected_sha, meta = resolve_named_test(args.test)
        # Gate the bytes BEFORE running: arms are only comparable if the corpus
        # is provably the vendored one.
        corpus_sha = verify_corpus_sha(corpus_path, expected_sha)
    else:
        corpus_path = args.corpus
        corpus_sha = None
        for _t in NAMED_TESTS.values():
            if os.path.basename(corpus_path) == _t["corpus"]:
                corpus_sha = verify_corpus_sha(corpus_path, _t["sha256"])
                meta = _t
                break
        if corpus_sha is None:
            print(f"WARN: ad hoc corpus {os.path.basename(corpus_path)} is not in the named "
                  f"registry -- no sha gate; results are not comparable to the named arms",
                  flush=True)

    corpus = load_corpus(corpus_path)
    needles = corpus["needles"]
    print(f"corpus: n={len(needles)} params={corpus.get('params')} "
          f"sha_source={os.path.basename(corpus_path)} sha256={corpus_sha}", flush=True)

    excerpt_count = meta.get("excerpt_needles")
    target_prompt_tokens = None
    body_chars = None
    if excerpt_count:
        if args.pretest:
            raise SystemExit("FATAL: --pretest is not applicable to quick excerpt tests")
        if args.target_prompt_tokens is not None:
            raise SystemExit("FATAL: quick excerpt tests do not use --target-prompt-tokens "
                             "(context length is approximate; needle count is exact)")
        prefix, words, ex_target, _ex_idx = load_excerpt_reference(meta)
        needles = [x for x in needles if x["word"] in words]
        if len(needles) != int(excerpt_count):
            raise SystemExit(f"FATAL: excerpt subset has {len(needles)} needles, "
                             f"expected {excerpt_count}")
        needles.sort(key=lambda x: x["pos"])
        hay = prefix
        receipt = {"excerpt_of": os.path.basename(corpus_path),
                   "needle_count": int(excerpt_count),
                   "prefix_end_byte": ex_target.get("prefix_end_byte"),
                   "prefix_chars": len(prefix),
                   "approx_prompt_tokens": meta.get("approx_prompt_tokens"),
                   "context_length_exact": False}
        print(f"EXCERPT: source={os.path.basename(corpus_path)} "
              f"needle_count={excerpt_count} prefix_end_byte={ex_target.get('prefix_end_byte')} "
              f"prefix_chars={len(prefix)} approx_prompt_tokens={meta.get('approx_prompt_tokens')} "
              f"(exact context length not required)", flush=True)
        prompt = hay + "\n\n" + ASK_TEMPLATE.format(n=len(needles)) + "\n"
        print(f"haystack: {receipt}", flush=True)
    else:
        story = load_story()
        target_prompt_tokens = (args.target_prompt_tokens
                                if args.target_prompt_tokens is not None
                                else meta.get("target_prompt_tokens"))
        body_chars = args.body_chars if args.body_chars is not None else 1_720_000
        if target_prompt_tokens:
            from qc_consistency import calibrate_body_chars

            initial = args.body_chars if args.body_chars is not None else max(
                1000, int(target_prompt_tokens * 4.3))

            def _measure_prompt_tokens(chars):
                h, _ = build_haystack(needles, story, chars)
                p = h + "\n\n" + ASK_TEMPLATE.format(n=len(needles)) + "\n"
                return count_tokens(args.base_url, args.model, p,
                                    api_key=args.api_key, timeout=300.0)

            cal = calibrate_body_chars(_measure_prompt_tokens, target=target_prompt_tokens,
                                       tol_frac=TARGET_PROMPT_TOL_FRAC, initial=initial)
            print(f"TARGET-PROMPT CALIBRATION: target={target_prompt_tokens} "
                  f"tol={TARGET_PROMPT_TOL_FRAC:.1%} body_chars={cal['body_chars']} "
                  f"prompt_tokens={cal['prompt_tokens']} iters={cal['iters']} ok={cal['ok']}",
                  flush=True)
            if not cal["ok"]:
                print("PRECHECK REFUSED: prompt_tokens could not be calibrated within "
                      f"{TARGET_PROMPT_TOL_FRAC:.1%} of target {target_prompt_tokens} "
                      f"(last measured {cal['prompt_tokens']}); no request was sent "
                      "(instrument verdict, not an engine result)", flush=True)
                sys.exit(10)
            body_chars = cal["body_chars"]
            args.body_chars = body_chars

        hay, receipt = build_haystack(needles, story, body_chars)
        print(f"haystack: {receipt}", flush=True)

        prompt = hay + "\n\n" + ASK_TEMPLATE.format(n=len(needles)) + "\n"

    # ---- NEEDLE GUARD (owner directive 2026-12-28): deterministic, engine-free.
    # Runs BEFORE any request is sent: (1) keys unique in the needle list, no key
    # contains another; (2) EVERY corpus needle is retrieved deterministically from
    # the prompt text, exact value, exactly n, nothing extra; (3) every key occurs
    # exactly once as a whole token in the prompt (no prose collisions).
    import needle_guard
    ng = needle_guard.guard(needles, prompt)
    print(f"NEEDLE-GUARD: {ng['verdict']} | corpus={ng['n_corpus']} extracted={ng['n_extracted']} "
          f"occurrences_total={ng['occurrences_total']} duplicate_keys={len(ng['duplicate_keys'])} "
          f"contained={len(ng['contained'])} missing={len(ng['missing'])} extra={len(ng['extra'])} "
          f"duplicate_in_prompt={len(ng['duplicate_in_prompt'])} not_once={len(ng['not_once'])}", flush=True)
    if not ng["ok"]:
        for w, c in ng["not_once"][:12]:
            print(f"  NOT-ONCE KEY: {w!r} occurs {c} time(s) in the prompt (must be exactly 1)", flush=True)
        for a, b in ng["contained"][:8]:
            print(f"  CONTAINED KEY: {a!r} is a substring of {b!r}", flush=True)
        if ng["missing"]:
            print(f"  MISSING FROM PROMPT: {ng['missing'][:8]}", flush=True)
        if ng["extra"]:
            print(f"  EXTRA IN PROMPT: {ng['extra'][:8]}", flush=True)
        if ng["duplicate_in_prompt"]:
            print(f"  DUPLICATE IN PROMPT: {ng['duplicate_in_prompt'][:8]}", flush=True)
        if ng["duplicate_keys"]:
            print(f"  DUPLICATE KEYS: {ng['duplicate_keys'][:8]}", flush=True)
        print("PRECHECK REFUSED: needle guard failed (keys not unique in list/prompt, or not all "
              "needles retrievable from the prompt); no request was sent "
              "(instrument verdict, not an engine result)", flush=True)
        sys.exit(10)

    if args.dump_document:
        # Proven offline by corpus_gen.py prove; no engine call needed, so this works while the lane is
        # still loading weights.
        with open(args.dump_document, "w", encoding="utf-8") as f:
            f.write(prompt)
        print(f"dumped document: {args.dump_document} ({len(prompt)} chars)", flush=True)
        if args.dry_run:
            sys.exit(0)

    # Same output reservation as the legacy harness: min(n * PER_LINE_ALLOW, ctx - prompt - margin).
    est = count_tokens(args.base_url, args.model, prompt, api_key=args.api_key)
    budget, room = completion_budget(
        len(needles), args.per_line_allow, est, args.ctx,
        out_margin=args.out_margin, max_tokens=args.max_tokens)
    print(f"prompt_tokens={est} (legacy arm measured 491,946) completion_budget={budget} "
          f"ctx={args.ctx} room={room}", flush=True)
    # ---- PRE-FLIGHT GUARD (owner rule 2026-12-18): named verdict, aborts with
    # exit 10 BEFORE any send when the arm cannot measure anything -- pinned
    # calibration drift, ctx fit, or the thinking-answer budget floor. The
    # 2026-12-17 live battery should have died HERE instead of producing three
    # empty-content arms off a 369,385-token prompt with an 81,920 budget.
    guard = preflight_guard(args.test, est, budget, args.ctx,
                            out_margin=args.out_margin,
                            enforce_calibration=not args.allow_calibration_drift)
    if target_prompt_tokens:
        guard["target_prompt_tokens"] = target_prompt_tokens
        guard["target_tol_frac"] = TARGET_PROMPT_TOL_FRAC
        guard["calibrated_body_chars"] = body_chars
    if args.allow_calibration_drift and args.test in CALIBRATION_PINS:
        strict = preflight_guard(args.test, est, budget, args.ctx,
                                 out_margin=args.out_margin)
        if not strict["ok"]:
            print(f"WARN: --allow-calibration-drift is ACTIVE: the pinned check "
                  f"'{strict['verdict']}' was SKIPPED for diagnostics only. These arms are "
                  f"NOT qualification-comparable. (would have refused: {strict['reason']})",
                  flush=True)
    print(f"PRECHECK: {guard['verdict']} | {guard['reason']}", flush=True)
    if not guard["ok"]:
        print(f"PRECHECK REFUSED: no timed request was sent (this is an instrument "
              f"verdict, not an engine result)", flush=True)
        sys.exit(10)
    if args.dry_run:
        print(f"DRY_RUN ok: body_chars={args.body_chars} -> prompt_tokens={est}", flush=True)
        sys.exit(0)

    # ONE builder (qc_common.build_chat_payload): temperature is forwarded from
    # the caller UNCONDITIONALLY -- the historical incident was a runner that
    # never passed it while the client default of 1.0 silently governed every
    # 'operating condition' claim. Whether the ENGINE honors it is a separate
    # question: test_temperature_probe.py measures that, never assume it.
    # Seed is sent only when explicitly asked for.
    args.corpus_path = corpus_path
    args.corpus_sha = corpus_sha
    args.haystack_receipt = receipt
    args.precheck = guard

    if args.pretest:
        sys.exit(run_pretest_gate(args, prompt, needles, budget, est))
    if args.effort_sweep:
        sys.exit(run_effort_sweep(args, prompt, needles, budget))
    if args.concurrency > 1:
        sys.exit(run_concurrent_batch(args, prompt, needles, budget))

    records = []
    first_nonzero = 0
    for i in range(args.repeats):
        base = args.out_prefix if args.repeats == 1 else f"{args.out_prefix}.arm{i}"
        if args.repeats > 1:
            print(f"\n----- {args.test or os.path.basename(corpus_path)}: "
                  f"ARM {i}/{args.repeats - 1} -----", flush=True)
        arm_prompt = prompt
        if getattr(args, "vary_prompt", False):
            # First-token nonce: prefix-cache chain hashing makes the whole prompt
            # miss, so every timed arm is a genuine cold prefill (12-19 ruling).
            arm_prompt = f"[arm-{i}-nonce {uuid.uuid4().hex}] " + prompt
            print(f"  (arm {i}: prompt nonce prepended, cache invalidation ON)", flush=True)
        code, rec = run_arm(args, arm_prompt, needles, budget, base, i, args.repeats)
        records.append(rec)
        if code != 0 and first_nonzero == 0:
            first_nonzero = code
        if args.repeats == 1:
            # Single-arm mode keeps the original contract: the arm's exit code
            # IS the process exit code (run_all and the fixtures depend on it).
            _finish_single(args, rec)
            sys.exit(code)

    # ---- multi-arm summary: spread matters as much as the mean on a shared lane
    pps = [r["timing"]["pp_tps"] for r in records if r.get("timing")]
    tgs = [r["timing"]["tg_tps"] for r in records if r.get("timing")]
    pp_stats, tg_stats = numeric_summary(pps), numeric_summary(tgs)
    print(f"\nARM SUMMARY ({args.test or os.path.basename(corpus_path)}, "
          f"{args.repeats} arms, T={args.temperature}, thinking={args.thinking}"
          f"{', effort=' + str(args.reasoning_effort) if args.reasoning_effort else ''}):", flush=True)
    for r in records:
        g = r.get("grade")
        if g:
            print(f"  arm {r['arm']}: recall_content_only={g['recall_content_only']}/"
                  f"{g['n_expected']} union_diag={g['recall_union']}/{g['n_expected']} "
                  f"pp={g['timing']['pp_tps']} tg={g['timing']['tg_tps']} "
                  f"verdict={g['verdict']}", flush=True)
        else:
            print(f"  arm {r['arm']}: FATAL {r.get('fatal')}", flush=True)
    print(f"pp_tps across arms: {json.dumps(pp_stats)}", flush=True)
    print(f"tg_tps across arms: {json.dumps(tg_stats)}", flush=True)
    jobs = jobs_summary(records, args.ctx)
    lc, kv = jobs["long_context"], jobs["kv_cache"]
    print(f"LONG-CONTEXT: prompt_tokens={lc['prompt_tokens']} of ctx={args.ctx} "
          f"(max {lc['pct_of_ctx']}%), finish={lc['finish_reasons']} "
          f"accepted={lc['accepted']}", flush=True)
    print(f"KV-CACHE STRESS: warm_arms={kv['warm_arms']} cold_arms={kv['cold_arms']} "
          f"arms={[(a['arm'], a['cached_fraction'], a['recall']) for a in kv['arms']]}",
          flush=True)
    overall = "PASS" if first_nonzero == 0 else "FAIL"
    print(f"OVERALL VERDICT {overall}", flush=True)

    summary = {"suite": "needles-v2",
               "test": args.test or os.path.basename(corpus_path),
               "ok": first_nonzero == 0,
               "model": args.model, "base_url": args.base_url,
               "temperature": args.temperature, "seed": args.seed,
               "thinking": args.thinking,
               "reasoning_effort": args.reasoning_effort,
               "n_arms": args.repeats,
               "arms": [arm_record_out(r) for r in records],
               "pp_tps_stats": pp_stats,
               "tg_tps_stats": tg_stats,
               "jobs": jobs,
               "recall_content_only": numeric_summary(
                   [r["grade"]["strict_recall"] for r in records if r.get("grade")]),
               "recall_union_diag": numeric_summary(
                   [r["grade"]["recall_union"] for r in records if r.get("grade")]),
               "grading_stream": "content-only",
               "precheck": getattr(args, "precheck", None),
               "corpus": os.path.basename(corpus_path), "corpus_sha256": corpus_sha}
    if args.save_result:
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("saved: " + args.save_result, flush=True)
    sys.exit(first_nonzero)


def _finish_single(args, rec):
    """Persist the single-arm summary in the pre-timing shape (plus the new
    timing block) so run_all's results/<name>.json keeps working."""
    if not args.save_result:
        return
    summary = {"suite": "needles-v2",
               "test": args.test or os.path.basename(args.corpus_path),
               "ok": bool(rec.get("grade")) and rec["grade"]["verdict"] == "PASS",
               "model": args.model, "base_url": args.base_url,
               "temperature": args.temperature, "seed": args.seed,
               "thinking": args.thinking,
               "grading_stream": "content-only",
               "precheck": getattr(args, "precheck", None),
               "jobs": jobs_summary([rec], args.ctx),
               "arm": arm_record_out(rec)}
    with open(args.save_result, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved: " + args.save_result, flush=True)


if __name__ == "__main__":
    main()