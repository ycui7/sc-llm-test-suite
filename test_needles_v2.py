#!/usr/bin/env python3
"""Needles v2: corpus-gen needles, arrow answer contract, strict three-class grading.

Why a separate runner instead of patching test_needles.py in place: the legacy arms (Q1-Q4) are
graded through `gen_needles` + the `word: 12345` grammar, and their numbers must stay byte-comparable
while the comparison is still live. This runner keeps the SAME filler provenance (it imports
`load_story` from test_needles) but changes the three things the new corpus needs:

  1. needles come from a corpus-gen JSON file (word, value, pos, kind, group), not from index
     arithmetic, and are planted at the corpus's own decorrelated positions;
  2. the answer contract is `<word> => <value>` on its own line, an anchored grammar that reasoning
     prose cannot satisfy -- the old LINE_RE matched 'numbers: 93810' and invented fabrications;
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_needles import load_story  # identical filler text preparation as the legacy arms  # noqa: E402
from qc_common import (build_chat_payload, lane_running_requests,  # noqa: E402
                       wait_lane_idle, numeric_summary, build_timing, timing_line)
from qc_stream import stream_chat, StreamStall  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CORPORA_DIR = os.path.join(HERE, "corpora")

# ---------------------------------------------------------------------------
# Named tests (registered 2026-12-17). Vendor layout: corpora/<file>.json with
# the sha256 pinned here; the suite verifies the sha BEFORE any engine call,
# so a silently edited corpus can never produce a comparable arm.
#   * common-word-needle-retrieval: 2048 common English words (7/8 real +
#     1/8 codeword), corpus-gen seed 42. sha given by the owner directive.
#   * codeword-needle-retrieval: 2048 codewords stratified uniform over
#     ENGINE TOKEN count 5..64 (fields: tokens, letters, pos), seed 5150.
# N1-N5 lesson: arms that saved only grades became unprovable. Every run of a
# named test persists raw content AND reasoning_content next to the grade.
# Exit codes: 0 PASS, 1 FAIL, 3 REQUEST_FAILED, 4 EMPTY_CONTENT,
#             5 INVALID_TRUNCATED, 6 TOKEN_ACCOUNTING_MISMATCH,
#             7 LANE_BUSY_TIMEOUT, 8 STREAM_STALL, 9 GRADER_STREAM_MISMATCH,
#             10 PRECHECK (instrument guard refused to run: calibration drift,
#                ctx fit, or thinking-budget floor -- fired BEFORE any send).
# ---------------------------------------------------------------------------
NAMED_TESTS = {
    "common-word-needle-retrieval": {
        "corpus": "corpus-2048-common-s42.json",
        "sha256": "263ba3efe9c3945c44f2f8b9a726d4baff4e9635ea0f482ecb8f104629fb3721",
        "reports": ["recall", "absent", "fabricated", "duplicates", "position_deciles"],
    },
    "codeword-needle-retrieval": {
        "corpus": "corpus-maxcodeword-tokens-s5150.json",
        "sha256": "a3b426ffec9f180b4a17d3acf197fb65658691e3520aa0269290cdfedf11d34a",
        "reports": ["recall", "absent", "fabricated", "duplicates",
                    "token_length_bins", "position_deciles"],
    },
}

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


# Anchored line grammar: '<word> => <digits>'. ^...$ with re.M means prose sentences cannot match.
ANSWER_RE = re.compile(r"(?m)^[ \t]*([A-Za-z][A-Za-z0-9-]*)[ \t]*=>[ \t]*(\d{5})[ \t]*$")

ASK_TEMPLATE = (
    "Below is a long archive. Some entries state: The archive entry for <word> carries the number "
    "<number>. Report EVERY such entry exactly once, each on its own line, in the form "
    "<word> => <number>. Produce {n} lines. Do not omit entries, do not invent entries, do not "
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


def build_haystack(needles, story_paras, body_chars):
    """Plant needles at their corpus positions inside story paragraphs.

    Mirrors test_needles.build_haystack's walk so filler density and needle-region length behave the
    same as the legacy arms; the only difference is that positions come from the corpus (already a
    seeded permutation) instead of (i + rand)/n.
    """
    lines = [f"The archive entry for {x['word']} carries the number {x['value']}." for x in needles]
    ordered = sorted(range(len(needles)), key=lambda i: needles[i]["pos"])
    embed_at = [needles[i]["pos"] for i in ordered]
    nl_chars = sum(len(x) for x in lines)
    body_budget = max(1000, body_chars - nl_chars)

    out = []
    chars = 0
    ptr = 0
    pi = 0
    n_paras = len(story_paras)
    guard = 0
    while ptr < len(ordered) and chars < body_budget:
        frac = chars / body_budget
        while ptr < len(ordered) and frac >= embed_at[ptr]:
            seg = lines[ordered[ptr]]
            out.append(seg)
            chars += len(seg) + 2
            ptr += 1
        if ptr >= len(ordered) or chars >= body_budget:
            break
        out.append(story_paras[pi % n_paras])
        pi += 1
        chars += len(story_paras[pi - 1]) + 2   # filler MUST advance the budget, or needles all
        guard += 1                               # land in the tail remainder (caught in selftest)
        if guard > 4_000_000:
            break
    while ptr < len(ordered):
        out.append(lines[ordered[ptr]])
        ptr += 1

    hay = "\n\n".join(out)
    # distribution receipt
    nlset = set(lines)
    pos, run = [], 0
    for seg in out:
        if seg in nlset:
            pos.append(run / max(1, len(hay)))
        run += len(seg) + 2
    gaps = [b - a for a, b in zip(pos, pos[1:])] if len(pos) >= 2 else [0.0]
    receipt = {
        "first": pos[0] if pos else 0.0,
        "last": pos[-1] if pos else 0.0,
        "gap_mean": sum(gaps) / len(gaps),
        "gap_max": max(gaps),
        "gap_min": min(gaps),
        "hay_chars": len(hay),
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
    req = urllib.request.Request(
        base_url.rstrip("/") + "/tokenize",
        data=json.dumps({"model": model, "prompt": text}).encode(),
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
    """Set of needle words CORRECTLY answered (<word> => <value>) in one text stream."""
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
    if args.thinking == "off":
        payload["thinking"] = False

    st = None
    if not args.no_stream:
        # Streaming is how the timing is taken: ttft must come from the wire,
        # not be faked as round-trip time (qc_stream is the proven style).
        try:
            st = stream_chat(args.base_url, args.api_key, args.model, None,
                             payload=payload, timeout=args.timeout)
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
    if finish == "length":
        print(f"INVALID_TRUNCATED {tag}: completion hit max_tokens={budget} "
              f"(completion_tokens={usage.get('completion_tokens')}, "
              f"reasoning_chars={len(reason)}); raise --per-line-allow above "
              f"{len(needles)}*100 -- refusing to score a truncated answer", flush=True)
        return 5, {"arm": arm_i, "fatal": "truncated"}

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
    print(f"VERDICT {g['verdict']}", flush=True)
    return (0 if g["verdict"] == "PASS" else 1), {"arm": arm_i, "grade": g, "timing": timing}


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
                    help="write the built haystack+ask here and exit (for `corpus-gen prove`)")
    ap.add_argument("--body-chars", type=int, default=1_720_000,
                    help="filler size; tune so prompt tokens match the legacy arm (~492k)")
    ap.add_argument("--timeout", type=float, default=4000.0)
    ap.add_argument("--thinking", default="on", choices=["on", "off"],
                    help="normal operating condition is thinking on")
    ap.add_argument("--out-prefix", required=True, help="artifact basename (no extension)")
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
    if args.list_tests:
        print(json.dumps(NAMED_TESTS, indent=2))
        sys.exit(0)
    if bool(args.corpus) == bool(args.test):
        raise SystemExit("FATAL: pass exactly one of --corpus (ad hoc) / --test (registered "
                         "named test); --list-tests shows the registry")
    if args.test:
        corpus_path, expected_sha, _meta = resolve_named_test(args.test)
        # Gate the bytes BEFORE running: arms are only comparable if the corpus
        # is provably the vendored one.
        corpus_sha = verify_corpus_sha(corpus_path, expected_sha)
    else:
        corpus_path = args.corpus
        corpus_sha = None
        for _t in NAMED_TESTS.values():
            if os.path.basename(corpus_path) == _t["corpus"]:
                corpus_sha = verify_corpus_sha(corpus_path, _t["sha256"])
                break
        if corpus_sha is None:
            print(f"WARN: ad hoc corpus {os.path.basename(corpus_path)} is not in the named "
                  f"registry -- no sha gate; results are not comparable to the named arms",
                  flush=True)

    corpus = load_corpus(corpus_path)
    needles = corpus["needles"]
    print(f"corpus: n={len(needles)} params={corpus.get('params')} "
          f"sha_source={os.path.basename(corpus_path)} sha256={corpus_sha}", flush=True)

    story = load_story()
    hay, receipt = build_haystack(needles, story, args.body_chars)
    print(f"haystack: {receipt}", flush=True)

    prompt = hay + "\n\n" + ASK_TEMPLATE.format(n=len(needles)) + "\n"

    if args.dump_document:
        # Proven offline by corpus-gen prove; no engine call needed, so this works while the lane is
        # still loading weights.
        with open(args.dump_document, "w", encoding="utf-8") as f:
            f.write(prompt)
        print(f"dumped document: {args.dump_document} ({len(prompt)} chars)", flush=True)
        if args.dry_run:
            sys.exit(0)

    # Same output reservation as the legacy harness: min(n * PER_LINE_ALLOW, ctx - prompt - margin).
    est = count_tokens(args.base_url, args.model, prompt, api_key=args.api_key)
    room = int(args.ctx - est - args.out_margin)
    budget = min(len(needles) * args.per_line_allow, room)
    if args.max_tokens > 0:
        budget = min(args.max_tokens, budget)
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

    records = []
    first_nonzero = 0
    for i in range(args.repeats):
        base = args.out_prefix if args.repeats == 1 else f"{args.out_prefix}.arm{i}"
        if args.repeats > 1:
            print(f"\n----- {args.test or os.path.basename(corpus_path)}: "
                  f"ARM {i}/{args.repeats - 1} -----", flush=True)
        code, rec = run_arm(args, prompt, needles, budget, base, i, args.repeats)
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
          f"{args.repeats} arms, T={args.temperature}, thinking={args.thinking}):", flush=True)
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
    overall = "PASS" if first_nonzero == 0 else "FAIL"
    print(f"OVERALL VERDICT {overall}", flush=True)

    summary = {"suite": "needles-v2",
               "test": args.test or os.path.basename(corpus_path),
               "ok": first_nonzero == 0,
               "model": args.model, "base_url": args.base_url,
               "temperature": args.temperature, "seed": args.seed,
               "thinking": args.thinking,
               "n_arms": args.repeats,
               "arms": [arm_record_out(r) for r in records],
               "pp_tps_stats": pp_stats,
               "tg_tps_stats": tg_stats,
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
               "arm": arm_record_out(rec)}
    with open(args.save_result, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved: " + args.save_result, flush=True)


if __name__ == "__main__":
    main()
