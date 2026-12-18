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

Pass criterion is strict: zero absent, zero wrong-value, zero fabricated, zero duplicates.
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
from qc_common import build_chat_payload  # the ONE request-body builder  # noqa: E402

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
    grader is blind to something, or usage is lying. Fail loudly."""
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
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="0 = use the legacy reservation min(n*per-line-allow, ctx-prompt-margin)")
    ap.add_argument("--ctx", type=int, default=1_048_576, help="served context window")
    ap.add_argument("--per-line-allow", type=int, default=40,
                    help="tokens reserved per needle line (test_needles.PER_LINE_ALLOW)")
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
    ap.add_argument("--no-stream", action="store_true", default=True)
    args = ap.parse_args()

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
    if est + budget > args.ctx:
        # Hard rule: never answer from a truncated prompt. Fail loudly instead.
        raise SystemExit(f"FATAL: prompt {est} + budget {budget} exceeds ctx {args.ctx}; "
                         f"lower --body-chars")
    if budget < 32768:
        # Standing rule: budgets below 32768 return empty content while thinking is on.
        raise SystemExit(f"FATAL: completion budget {budget} < 32768; thinking models return empty "
                         f"content at small budgets -- raise --per-line-allow or lower --body-chars")
    if args.dry_run:
        print(f"DRY_RUN ok: body_chars={args.body_chars} -> prompt_tokens={est}", flush=True)
        sys.exit(0)

    # ONE builder (qc_common.build_chat_payload): temperature is forwarded from
    # the caller UNCONDITIONALLY -- the historical incident was a runner that
    # never passed it while the client default of 1.0 silently governed every
    # 'operating condition' claim. Seed is sent only when explicitly asked for.
    payload = build_chat_payload(args.model, [{"role": "user", "content": prompt}],
                                 temperature=args.temperature, max_tokens=budget,
                                 seed=args.seed, stream=False)
    if args.thinking == "off":
        payload["thinking"] = False

    t0 = time.time()
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            body = json.loads(r.read().decode())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
        reader = getattr(e, "read", None)
        detail = ""
        if callable(reader):
            try:
                detail = reader().decode()[:600]
            except Exception:
                detail = ""
        print(f"REQUEST_FAILED: {type(e).__name__}: {e} {detail}", flush=True)
        sys.exit(3)
    el = time.time() - t0

    choice = body["choices"][0]
    msg = choice.get("message", {}) or {}
    ans = msg.get("content") or ""
    # Read BOTH reasoning keys (qc_common.chat reads both): a stack that folds
    # CoT into 'reasoning' must not become invisible to the accounting guard or
    # the persisted artifacts -- that invisibility IS the grader blind spot.
    reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = body.get("usage", {})
    base = args.out_prefix
    # Persist the RAW assistant text BEFORE any early exit. The N1-N5 arms saved
    # only grades and their verdict became unprovable; content, reasoning and
    # the full raw response are all kept even when a later check refuses to
    # score (truncated/empty/accounting-mismatch), so the postmortem never has
    # to guess what the engine actually said. The reasoning file is written even
    # when empty so 'absent' and 'empty' stay distinguishable.
    with open(base + ".answer.txt", "w", encoding="utf-8") as f:
        f.write(ans)
    with open(base + ".reasoning.txt", "w", encoding="utf-8") as f:
        f.write(reason)
    with open(base + ".raw.json", "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False)
    if not ans.strip():
        print(f"EMPTY_CONTENT: finish={choice.get('finish_reason')} "
              f"reasoning_chars={len(reason)} elapsed={el:.0f}s -- raise --max-tokens", flush=True)
        sys.exit(4)

    # A truncated generation is NOT a measurement. V1 (empty answer, whole budget spent thinking) and
    # V2 (1239/2048 with failures confined to deciles 6-9 in document order) were both instrument
    # failures at the legacy n*40 budget; scoring them would have looked like a model defect.
    if choice.get("finish_reason") == "length":
        print(f"INVALID_TRUNCATED: completion hit max_tokens={budget} "
              f"(completion_tokens={body.get('usage', {}).get('completion_tokens')}, "
              f"reasoning_chars={len(reason)}); raise --per-line-allow above "
              f"{len(needles)}*100 -- refusing to score a truncated answer", flush=True)
        sys.exit(5)

    # Grader-blind-spot gate (2026-12-17): the tokenized assistant text must
    # account for usage.completion_tokens. An older grader that read only
    # 'content' reported 10,555 tokens on a request that consumed 98,223 -- the
    # grade looked plausible while 88% of the generation was invisible to it.
    # Divergence > 20% voids the measurement; loud, never silent.
    try:
        parsed_tokens = (count_tokens(args.base_url, args.model, ans, api_key=args.api_key,
                                      timeout=min(args.timeout, 120.0)) if ans else 0)
        parsed_tokens += (count_tokens(args.base_url, args.model, reason, api_key=args.api_key,
                                       timeout=min(args.timeout, 120.0)) if reason else 0)
        tok_method = "tokenize"
    except Exception as e:
        # /tokenize unavailable (some gateways drop it): coarse estimate, marked as such.
        parsed_tokens = len(ans) // 4 + len(reason) // 4
        tok_method = f"chars/4-fallback({type(e).__name__})"
    acc = check_token_accounting(parsed_tokens, usage.get("completion_tokens"))
    acc["method"] = tok_method
    if not acc["ok"]:
        print(f"TOKEN_ACCOUNTING_MISMATCH: tokenized assistant text = {acc['parsed_tokens']} "
              f"tokens ({tok_method}) but usage.completion_tokens = {acc['completion_tokens']} "
              f"-- divergence {acc['divergence']:.1%} > {acc['tolerance']:.0%}. The grader "
              f"cannot account for what the engine says it generated (same blind spot as the "
              f"10,555-vs-98,223 arm). Raw text was persisted to {base}.answer.txt / "
              f".reasoning.txt / .raw.json BEFORE this failure; refusing to score.", flush=True)
        sys.exit(6)

    g = grade(ans, needles)
    g.update({
        "elapsed_s": round(el, 1),
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "temperature": args.temperature,
        "thinking": args.thinking,
        "corpus_sha_local": os.path.basename(corpus_path),
        "test": args.test,
        "corpus": os.path.basename(corpus_path),
        "corpus_sha256": corpus_sha,
        "answer_sha256": sha256_text(ans),
        "reasoning_sha256": sha256_text(reason),
        "artifacts": {"content": base + ".answer.txt", "reasoning": base + ".reasoning.txt",
                      "raw": base + ".raw.json", "grade": base + ".grade.json"},
        "token_accounting": acc,
        "haystack": receipt,
        "out_tokens_approx": len(ans) // 4,
    })
    # miss-rate tables: token-length bins only make sense for the token-stratified
    # codeword corpus (needles carry an engine `tokens` field); decile tables with
    # denominators are reported for every registered run.
    if any("tokens" in x for x in needles):
        g["token_length_bins"] = token_length_bins(needles, g)
    g["position_deciles"] = position_decile_table(needles, g)
    with open(base + ".grade.json", "w", encoding="utf-8") as f:
        json.dump(g, f, indent=2)

    print(f"strict_recall={g['strict_recall']}/{g['n_expected']} parsed={g['n_parsed']} "
          f"absent={len(g['absent'])} wrong_value={len(g['wrong_value'])} "
          f"fabricated={len(g['fabricated'])} dups={g['duplicates']} "
          f"finish={g['finish_reason']} elapsed={g['elapsed_s']}s "
          f"prompt_tokens={usage.get('prompt_tokens')} completion_tokens={usage.get('completion_tokens')} "
          f"token_accounting={acc['status']}", flush=True)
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
    if args.save_result:
        summary = {"suite": "needles-v2",
                   "test": args.test or os.path.basename(corpus_path),
                   "ok": g["verdict"] == "PASS",
                   "model": args.model, "base_url": args.base_url,
                   "temperature": args.temperature, "seed": args.seed,
                   "thinking": args.thinking,
                   "grade": {k: v for k, v in g.items() if k != "parsed"}}
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("saved: " + args.save_result, flush=True)
    sys.exit(0 if g["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
