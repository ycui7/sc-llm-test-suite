"""Pure helpers for test_consistency.py (boundary discipline: endpoint I/O
stays in the script, the business logic is here and is fixture-testable).

Domain glossary:
  * repeat        — one send of the SAME pinned prompt at temperature=0.
  * identical     — sha256(bytes) of BOTH the returned content and the returned
                    reasoning_content equal the first repeat's. Nothing else
                    (not token counts, not semantics) counts as identical.
  * calibration   — body_chars tuned via the engine's /v1/tokenize until the
                    prompt measures target +/-3%.
"""
import hashlib
import random

from qc_common import PROBE_MIN_MAX_TOKENS  # noqa: E402  (same repo, stdlib-only)

TARGET_TOKENS = 32_768
TOL_FRAC = 0.03            # the band is the requirement: 32768 +/-3%
MIN_REPEATS = 3
# Standing owner rule (2026-12-18): model-verification probes ALWAYS use
# max_tokens >= 32768. The consistency probe is probe-class: it is the T=0
# determinism gate, and an arm whose budget was eaten by thinking grades
# nothing. qc_common.PROBE_MIN_MAX_TOKENS is the single source of truth.
MIN_MAX_TOKENS = PROBE_MIN_MAX_TOKENS
MAX_BODY_CHARS_CAP = 40_000_000   # runaway guard for the proportional loop

# plain lowercase words; nothing that could be read as instruction or secret
WORDLIST = """
anchor amber anvil arbor atlas aspen azure badger basalt beacon birch bison
bramble breeze bridge bristle bronze bureau cinder citrus cobalt copper coral
crystal dahlia delta dewdrop diamond diver dolomite dune eclipse ember engine
equinox fable falcon fern fjord flint forest fossil fountain frost garnet
glacier gorse granite harbor hazel heron hollow iceberg inlay ivory jasper
juniper kettle kiln lantern larch lava lighthouse linen lapis maple marble
meadow mesa meteor millet mine mint motif mottle nautilus nimbus oak obsidian
onyx orchard otter oxbow palm pebble pelican pepper pine plateau prism prairie
quarry quartz quiver raft raven reef ridge river robin saffron sage sandbar
sable sapling summit sunset tableau talon tamarind tapir thistle timber tidal
topaz tor tower tundra umber valley velvet vireo walnut waterfall willow
yarrow zenith zephyr
""".split()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def calibrate_body_chars(measure, target=TARGET_TOKENS, tol_frac=TOL_FRAC,
                         initial=None, max_iters=12, chars_per_token0=4.0):
    """Fixed-point calibration of a body size against the engine tokenizer.

    measure(body_chars) -> prompt_tokens (the caller wires this to
    /v1/tokenize). Proportional iteration converges in a couple of steps
    because the chars/token ratio is locally stable. Returns
    {ok, body_chars, prompt_tokens, iters, target, tol_frac}. ok=True ONLY if
    the last measurement is inside target*(1 +/- tol_frac); never claims
    success on a number outside the band (the +/-3% requirement is a gate,
    not an aspiration).
    """
    chars = int(initial) if initial else int(target * chars_per_token0)
    tokens = None
    iters = 0
    while iters < max_iters:
        iters += 1
        tokens = measure(chars)
        if tokens is None or tokens < 0:
            break
        if tokens > 0 and abs(tokens - target) <= tol_frac * target:
            return {"ok": True, "body_chars": chars, "prompt_tokens": tokens,
                    "iters": iters, "target": target, "tol_frac": tol_frac}
        if tokens == 0:
            break
        chars = max(64, int(round(chars * target / tokens)))
        if chars > MAX_BODY_CHARS_CAP:
            break
    return {"ok": False, "body_chars": chars, "prompt_tokens": tokens,
            "iters": iters, "target": target, "tol_frac": tol_frac}


def build_consistency_prompt(body_chars, seed=5150, window_len=200):
    """Pinned prompt for the determinism probe: a seeded word sequence long
    enough to be ~body_chars, plus a task with a single byte-exact answer
    (recite the LAST `window_len` positions). The window is anchored to the
    end of the sequence -- pinning it to an absolute position would put a hard
    floor under the prompt size and break calibration for small targets
    (observed: the proportional loop collapsed to body_chars=64 chasing a
    floor it could never shrink past). Deterministic in (body_chars, seed) so
    all three repeats -- and any future rerun -- see the same bytes.

    Returns (prompt, meta) where meta carries the window for post-hoc checks.
    """
    rng = random.Random(seed)
    words = []
    chars = 0
    while chars < body_chars:
        w = rng.choice(WORDLIST)
        words.append(w)
        chars += len(w) + 1
    # the window must be a real slice of a longer sequence, not the whole prompt
    needed = window_len + 50
    while len(words) < needed:
        w = rng.choice(WORDLIST)
        words.append(w)
        chars += len(w) + 1
    n = len(words)
    ws = n - window_len + 1
    we = n
    ask_words = words[ws - 1:we]
    seq = " ".join(words)
    prompt = (
        "You are given a long sequence of space-separated words generated for a "
        "consistency probe. Read the whole sequence carefully; a later instruction "
        "asks for one specific window of positions.\n\n"
        "SEQUENCE:\n" + seq + "\n\n"
        f"TASK: Reproduce EXACTLY the words at positions {ws} through {we} "
        "(1-indexed) of the sequence above, one word per line, each formatted as "
        f"<position>: <word> (for example '{ws}: {ask_words[0]}'). "
        "Output only those lines and nothing else."
    )
    return prompt, {"n_words": n, "ask_start": ws, "ask_end": we,
                    "ask_words": ask_words, "body_chars": body_chars,
                    "prompt_seed": seed}


def consistency_decision(repeats):
    """The verdict, resting ONLY on byte hashes of the full returned text.

    repeats: list of {"content": str, "reasoning": str, "usage": dict} in send
    order. Records sha256(content) and sha256(reasoning) per repeat plus
    usage.completion_tokens. PASS requires >= MIN_REPEATS repeats, non-empty
    content on at least one repeat (three identical EMPTY answers are a
    vacuous match, not determinism -- standing house rule that empty content
    under thinking means the instrument failed), and every repeat identical to
    the first on BOTH streams. Token counts are recorded but carry zero
    decision weight: same completion_tokens with different bytes must FAIL
    (that is the exact blind-spot class this suite keeps hitting).
    """
    per = []
    for i, r in enumerate(repeats):
        c = r.get("content") or ""
        re_ = r.get("reasoning") or ""
        usage = r.get("usage") or {}
        per.append({"index": i,
                    "content_sha256": sha256_text(c),
                    "reasoning_sha256": sha256_text(re_),
                    "content_chars": len(c),
                    "reasoning_chars": len(re_),
                    "completion_tokens": usage.get("completion_tokens")})
    if not per:
        return {"verdict": "FAIL", "reason": "no repeats recorded",
                "per_repeat": [], "identical_to_first": [],
                "n_identical_to_first": 0, "basis": "sha256 of full content and reasoning bytes"}
    first = per[0]
    identical = [p["content_sha256"] == first["content_sha256"]
                 and p["reasoning_sha256"] == first["reasoning_sha256"]
                 for p in per]
    n_ident = sum(identical)
    if len(per) < MIN_REPEATS:
        return {"verdict": "FAIL", "reason": f"only {len(per)} repeats (< {MIN_REPEATS})",
                "per_repeat": per, "identical_to_first": identical,
                "n_identical_to_first": n_ident,
                "basis": "sha256 of full content and reasoning bytes"}
    if all(p["content_chars"] == 0 for p in per):
        return {"verdict": "FAIL",
                "reason": "vacuous match: every repeat returned empty content "
                          "(thinking ate the budget or the engine folded the answer "
                          "somewhere the client cannot see) -- raise --max-tokens",
                "per_repeat": per, "identical_to_first": identical,
                "n_identical_to_first": n_ident,
                "basis": "sha256 of full content and reasoning bytes"}
    if n_ident == len(per):
        return {"verdict": "PASS",
                "reason": f"all {len(per)} repeats byte-identical on content and reasoning",
                "per_repeat": per, "identical_to_first": identical,
                "n_identical_to_first": n_ident,
                "basis": "sha256 of full content and reasoning bytes"}
    diff = [p["index"] for p, same in zip(per, identical) if not same]
    return {"verdict": "FAIL",
            "reason": f"repeats {diff} differ from repeat 0 by byte hash "
                      f"(token counts recorded per repeat but carry no decision weight)",
            "per_repeat": per, "identical_to_first": identical,
            "n_identical_to_first": n_ident,
            "basis": "sha256 of full content and reasoning bytes"}
