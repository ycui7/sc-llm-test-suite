#!/usr/bin/env python3
"""Temperature-0 consistency probe (added 2026-12-17).

Builds a ~32768-token prompt (body_chars calibrated against the engine's
/v1/tokenize; the run ABORTS unless final prompt_tokens land within 32768
+/-3%), sends the identical bytes 3 times at temperature=0 with thinking
enabled and max_tokens >= 4096, and PASSES only if all three responses match
EXACTLY: sha256 of the full returned content and sha256 of the full
reasoning_content, compared per repeat against the first. Token counts are
recorded per repeat but carry zero decision weight — identical
completion_tokens with different bytes is precisely the blind spot that made
an older grader report 10,555 tokens on a 98,223-token request.

Artifacts: <out-prefix>.repeat<i>.content.txt / .reasoning.txt / .raw.json
plus <out-prefix>.consistency.json (hashes, completion tokens, verdict).

Read NOTES.md before quoting this verdict as 'deterministic': temperature=0
is GREEDY decoding, not deterministic inference.
"""
import argparse
import json
import os
import sys
import time

from qc_common import openai_base, http_json, build_chat_payload  # noqa: E402
from qc_consistency import (TARGET_TOKENS, TOL_FRAC, MIN_REPEATS, MIN_MAX_TOKENS,
                            calibrate_body_chars, build_consistency_prompt,
                            consistency_decision, sha256_text)  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=os.environ.get("QC_BASE_URL", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY"),
                    help="bearer token (house rule: chmod-600 file, e.g. ~/.config/qc/apikey)")
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS,
                    help="prompt size to calibrate to (default 32768)")
    ap.add_argument("--tol-frac", type=float, default=TOL_FRAC,
                    help="calibration band as a fraction (default 0.03 = +/-3%%)")
    ap.add_argument("--repeats", type=int, default=3,
                    help="number of identical sends (spec bar: 3)")
    ap.add_argument("--max-tokens", type=int, default=8192,
                    help="output budget incl. reasoning; hard floor 4096 (spec)")
    ap.add_argument("--seed", type=int, default=42,
                    help="exact per-request seed (default 42). A determinism claim "
                         "requires it; see NOTES.md.")
    ap.add_argument("--no-seed", action="store_true",
                    help="send no seed field (weakens the claim to 'temperature 0 "
                         "agreement'; do not quote the verdict as determinism)")
    ap.add_argument("--prompt-seed", type=int, default=5150,
                    help="seed for the pinned prompt word sequence")
    ap.add_argument("--thinking", default="on", choices=["on", "off"],
                    help="spec condition is thinking ON (on == key absent, "
                         "mirroring test_needles_v2's convention)")
    ap.add_argument("--body-chars", type=int, default=0,
                    help="initial calibration guess (0 = target*4)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out-prefix", required=True, help="artifact basename (no extension)")
    ap.add_argument("--save-result", default=None,
                    help="write JSON summary to this path")
    args = ap.parse_args()

    if args.max_tokens < MIN_MAX_TOKENS:
        raise SystemExit(f"FATAL: --max-tokens {args.max_tokens} < {MIN_MAX_TOKENS}: "
                         f"thinking models return empty content at small budgets "
                         f"(standing suite rule)")
    if args.repeats < MIN_REPEATS:
        raise SystemExit(f"FATAL: --repeats {args.repeats} < {MIN_REPEATS}: the bar is "
                         f"three identical sends")
    seed = None if args.no_seed else args.seed

    # ---- calibrate body_chars against the engine tokenizer (one decision,
    # one place: qc_consistency.calibrate_body_chars)
    state = {}

    def measure(chars):
        prompt_try, meta = build_consistency_prompt(chars, seed=args.prompt_seed)
        resp = http_json(args.base_url, "/tokenize", args.api_key,
                         {"model": args.model, "prompt": prompt_try},
                         timeout=min(args.timeout, 300.0))
        state["prompt"], state["meta"] = prompt_try, meta
        return resp["count"]

    cal = calibrate_body_chars(measure, target=args.target_tokens,
                               tol_frac=args.tol_frac,
                               initial=args.body_chars or None)
    prompt = state.get("prompt", "")
    print(f"calibration: body_chars={cal['body_chars']} prompt_tokens={cal['prompt_tokens']} "
          f"target={args.target_tokens} band=+/-{args.tol_frac:.0%} iters={cal['iters']} "
          f"ok={cal['ok']}", flush=True)
    if not cal["ok"]:
        # The +/-3% band is a stated requirement: measuring outside it is an
        # instrument failure, not a result. Refuse to run the repeats.
        raise SystemExit(f"FATAL: could not calibrate prompt to within +/-{args.tol_frac:.0%} "
                         f"of {args.target_tokens} tokens (last measurement "
                         f"{cal['prompt_tokens']}); fix the tokenizer endpoint or "
                         f"adjust --target-tokens, do not quote an out-of-band prompt")
    meta = state["meta"]
    print(f"prompt: {meta['n_words']} words, window {meta['ask_start']}..{meta['ask_end']}, "
          f"{len(prompt)} chars, prompt_seed={args.prompt_seed}", flush=True)

    # ---- send the identical bytes N times at temperature 0
    repeats = []
    for i in range(args.repeats):
        # build_chat_payload is the ONE request-body builder: temperature goes
        # on the wire unconditionally (0.0 included -- the drop-by-truthiness
        # bug class), seed only because this probe is a determinism claim.
        payload = build_chat_payload(args.model,
                                     [{"role": "user", "content": prompt}],
                                     temperature=0.0, max_tokens=args.max_tokens,
                                     seed=seed, stream=False)
        if args.thinking == "off":
            payload["thinking"] = False
        t0 = time.monotonic()
        resp = http_json(args.base_url, "/chat/completions", args.api_key,
                         payload, timeout=args.timeout)
        el = time.monotonic() - t0
        try:
            choice = resp["choices"][0]
            msg = choice.get("message", {}) or {}
        except (KeyError, IndexError, TypeError):
            raise SystemExit("FATAL: bad response shape: " + json.dumps(resp)[:400])
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = resp.get("usage", {}) or {}
        # persist raw text first: the verdict must stay provable (N1-N5 rule)
        with open(f"{args.out_prefix}.repeat{i}.content.txt", "w", encoding="utf-8") as f:
            f.write(content)
        with open(f"{args.out_prefix}.repeat{i}.reasoning.txt", "w", encoding="utf-8") as f:
            f.write(reasoning)
        with open(f"{args.out_prefix}.repeat{i}.raw.json", "w", encoding="utf-8") as f:
            json.dump(resp, f, ensure_ascii=False)
        repeats.append({"index": i, "content": content, "reasoning": reasoning,
                        "usage": usage, "finish": choice.get("finish_reason"),
                        "elapsed_s": round(el, 1)})
        print(f"repeat {i}: finish={choice.get('finish_reason')} "
              f"content_chars={len(content)} reasoning_chars={len(reasoning)} "
              f"completion_tokens={usage.get('completion_tokens')} elapsed={el:.0f}s",
              flush=True)

    # ---- verdict rests on byte hashes of both streams, never on token counts
    d = consistency_decision(repeats)
    for pr, r in zip(d["per_repeat"], repeats):
        pr["finish"] = r["finish"]
        pr["elapsed_s"] = r["elapsed_s"]
    result = {
        "test": "temperature-0-consistency",
        "model": args.model, "base_url": args.base_url,
        "verdict": d["verdict"], "reason": d["reason"], "basis": d["basis"],
        "n_identical_to_first": d["n_identical_to_first"],
        "identical_to_first": d["identical_to_first"],
        "per_repeat": d["per_repeat"],
        "repeats": args.repeats,
        "temperature": 0.0, "seed": seed, "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "target_tokens": args.target_tokens, "tol_frac": args.tol_frac,
        "prompt_tokens": cal["prompt_tokens"], "body_chars": cal["body_chars"],
        "calibration_iters": cal["iters"],
        "prompt_meta": {k: v for k, v in meta.items() if k != "ask_words"},
        "prompt_sha256": sha256_text(prompt),
        "note": "temperature=0 is greedy decoding, NOT deterministic inference -- see NOTES.md",
    }
    print("\nrepeat | content sha256 | reasoning sha256 | completion_tokens", flush=True)
    for pr in d["per_repeat"]:
        print(f"  {pr['index']}    | {pr['content_sha256'][:16]}... | "
              f"{pr['reasoning_sha256'][:16]}... | {pr['completion_tokens']}", flush=True)
    print(f"identical to first: {d['n_identical_to_first']}/{args.repeats} "
          f"(basis: {d['basis']})", flush=True)
    with open(args.out_prefix + ".consistency.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved: " + args.out_prefix + ".consistency.json", flush=True)
    if args.save_result:
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("saved: " + args.save_result, flush=True)
    print(f"VERDICT {d['verdict']}  ({d['reason']})", flush=True)
    sys.exit(0 if d["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
