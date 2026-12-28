#!/usr/bin/env python3
"""Temperature-0 consistency probe (added 2026-12-17).

Builds a ~32768-token prompt (body_chars calibrated against the engine's
/v1/tokenize; the run ABORTS unless final prompt_tokens land within 32768
+/-3%), sends the identical bytes 3 times at temperature=0 with thinking
enabled and max_tokens >= 32768 (probe-class hard floor, owner rule 2026-12-18:
thinking models spend tiny budgets entirely on reasoning and return empty
content). When EVERY repeat is empty (thinking spent the whole budget), the
harness retries the same prompt at a doubled budget, bounded by --escalate-cap,
keeping the earlier attempt's text under .budget<N>.repeat<i>.* artifacts; it
PASSES only if all three responses of the final attempt match EXACTLY: sha256 of the full returned content and sha256 of the full
reasoning_content, compared per repeat against the first. Token counts are
recorded per repeat but carry zero decision weight — identical
completion_tokens with different bytes is precisely the blind spot that made
an older grader report 10,555 tokens on a 98,223-token request.

Artifacts: <out-prefix>.repeat<i>.content.txt / .reasoning.txt / .raw.json
plus <out-prefix>.consistency.json (hashes, completion tokens, verdict, and
per-repeat pp/tg timing with the raw timers: the repeat is streamed by default
so ttft is measured, not assumed; --no-stream falls back to round-trip only).

Read NOTES.md before quoting this verdict as 'deterministic': temperature=0
is GREEDY decoding, not deterministic inference.
"""
import argparse
import json
import os
import sys
import time

from qc_common import (openai_base, http_json, build_chat_payload,        # noqa: E402
                       lane_running_requests, wait_lane_idle, numeric_summary,
                       build_timing, timing_line, require_probe_budget,
                       tokenize_count, sampling_temperature_floor)
from qc_stream import stream_chat, StreamStall  # noqa: E402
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
    ap.add_argument("--max-tokens", type=int, default=32768,
                    help="output budget incl. reasoning; hard floor 32768 "
                         "(probe-class owner rule, enforced in code)")
    ap.add_argument("--no-budget-escalate", action="store_true", default=False,
                    help="disable the capability-aware retry: when every repeat "
                         "returns empty content (thinking spent the whole budget), "
                         "re-send the same prompt at a doubled budget (bounded by "
                         "--escalate-cap). Default: escalation ON.")
    ap.add_argument("--escalate-cap", type=int, default=131072,
                    help="upper bound for the auto-escalated output budget "
                         "(default 131072 = 2 doublings from 32768)")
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
    ap.add_argument("--no-stream", action="store_true", default=False,
                    help="legacy non-streaming repeat: no ttft observable, pp/tg are null "
                         "(streaming is the default BECAUSE it is how timing is taken)")
    ap.add_argument("--idle-timeout", type=float, default=3600.0,
                    help="max seconds to wait for tensorfold:num_requests_running==0 before "
                         "aborting the run (LANE_BUSY_TIMEOUT); the lane is never killed")
    ap.add_argument("--idle-poll", type=float, default=15.0,
                    help="seconds between /metrics re-checks while waiting for an idle lane")
    ap.add_argument("--no-idle-gate", action="store_true",
                    help="skip the busy-gauge gate (gateways without /metrics; timings then "
                         "carry lane_running=unknown and are not provable idle)")
    args = ap.parse_args()

    require_probe_budget(args.max_tokens, "test_consistency (probe-class)")
    if args.repeats < MIN_REPEATS:
        raise SystemExit(f"FATAL: --repeats {args.repeats} < {MIN_REPEATS}: the bar is "
                         f"three identical sends")
    seed = None if args.no_seed else args.seed

    # ---- temperature=0 honor check (capability-aware). The test MUST send
    # temperature 0.0; an engine that advertises a floor > 0 clamps it and the
    # T=0 condition is NOT met. Flag, send nothing, and fail loudly.
    temp_floor = sampling_temperature_floor(args.base_url, args.api_key, args.model)
    if temp_floor is not None:
        print(f"temperature: auto-set 0.0; engine advertises min={temp_floor} "
              f"(/v1/models sampling_ranges)", flush=True)
    if temp_floor is not None and temp_floor > 0.0:
        flagged = {
            "test": "temperature-0-consistency",
            "model": args.model, "base_url": args.base_url,
            "verdict": "FAIL",
            "flagged": True,
            "flag": "ENGINE-DOES-NOT-HONOR-TEMPERATURE-0",
            "reason": (f"engine advertises temperature min {temp_floor} via /v1/models "
                       f"(sampling_ranges); temperature=0 cannot be honored -- the T=0 "
                       f"consistency condition cannot be evaluated (client auto-sets "
                       f"0.0, engine samples at >= {temp_floor})"),
            "engine_temperature_min": temp_floor,
            "temperature_requested": 0.0,
            "temperature_honored": False,
            "temperature_source": "/v1/models sampling_ranges.temperature.min",
        }
        print(f"FLAG ENGINE-DOES-NOT-HONOR-TEMPERATURE-0: engine min={temp_floor}; "
              f"temperature=0 cannot be honored -- no repeats sent", flush=True)
        with open(args.out_prefix + ".consistency.json", "w", encoding="utf-8") as f:
            json.dump(flagged, f, indent=2)
        if args.save_result:
            with open(args.save_result, "w", encoding="utf-8") as f:
                json.dump(flagged, f, indent=2)
            print("saved: " + args.save_result, flush=True)
        print(f"VERDICT FAIL  ({flagged['reason']})", flush=True)
        sys.exit(3)

    # ---- calibrate body_chars against the engine tokenizer (one decision,
    # one place: qc_consistency.calibrate_body_chars)
    state = {}

    def measure(chars):
        prompt_try, meta = build_consistency_prompt(chars, seed=args.prompt_seed)
        resp_count = tokenize_count(args.base_url, args.model, prompt_try,
                                    timeout=min(args.timeout, 300.0),
                                    api_key=args.api_key)
        state["prompt"], state["meta"] = prompt_try, meta
        return resp_count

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

    # ---- send the identical bytes N times at temperature 0, each arm timed.
    # Timing is streaming (qc_stream is the suite's ONE timing style; the
    # recipe tools' exact.py/bench.py printed ttft the same way). --no-stream
    # restores the legacy round-trip-only request; pp/tg then stay null.
    # ---- send the identical bytes N times at temperature 0, each arm timed.
    # Streaming is the suite's ONE timing style; --no-stream restores the
    # legacy round-trip-only request (pp/tg then stay null).
    #
    # Budget escalation (capability-aware): a thinking model can spend the whole
    # budget in reasoning and return EMPTY content on every repeat ("vacuous
    # match"). The harness then re-sends the SAME prompt bytes at a doubled
    # budget (bounded by --escalate-cap) and keeps the earlier attempt's raw
    # text under .budget<N>.repeat<i>.* artifacts.
    def run_attempt(max_tokens):
        reps = []
        for i in range(args.repeats):
            # build_chat_payload is the ONE request-body builder: temperature goes
            # on the wire unconditionally (0.0 included -- the drop-by-truthiness
            # bug class), seed only because this probe is a determinism claim.
            payload = build_chat_payload(args.model,
                                         [{"role": "user", "content": prompt}],
                                         temperature=0.0, max_tokens=max_tokens,
                                         seed=seed, stream=not args.no_stream)
            if args.thinking == "off":
                payload["thinking"] = False

            # idle-lane gate before EVERY timed send (owner rule: a concurrent
            # measurement is worthless; wait and re-check, never kill anything)
            running_before, idle_state = None, "skipped"
            if not args.no_idle_gate:
                gate = wait_lane_idle(args.base_url, args.api_key,
                                      timeout=args.idle_timeout, poll_s=args.idle_poll)
                running_before, idle_state = gate["running"], gate["state"]
                if gate["state"] == "timeout":
                    raise SystemExit(
                        f"LANE_BUSY_TIMEOUT repeat {i}: tensorfold:num_requests_running="
                        f"{gate['running']:g} persisted {gate['waited_s']}s over {gate['polls']} "
                        f"polls; refusing to run the byte-exact gate on a non-idle lane "
                        f"(waiting, never killing anything)")
                if gate["state"] == "unknown":
                    print("WARN: /metrics or tensorfold:num_requests_running unavailable -- lane "
                          "idle UNKNOWN; timings will not be provable idle", flush=True)

            st = None
            if not args.no_stream:
                try:
                    st = stream_chat(args.base_url, args.api_key, args.model, None,
                                     payload=payload, timeout=args.timeout)
                except StreamStall as e:
                    p = e.partial
                    with open(f"{args.out_prefix}.repeat{i}.content.txt", "w",
                              encoding="utf-8") as f:
                        f.write(p.get("content", ""))
                    with open(f"{args.out_prefix}.repeat{i}.reasoning.txt", "w",
                              encoding="utf-8") as f:
                        f.write(p.get("reasoning", ""))
                    raise SystemExit(f"STREAM_STALL repeat {i}: {e} -- partial text persisted; "
                                     f"refusing to score a cut stream")
                except (Exception,) as e:  # noqa: BLE001 - transport failure = clean fail, not traceback
                    raise SystemExit(f"REQUEST_FAILED repeat {i}: {type(e).__name__}: {e}")
                content = st["content"]
                reasoning = st["reasoning"]
                usage = st["usage"] or {}
                finish = st["finish"]
                el = st["total_s"]
                raw_doc = {"object": "chat.completion(assembled-from-SSE)",
                           "choices": [{"message": {"content": content,
                                                    "reasoning_content": reasoning},
                                        "finish_reason": finish}],
                           "usage": usage,
                           "stream_telemetry": {k: st[k] for k in
                                                ("ttft_s", "total_s", "decode_s", "pp_tps",
                                                 "tg_tps", "n_chunks")}}
            else:
                t0 = time.monotonic()
                try:
                    resp = http_json(args.base_url, "/chat/completions", args.api_key,
                                     payload, timeout=args.timeout)
                except Exception as e:  # noqa: BLE001
                    raise SystemExit(f"REQUEST_FAILED repeat {i}: {type(e).__name__}: {e}")
                el = time.monotonic() - t0
                try:
                    choice = resp["choices"][0]
                    msg = choice.get("message", {}) or {}
                except (KeyError, IndexError, TypeError):
                    raise SystemExit("FATAL: bad response shape: " + json.dumps(resp)[:400])
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                usage = resp.get("usage", {}) or {}
                finish = choice.get("finish_reason")
                raw_doc = resp
            running_after = lane_running_requests(args.base_url, args.api_key) \
                if not args.no_idle_gate else None
            reasoning_tokens = ((usage.get("completion_tokens_details") or {})
                                .get("reasoning_tokens")
                                or (st.get("reasoning_tokens") if st else None))
            timing = build_timing(st, usage, el, running_before, running_after,
                                  reasoning_tokens,
                                  "usage.completion_tokens_details" if reasoning_tokens is not None
                                  else None)
            # persist raw text first: the verdict must stay provable (N1-N5 rule)
            with open(f"{args.out_prefix}.repeat{i}.content.txt", "w", encoding="utf-8") as f:
                f.write(content)
            with open(f"{args.out_prefix}.repeat{i}.reasoning.txt", "w", encoding="utf-8") as f:
                f.write(reasoning)
            with open(f"{args.out_prefix}.repeat{i}.raw.json", "w", encoding="utf-8") as f:
                json.dump(raw_doc, f, ensure_ascii=False)
            reps.append({"index": i, "content": content, "reasoning": reasoning,
                         "usage": usage, "finish": finish,
                         "elapsed_s": round(el, 1), "timing": timing,
                         "idle_gate": idle_state})
            print(f"repeat {i}: finish={finish} "
                  f"content_chars={len(content)} reasoning_chars={len(reasoning)} "
                  f"completion_tokens={usage.get('completion_tokens')} elapsed={el:.0f}s",
                  flush=True)
            print(timing_line(f"REPEAT {i}", timing), flush=True)
        return reps

    max_tokens = args.max_tokens
    attempts = []
    while True:
        repeats = run_attempt(max_tokens)
        d = consistency_decision(repeats)
        vacuous = all(pr["content_chars"] == 0 for pr in d["per_repeat"])
        attempts.append({
            "index": len(attempts), "max_tokens": max_tokens,
            "verdict": d["verdict"], "reason": d["reason"],
            "n_identical_to_first": d["n_identical_to_first"],
            "identical_to_first": d["identical_to_first"],
            "repeats": [{"index": pr["index"], "finish": r["finish"],
                         "content_chars": pr["content_chars"],
                         "reasoning_chars": pr["reasoning_chars"],
                         "completion_tokens": pr["completion_tokens"],
                         "elapsed_s": r["elapsed_s"]}
                        for pr, r in zip(d["per_repeat"], repeats)]})
        print(f"attempt {len(attempts) - 1}: max_tokens={max_tokens} "
              f"VERDICT {d['verdict']}  ({d['reason']})", flush=True)
        if d["verdict"] == "PASS":
            break
        if args.no_budget_escalate or not vacuous or max_tokens * 2 > args.escalate_cap:
            break
        # keep the empty-budget attempt's text under a budget-marked name
        for i in range(args.repeats):
            for ext in ("content.txt", "reasoning.txt", "raw.json"):
                srcp = f"{args.out_prefix}.repeat{i}.{ext}"
                dstp = f"{args.out_prefix}.budget{max_tokens}.repeat{i}.{ext}"
                if os.path.exists(srcp):
                    os.replace(srcp, dstp)
        max_tokens *= 2

    # ---- verdict rests on byte hashes of both streams, never on token counts
    for pr, r in zip(d["per_repeat"], repeats):
        pr["finish"] = r["finish"]
        pr["elapsed_s"] = r["elapsed_s"]
        pr["timing"] = r["timing"]
        pr["idle_gate"] = r["idle_gate"]
    result = {
        "test": "temperature-0-consistency",
        "model": args.model, "base_url": args.base_url,
        "verdict": d["verdict"], "reason": d["reason"], "basis": d["basis"],
        "n_identical_to_first": d["n_identical_to_first"],
        "identical_to_first": d["identical_to_first"],
        "per_repeat": d["per_repeat"],
        "repeats": args.repeats,
        "temperature": 0.0, "seed": seed, "thinking": args.thinking,
        "temperature_requested": 0.0,
        "temperature_honored": True,
        "engine_temperature_min": temp_floor,
        "temperature_source": "/v1/models sampling_ranges.temperature.min",
        "flagged": False,
        "max_tokens": max_tokens,
        "max_tokens_requested": args.max_tokens,
        "escalated": len(attempts) > 1,
        "escalate_cap": args.escalate_cap,
        "attempts": attempts,
        "target_tokens": args.target_tokens, "tol_frac": args.tol_frac,
        "prompt_tokens": cal["prompt_tokens"], "body_chars": cal["body_chars"],
        "calibration_iters": cal["iters"],
        "prompt_meta": {k: v for k, v in meta.items() if k != "ask_words"},
        "prompt_sha256": sha256_text(prompt),
        # pp/tg baseline: the T=0 short-prompt run doubles as the cheap engine
        # speed baseline the long needle arms are compared against (run_all
        # runs it FIRST so no needle arm can disturb it).
        "timing_method": "non-stream" if args.no_stream else "stream",
        "pp_tps_stats": numeric_summary([r["timing"]["pp_tps"] for r in repeats]),
        "tg_tps_stats": numeric_summary([r["timing"]["tg_tps"] for r in repeats]),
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
