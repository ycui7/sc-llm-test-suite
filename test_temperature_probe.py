#!/usr/bin/env python3
"""Does the engine actually HONOR the temperature field? (added 2026-12-18)

MOTIVATION. This engine has a proven habit of silently ignoring request fields
(it ignores `model` entirely -- see NOTES.md), and a client-side audit found
the passing arms' content BYTE-IDENTICAL across what were recorded as T=0.0
and T=1.0 runs. The suite's wire tests prove the CLIENT sends temperature
unconditionally (tests/test_payload_forwarding.py); nothing yet proved the
ENGINE acts on it. If temperature is ignored, every 'operating condition'
claim (the T=1.0 needle qualification, the T=0 consistency gate) is void --
that is a bigger finding than any throughput number, so it is its own probe.

METHOD (idle lane only -- every shot is idle-gated from
`tensorfold:num_requests_running` before send and re-read after):
  one pinned prompt (calibrated via /v1/tokenize to --target-tokens), sent
  --repeats times per temperature across --temps (default 0.01,1.0), same
  bytes, thinking ON, max_tokens >= 32768 (probe-class HARD FLOOR, owner rule:
  tiny budgets return empty content on this thinking model). By default NO
  seed field is sent (a seed could mask or fake determinism); --seed N sends
  the same explicit seed on every send (determinism arm). Requests are
  streamed (qc_stream) so every shot also yields pp/tg -- a free speed
  baseline. content/reasoning are hashed per shot (sha256 of exact text, the
  consistency-gate discipline).

VALIDITY (fixed 2026-12-18; the old gate was an instrument bug). A shot is
VALID when it produced a USABLE GENERATED STREAM: content OR reasoning_content
non-empty. A thinking model with a modest token budget legitimately spends all
of it on reasoning -- on the live lane six shots came back finish=length with
0 content chars and ~28k reasoning chars each, all DISTINCT -- and the
(content_sha256, reasoning_sha256) pair is still a fully discriminating signal.
Requiring non-empty content voided a verdict the data plainly supported. A
shot with NEITHER stream is a separate, LOUDER failure: INVALID_NO_STREAM.

VERDICT (probability argument, not a threshold; the printed reason always
names the gate that fired):
  INVALID_NO_STREAM      -- gate=NO_STREAM: EVERY shot produced zero bytes on
    both streams. The engine emitted nothing usable; instrument/endpoint
    failure (budget, field name, or thinking config), never an answer about
    temperature.
  INVALID_NOT_ENOUGH_TEMPS -- gate=VALIDITY: fewer than two temperatures have
    a valid (streaming) shot. Per-temperature no-stream counts are in the
    reason so the reader can see exactly which shots the validity rule
    rejected and why they carry no decision weight.
  TEMPERATURE_IGNORED    -- gate=COLLISION: any (content_sha, reasoning_sha)
    pair appears under two DIFFERENT temperatures. A full multi-thousand-token
    generation matching byte-for-byte across T=0.01 and T=1.0 is not chance;
    it means the decode ignored the field (typically pinned greedy +
    per-request random seed at T>0, or a hard-wired default).
  TEMPERATURE_HONORED    -- gate=ZERO_COLLISIONS: no cross-temperature
    collision anywhere. Intra-group diversity and a per-temperature-PAIR
    breakdown are reported as supporting evidence.
Exit codes: 0 HONORED, 1 IGNORED, 2 any INVALID_*.
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qc_common import (build_chat_payload, lane_running_requests,  # noqa: E402
                       wait_lane_idle, numeric_summary, build_timing, timing_line,
                       http_json, require_probe_budget, PROBE_MIN_MAX_TOKENS)
from qc_stream import stream_chat, StreamStall  # noqa: E402
from qc_consistency import (calibrate_body_chars,  # noqa: E402
                            build_consistency_prompt)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stream_flags(shot):
    """(has_content, has_reasoning) for one shot record.

    The caller attaches the booleans from the ACTUAL returned text; records
    that predate them (hand-written fixtures) fall back to the legacy
    content-derived 'valid' flag so the pure function stays testable."""
    if "has_content" in shot or "has_reasoning" in shot:
        return bool(shot.get("has_content")), bool(shot.get("has_reasoning"))
    v = bool(shot.get("valid"))
    return v, False


def temperature_verdict(shots):
    """Cross-temperature byte-collision analysis over shot records.

    shots: list of {temperature, repeat, content_sha256, reasoning_sha256,
    has_content, has_reasoning} (or legacy {valid}). A shot counts toward the
    decision iff it produced a usable stream -- content OR reasoning
    non-empty (thinking models may spend the whole budget on reasoning; see
    module docstring). Zero-stream shots never count and are reported per
    temperature. Returns the verdict dict with a `gate=`-prefixed reason;
    pure function, fixture-tested against the fake endpoint."""
    n = len(shots)
    flags = [stream_flags(s) for s in shots]
    valid = [s for s, (c, r) in zip(shots, flags) if c or r]
    no_stream = [s for s, (c, r) in zip(shots, flags) if not c and not r]
    content_empty = [s for s, (c, r) in zip(shots, flags) if r and not c]
    summary = {"n_shots": n, "n_valid_shots": len(valid),
               "n_no_stream_shots": len(no_stream),
               "n_content_empty_shots": len(content_empty)}
    if n and not valid:
        return dict(summary, verdict="INVALID_NO_STREAM",
                    reason=f"gate=NO_STREAM: 0/{n} shots produced ANY stream (neither "
                           f"content nor reasoning_content carried a single byte). The "
                           f"engine emitted nothing usable -- this is a LOUD instrument "
                           f"failure, not a verdict about temperature. Check "
                           f"--max-tokens >= {PROBE_MIN_MAX_TOKENS} (probe-class floor), "
                           f"the reasoning field name the server uses "
                           f"(first_delta_keys), and that thinking is on.")
    by_temp = {}
    for s in valid:
        by_temp.setdefault(s["temperature"], []).append(s)
    if len(by_temp) < 2:
        per_temp_nostream = {}
        for s in no_stream:
            per_temp_nostream[str(s["temperature"])] = \
                per_temp_nostream.get(str(s["temperature"]), 0) + 1
        return dict(summary, verdict="INVALID_NOT_ENOUGH_TEMPS",
                    reason=f"gate=VALIDITY: need >=2 temperatures with a usable stream "
                           f"(content OR reasoning_content non-empty); qualifying="
                           f"{sorted(by_temp)}; no-stream shots per temperature="
                           f"{per_temp_nostream} (a temperature whose every shot carried "
                           f"zero bytes on BOTH streams cannot contribute evidence)")
    pairs = {}
    for s in valid:
        pairs.setdefault((s["content_sha256"], s["reasoning_sha256"]), []).append(
            (s["temperature"], s["repeat"]))
    collisions = []
    for pair, owners in pairs.items():
        temps = {t for t, _ in owners}
        if len(temps) >= 2:
            collisions.append({"pair": [p[:16] for p in pair], "owners": owners})
    intra = {t: len({(s["content_sha256"], s["reasoning_sha256"]) for s in ss})
             for t, ss in sorted(by_temp.items())}
    # per-pair view: which temperature PAIR produced (or refused) the evidence
    temps_sorted = sorted(by_temp)
    pair_verdicts = []
    for i in range(len(temps_sorted)):
        for j in range(i + 1, len(temps_sorted)):
            ta, tb = temps_sorted[i], temps_sorted[j]
            cross = [c for c in collisions if {ta, tb} <= {t for t, _ in c["owners"]}]
            pair_verdicts.append({
                "temps": [ta, tb],
                "collisions": len(cross),
                "distinct_pairs": {str(ta): intra[ta], str(tb): intra[tb]},
                "verdict": "TEMPERATURE_IGNORED" if cross else "TEMPERATURE_HONORED"})
    out = dict(summary,
               verdict="TEMPERATURE_IGNORED" if collisions else "TEMPERATURE_HONORED",
               cross_temperature_collisions=collisions,
               distinct_reply_pairs_per_temperature=intra,
               pair_verdicts=pair_verdicts,
               basis="sha256(content)+sha256(reasoning) equality across temperatures; "
                     "a full generation matching byte-for-byte at T=0.01 and T=1.0 is "
                     "not chance. Validity rests on a usable stream (either field), "
                     "NOT on non-empty content")
    if collisions:
        out["reason"] = (f"gate=COLLISION: {len(collisions)} reply pair(s) byte-identical "
                         f"across temperatures -- temperature is not being honoured; every "
                         f"'operating condition' claim based on it is void")
    else:
        out["reason"] = ("gate=ZERO_COLLISIONS: no (content_sha, reasoning_sha) pair appears "
                         f"under two temperatures; per-temperature distinct pair counts {intra}"
                         + (f"; {len(content_empty)} shot(s) legitimately returned zero "
                            f"content with a live reasoning stream (thinking consumed the "
                            f"budget -- still valid evidence)" if content_empty else ""))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=os.environ.get("QC_BASE_URL", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("QC_API_KEY"))
    ap.add_argument("--temps", default="0.01,1.0",
                    help="comma-separated temperatures to compare (default 0.01,1.0)")
    ap.add_argument("--repeats", type=int, default=3,
                    help="sends per temperature (default 3)")
    ap.add_argument("--target-tokens", type=int, default=2048,
                    help="pinned prompt size calibrated via /v1/tokenize")
    ap.add_argument("--prompt-seed", type=int, default=5150)
    ap.add_argument("--seed", type=int, default=None,
                    help="exact per-request seed sent on EVERY send (the determinism "
                         "arm; draw it from the hardware RNG and hold it constant). "
                         "Omit to send no seed field at all -- measures the engine's "
                         "default behaviour. The engine may ignore it: never assume, "
                         "always probe.")
    ap.add_argument("--max-tokens", type=int, default=PROBE_MIN_MAX_TOKENS,
                    help="output budget incl. reasoning; HARD FLOOR 32768 "
                         "(probe-class owner rule, enforced in code)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--save-result", default=None)
    ap.add_argument("--idle-timeout", type=float, default=3600.0)
    ap.add_argument("--idle-poll", type=float, default=15.0)
    ap.add_argument("--no-idle-gate", action="store_true")
    args = ap.parse_args()

    temps = [float(x) for x in args.temps.split(",") if x.strip()]
    if len(temps) < 2:
        raise SystemExit("FATAL: --temps needs at least two values to compare")
    # probe-class hard floor BEFORE anything touches the lane
    require_probe_budget(args.max_tokens, "test_temperature_probe (probe-class)")
    if args.repeats < 1:
        raise SystemExit("FATAL: --repeats >= 1")

    # pinned prompt, calibrated ONCE against the engine tokenizer (same bytes
    # for every temperature and every repeat -- the ONLY variables are
    # temperature and, in the seeded arm, the held-constant seed)
    state = {}

    def measure(chars):
        prompt_try, meta = build_consistency_prompt(chars, seed=args.prompt_seed)
        resp = http_json(args.base_url, "/tokenize", args.api_key,
                         {"model": args.model, "prompt": prompt_try},
                         timeout=min(args.timeout, 300.0))
        state["prompt"], state["meta"] = prompt_try, meta
        return resp["count"]

    cal = calibrate_body_chars(measure, target=args.target_tokens, tol_frac=0.03,
                               max_iters=12)
    if not cal["ok"]:
        raise SystemExit(f"FATAL: could not calibrate pinned prompt to "
                         f"{args.target_tokens} +/-3% (last {cal['prompt_tokens']})")
    prompt = state["prompt"]
    prompt_sha = sha256_text(prompt)
    print(f"pinned prompt: body_chars={cal['body_chars']} prompt_tokens={cal['prompt_tokens']} "
          f"sha256={prompt_sha[:16]}... seed={args.prompt_seed}", flush=True)
    print(f"validity rule: a shot counts when content OR reasoning_content is non-empty "
          f"(thinking may consume the whole {args.max_tokens}-token budget); zero-byte on "
          f"BOTH streams => INVALID_NO_STREAM. max_tokens floor {PROBE_MIN_MAX_TOKENS} "
          f"(enforced). seed_field={'sent=' + str(args.seed) if args.seed is not None else 'omitted'}",
          flush=True)

    shots = []
    for t in temps:
        for i in range(args.repeats):
            running_before, idle_state = None, "skipped"
            if not args.no_idle_gate:
                gate = wait_lane_idle(args.base_url, args.api_key,
                                      timeout=args.idle_timeout, poll_s=args.idle_poll)
                running_before, idle_state = gate["running"], gate["state"]
                if gate["state"] == "timeout":
                    raise SystemExit(f"LANE_BUSY_TIMEOUT T={t} r={i}: running="
                                     f"{gate['running']:g} for {gate['waited_s']}s; "
                                     f"refusing to measure a non-idle lane (never killing)")
                if gate["state"] == "unknown":
                    print("WARN: lane idle UNKNOWN (/metrics unavailable)", flush=True)
            payload = build_chat_payload(args.model, [{"role": "user", "content": prompt}],
                                         temperature=t, max_tokens=args.max_tokens,
                                         seed=args.seed, stream=True)
            st = None
            try:
                st = stream_chat(args.base_url, args.api_key, args.model, None,
                                 payload=payload, timeout=args.timeout)
            except StreamStall as e:
                raise SystemExit(f"STREAM_STALL T={t} r={i}: {e}")
            except Exception as e:  # noqa: BLE001 - transport failure = clean fail, no traceback
                raise SystemExit(f"REQUEST_FAILED T={t} r={i}: {type(e).__name__}: {e}")
            running_after = lane_running_requests(args.base_url, args.api_key) \
                if not args.no_idle_gate else None
            usage = st["usage"] or {}
            content, reasoning = st["content"], st["reasoning"]
            base = f"{args.out_prefix}.T{str(t).replace('.', 'p')}.r{i}"
            with open(base + ".content.txt", "w", encoding="utf-8") as f:
                f.write(content)
            with open(base + ".reasoning.txt", "w", encoding="utf-8") as f:
                f.write(reasoning)
            raw_doc = {"object": "chat.completion(assembled-from-SSE)",
                       "request_payload_temperature": t,
                       "request_payload_seed": args.seed,
                       "choices": [{"message": {"content": content,
                                                "reasoning_content": reasoning},
                                    "finish_reason": st["finish"]}],
                       "usage": usage,
                       "stream_telemetry": {k: st[k] for k in
                                            ("ttft_s", "total_s", "decode_s", "pp_tps",
                                             "tg_tps", "n_chunks", "first_delta_keys")}}
            with open(base + ".raw.json", "w", encoding="utf-8") as f:
                json.dump(raw_doc, f, ensure_ascii=False)
            timing = build_timing(st, usage, st["total_s"], running_before, running_after,
                                  st.get("reasoning_tokens"),
                                  "usage/stream" if st.get("reasoning_tokens") is not None
                                  else None)
            has_content = bool(content.strip())
            has_reasoning = bool(reasoning.strip())
            stream_kind = ("content+reasoning" if has_content and has_reasoning
                           else "content-only" if has_content
                           else "reasoning-only" if has_reasoning else "NO-STREAM")
            shot = {"temperature": t, "repeat": i,
                    "content_sha256": sha256_text(content),
                    "reasoning_sha256": sha256_text(reasoning),
                    "content_chars": len(content), "reasoning_chars": len(reasoning),
                    "has_content": has_content, "has_reasoning": has_reasoning,
                    "stream_kind": stream_kind,
                    # VALIDITY = usable generated stream (either field). The
                    # old `bool(content.strip())` gate voided a whole live
                    # run whose reasoning streams carried the verdict.
                    "valid": has_content or has_reasoning,
                    "finish": st["finish"], "usage": usage,
                    "idle_gate": idle_state, "timing": timing,
                    "artifacts": base}
            shots.append(shot)
            print(f"shot T={t} r={i}: content_sha={shot['content_sha256'][:16]}... "
                  f"reasoning_sha={shot['reasoning_sha256'][:16]}... "
                  f"finish={st['finish']} stream={stream_kind} valid={shot['valid']}",
                  flush=True)
            print(timing_line(f"SHOT T={t} r={i}", timing), flush=True)

    d = temperature_verdict(shots)
    result = {
        "test": "temperature-honoring-probe",
        "model": args.model, "base_url": args.base_url,
        "verdict": d["verdict"], "reason": d["reason"], "basis": d.get("basis"),
        "validity_rule": "usable stream = content OR reasoning_content non-empty; "
                         "zero bytes on both streams => INVALID_NO_STREAM (loud)",
        "temps": temps, "repeats": args.repeats,
        "prompt_sha256": prompt_sha, "prompt_tokens": cal["prompt_tokens"],
        "max_tokens": args.max_tokens,
        "seed_field": ("omitted (measures engine default behaviour)"
                       if args.seed is None else f"sent, fixed = {args.seed}"),
        "thinking": "on",
        "n_shots": d["n_shots"], "n_valid_shots": d["n_valid_shots"],
        "n_no_stream_shots": d["n_no_stream_shots"],
        "n_content_empty_shots": d["n_content_empty_shots"],
        "cross_temperature_collisions": d.get("cross_temperature_collisions", []),
        "distinct_reply_pairs_per_temperature": d.get("distinct_reply_pairs_per_temperature"),
        "pair_verdicts": d.get("pair_verdicts", []),
        "shots": [{k: v for k, v in s.items() if k != "usage"} | {"usage": s["usage"]}
                  for s in shots],
        "pp_tps_stats": {str(t): numeric_summary([s["timing"]["pp_tps"] for s in shots
                                                  if s["temperature"] == t])
                         for t in temps},
        "tg_tps_stats": {str(t): numeric_summary([s["timing"]["tg_tps"] for s in shots
                                                  if s["temperature"] == t])
                         for t in temps},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(args.out_prefix + ".temperature-probe.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("saved: " + args.out_prefix + ".temperature-probe.json", flush=True)
    if args.save_result:
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print("saved: " + args.save_result, flush=True)
    if d["verdict"].startswith("INVALID"):
        print(f"\n!! INSTRUMENT FAILURE (no verdict about the engine): {d['verdict']}",
              flush=True)
    print(f"\nVERDICT {d['verdict']}  ({d['reason']})", flush=True)
    for pv in d.get("pair_verdicts", []):
        print(f"  pair T={pv['temps'][0]} vs T={pv['temps'][1]}: {pv['verdict']} "
              f"(cross-collisions={pv['collisions']}, distinct pairs "
              f"{json.dumps(pv['distinct_pairs'])})", flush=True)
    for t in temps:
        print(f"  T={t}: pp_tps {json.dumps(result['pp_tps_stats'][str(t)])} "
              f"tg_tps {json.dumps(result['tg_tps_stats'][str(t)])}", flush=True)
    sys.exit(0 if d["verdict"] == "TEMPERATURE_HONORED" else
             1 if d["verdict"] == "TEMPERATURE_IGNORED" else 2)


if __name__ == "__main__":
    main()
