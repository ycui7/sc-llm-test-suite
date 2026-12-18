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
  bytes, no seed field (a seed could mask or fake determinism), thinking ON,
  max_tokens >= 4096 (standing thinking-model rule). Requests are streamed
  (qc_stream) so every shot also yields pp/tg -- a free speed baseline.
  content/reasoning are hashed per shot (sha256 of exact text, the
  consistency-gate discipline).

VERDICT (probability argument, not a threshold):
  TEMPERATURE_IGNORED -- any (content_sha, reasoning_sha) pair appears under
    two DIFFERENT temperatures. A full multi-thousand-token generation
    matching byte-for-byte across T=0.01 and T=1.0 is not chance; it means the
    decode ignored the field (typically pinned greedy + per-request random
    seed at T>0, or a hard-wired default).
  TEMPERATURE_HONORED -- zero cross-temperature collisions. Intra-group
    diversity is reported as supporting evidence (greedy-ish T=0.01 groups are
    usually internally identical; T=1.0 groups usually all differ).
  INVALID_* -- empty contents / calibration failure: instrument failure, not
    a verdict about the engine.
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
                       http_json)
from qc_stream import stream_chat, StreamStall  # noqa: E402
from qc_consistency import (calibrate_body_chars, build_consistency_prompt,
                            MIN_MAX_TOKENS)  # noqa: E402


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def temperature_verdict(shots):
    """Cross-temperature byte-collision analysis over shot records.

    shots: list of {temperature, content_sha256, reasoning_sha256, valid}.
    Only valid (non-empty-content) shots count. Returns the verdict dict;
    pure function, fixture-tested against the fake endpoint."""
    valid = [s for s in shots if s.get("valid")]
    by_temp = {}
    for s in valid:
        by_temp.setdefault(s["temperature"], []).append(s)
    if len(by_temp) < 2:
        return {"verdict": "INVALID_NOT_ENOUGH_TEMPS",
                "reason": f"need >=2 temperatures with valid shots, got {sorted(by_temp)}"}
    empty = [s for s in shots if not s.get("valid")]
    collisions = []
    pairs = {}
    for s in valid:
        pairs.setdefault((s["content_sha256"], s["reasoning_sha256"]), []).append(
            (s["temperature"], s["repeat"]))
    for pair, owners in pairs.items():
        temps = {t for t, _ in owners}
        if len(temps) >= 2:
            collisions.append({"pair": [p[:16] for p in pair], "owners": owners})
    intra = {t: len({(s["content_sha256"], s["reasoning_sha256"]) for s in ss})
             for t, ss in sorted(by_temp.items())}
    out = {
        "verdict": "TEMPERATURE_IGNORED" if collisions else "TEMPERATURE_HONORED",
        "cross_temperature_collisions": collisions,
        "n_valid_shots": len(valid), "n_empty_shots": len(empty),
        "distinct_reply_pairs_per_temperature": intra,
        "basis": "sha256(content)+sha256(reasoning) equality across temperatures; "
                 "a full generation matching byte-for-byte at T=0.01 and T=1.0 is not chance",
    }
    if not collisions:
        out["reason"] = ("zero cross-temperature byte collisions; per-temperature distinct "
                         f"pair counts {intra}")
    else:
        out["reason"] = (f"{len(collisions)} reply pair(s) byte-identical across temperatures: "
                         "temperature is not being honoured -- every 'operating condition' "
                         "claim based on it is void")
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
    ap.add_argument("--max-tokens", type=int, default=8192,
                    help="output budget incl. reasoning; hard floor 4096 (thinking rule)")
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
    if args.max_tokens < MIN_MAX_TOKENS:
        raise SystemExit(f"FATAL: --max-tokens {args.max_tokens} < {MIN_MAX_TOKENS} "
                         f"(thinking models empty content below this)")
    if args.repeats < 1:
        raise SystemExit("FATAL: --repeats >= 1")

    # pinned prompt, calibrated ONCE against the engine tokenizer (same bytes
    # for every temperature and every repeat -- the ONLY variable is temperature)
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
                                         seed=None, stream=True)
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
                       "choices": [{"message": {"content": content,
                                                "reasoning_content": reasoning},
                                    "finish_reason": st["finish"]}],
                       "usage": usage,
                       "stream_telemetry": {k: st[k] for k in
                                            ("ttft_s", "total_s", "decode_s", "pp_tps",
                                             "tg_tps", "n_chunks")}}
            with open(base + ".raw.json", "w", encoding="utf-8") as f:
                json.dump(raw_doc, f, ensure_ascii=False)
            timing = build_timing(st, usage, st["total_s"], running_before, running_after,
                                  st.get("reasoning_tokens"),
                                  "usage/stream" if st.get("reasoning_tokens") is not None
                                  else None)
            shot = {"temperature": t, "repeat": i,
                    "content_sha256": sha256_text(content),
                    "reasoning_sha256": sha256_text(reasoning),
                    "content_chars": len(content), "reasoning_chars": len(reasoning),
                    "finish": st["finish"], "usage": usage,
                    "valid": bool(content.strip()),
                    "idle_gate": idle_state, "timing": timing,
                    "artifacts": base}
            shots.append(shot)
            print(f"shot T={t} r={i}: content_sha={shot['content_sha256'][:16]}... "
                  f"reasoning_sha={shot['reasoning_sha256'][:16]}... "
                  f"finish={st['finish']} valid={shot['valid']}", flush=True)
            print(timing_line(f"SHOT T={t} r={i}", timing), flush=True)

    d = temperature_verdict(shots)
    result = {
        "test": "temperature-honoring-probe",
        "model": args.model, "base_url": args.base_url,
        "verdict": d["verdict"], "reason": d["reason"], "basis": d.get("basis"),
        "temps": temps, "repeats": args.repeats,
        "prompt_sha256": prompt_sha, "prompt_tokens": cal["prompt_tokens"],
        "max_tokens": args.max_tokens, "seed_field": "absent (deliberate)",
        "thinking": "on",
        "cross_temperature_collisions": d.get("cross_temperature_collisions", []),
        "distinct_reply_pairs_per_temperature": d.get("distinct_reply_pairs_per_temperature"),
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
    print(f"\nVERDICT {d['verdict']}  ({d['reason']})", flush=True)
    for t in temps:
        print(f"  T={t}: pp_tps {json.dumps(result['pp_tps_stats'][str(t)])} "
              f"tg_tps {json.dumps(result['tg_tps_stats'][str(t)])}", flush=True)
    sys.exit(0 if d["verdict"] == "TEMPERATURE_HONORED" else
             1 if d["verdict"] == "TEMPERATURE_IGNORED" else 2)


if __name__ == "__main__":
    main()
