#!/usr/bin/env python3
"""Check: prefix caching must actually work on the engine.

Design (ungamable + no false fails):
  - one long unique prompt (fresh per-run nonce) sent 3x, temp 0
  - req1 is cold; req2/3 must show cache reuse
  - PASS needs: real prefill happened (req1 ttft >= 2s), req2 TTFT <
    req1/2, and cached-token evidence.
  - cached-token evidence: if the engine reports
    usage.prompt_tokens_details.cached_tokens, req2 must show >= 50%
    of prompt_tokens cached AND req1 must NOT already be "fully cached"
    (proves the nonce cold-start and that the counter isn't fabricated).
    If details is null/absent (some vLLM parsers do this — DS4F,
    2026-10 note), the counter gate is skipped and the TTFT delta
    carries the verdict (INFO line records the gap).
  - engines with NO prefix cache: TTFT does not drop => FAIL.
  - thinking stays engine-default ON (user rule 2026-11-24); output is
    capped small because we grade usage, not content.

Usage: python3 test_prefix_cache.py [--base-url URL] [--model ID] [--tokens 4096]
"""
import random
import re
import time
import uuid

from qc_common import make_arg_parser, resolve_model, openai_base, Result
import json
import urllib.request


def _origin(base_url):
    b = openai_base(base_url)
    return b[:-3] if b.endswith("/v1") else b


def probe_offload_state(base_url, api_key="", timeout=10.0):
    """Detect whether the engine has KV cache offload (HiCache / NIXL / L3) and
    read its policy + backup token counters. Returns None if no offload exists."""
    origin = _origin(base_url)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    info = {}
    for path in ("/server_info", "/get_server_info"):
        try:
            req = urllib.request.Request(origin + path, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                info = json.loads(resp.read())
                break
        except Exception:
            continue

    metrics_text = ""
    try:
        req = urllib.request.Request(origin + "/metrics", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            metrics_text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        pass

    def _sum_metric(pattern):
        vals = [float(m.group(1)) for m in re.finditer(pattern, metrics_text, re.M)]
        return sum(vals) if vals else None

    ram_kv = _sum_metric(
        r'^sglang:hicache_backup_tokens_total\{[^}]*pool="kv"[^}]*\}\s+([0-9eE.+\-]+)$'
    )
    l3_tok = _sum_metric(
        r'^sglang:backuped_tokens_total\{[^}]*storage_backend="[^"]+"[^}]*\}\s+([0-9eE.+\-]+)$'
    )
    enabled = bool(
        info.get("enable_hierarchical_cache")
        or info.get("hicache_storage_backend")
        or ram_kv is not None
        or l3_tok is not None
    )
    if not enabled:
        return None
    return {
        "enable_hierarchical_cache": info.get("enable_hierarchical_cache"),
        "hicache_write_policy": info.get("hicache_write_policy"),
        "hicache_storage_backend": info.get("hicache_storage_backend"),
        "ram_kv_backup_tokens": ram_kv,
        "l3_backup_tokens": l3_tok,
    }


def call_stream(base_url, api_key, model, messages, max_tokens, timeout):
    """One streaming chat completion; returns (ttft_s, usage_dict)."""
    payload = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        openai_base(base_url) + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": "***" + api_key} if api_key else {})})
    t0 = time.perf_counter()
    ttft = None
    usage = None
    for raw in urllib.request.urlopen(req, timeout=timeout):
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        payload_s = line[6:]
        if payload_s == "[DONE]":
            break
        try:
            d = json.loads(payload_s)
        except json.JSONDecodeError:
            continue
        if ttft is None:
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                ttft = time.perf_counter() - t0
        if d.get("usage"):
            usage = d["usage"]
    if ttft is None:
        ttft = time.perf_counter() - t0
    return ttft, usage or {}


def main():
    ap = make_arg_parser(__doc__)
    ap.add_argument("--tokens", type=int, default=4096,
                    help="filler words in the probe prompt (~2 tokens/word; default 4096)")
    args = ap.parse_args()
    args.model = resolve_model(args.base_url, args.api_key, args.model, timeout=30.0)

    rnd = random.Random(20261125)          # pinned generation
    nonce = uuid.uuid4().hex               # fresh per run -> req1 is cold
    filler = " ".join(f"w{rnd.randrange(10**9)}n{rnd.randrange(10**9)}"
                      for _ in range(args.tokens))
    msgs = [{"role": "user", "content":
             f"Nonce {nonce}. Memorize this sequence of tokens, you will be asked "
             f"about it later. SEQUENCE: {filler} END. How many tokens were there?"}]

    r = Result("prefix-cache")
    offload_samples = []
    offload_0 = probe_offload_state(args.base_url, args.api_key)
    if offload_0 is not None:
        offload_samples.append(offload_0)
        print(f"  offload detected: policy={offload_0['hicache_write_policy']} "
              f"backend={offload_0['hicache_storage_backend']} "
              f"ram_kv={offload_0['ram_kv_backup_tokens']} "
              f"l3={offload_0['l3_backup_tokens']}")
    try:
        runs = []
        for idx in range(3):
            ttft, usage = call_stream(args.base_url, args.api_key, args.model,
                                      msgs, max_tokens=256, timeout=args.timeout)
            det = usage.get("prompt_tokens_details") or {}
            runs.append({"ttft": ttft,
                         "prompt_tokens": usage.get("prompt_tokens"),
                         "cached": det.get("cached_tokens"),
                         "details_present": "cached_tokens" in det})
            print(f"  run {idx+1}: ttft={runs[-1]['ttft']:.2f}s prompt={runs[-1]['prompt_tokens']} "
                  f"cached={runs[-1]['cached']}")
            if offload_0 is not None:
                # Allow async HiCache / NIXL backup queue to flush before sampling.
                time.sleep(2.0 if idx == 2 else 0.75)
                offload_samples.append(probe_offload_state(args.base_url, args.api_key) or offload_0)
    except Exception as e:  # noqa: BLE001
        r.add("probe-requests", False, f"{type(e).__name__}: {e}")
        r.finish(args)
        return

    r1, r2 = runs[0], runs[1]
    pt = r2["prompt_tokens"] or 0
    r.add("usage-reported", pt > 0, f"prompt_tokens={pt}")
    r.add("cold-prefill", r1["ttft"] >= 2.0,
          f"req1 ttft={r1['ttft']:.2f}s — prompt too short to measure the gate"
          if r1["ttft"] < 2.0 else f"req1 ttft={r1['ttft']:.2f}s")
    r.add("warm-ttft-delta", r2["ttft"] < r1["ttft"] / 2,
          f"ttft1={r1['ttft']:.2f}s ttft2={r2['ttft']:.2f}s (need >2x drop)")

    if r2["details_present"]:
        c1 = r1["cached"] if r1["cached"] is not None else 0
        c2 = r2["cached"] or 0
        r.add("cold-not-faked", c1 <= 0.1 * max(pt, 1),
              f"req1 cached={c1} of {pt} (nonce prompt must not hit cache)")
        r.add("cached-tokens-hit", c2 >= 0.5 * pt,
              f"req2 cached={c2} of {pt} (need >=50%)")
    else:
        r.add("cached-tokens-field", True,
              "INFO: usage.prompt_tokens_details absent — TTFT delta carries the verdict")

    # Selective KV-offload verification (forced whenever KV cache offload exists):
    # Call 1 (cold) -> 0 offload; Call 2 (1st reuse) -> 0 offload (stays in VRAM);
    # Call 3 (2nd reuse) -> promoted to RAM HiCache / L3 SSD storage.
    if offload_0 is not None and len(offload_samples) == 4:
        pol = offload_0.get("hicache_write_policy")
        if pol is not None:
            r.add("offload-selective-policy", pol == "write_through_selective",
                  f"hicache_write_policy={pol!r} (require 'write_through_selective')")

        def _deltas(key):
            # Prometheus counters are lazily created on the first backup, so
            # None before the first write means 0 tokens backed up so far.
            vals = [s.get(key) for s in offload_samples]
            if all(v is None for v in vals):
                return None
            clean = [0.0 if v is None else float(v) for v in vals]
            return [int(clean[i + 1] - clean[i]) for i in range(3)]

        # Check L3 SSD (NIXL) if present, else fall back to L2 RAM HiCache
        l3_d = _deltas("l3_backup_tokens")
        ram_d = _deltas("ram_kv_backup_tokens")
        label, d = ("l3-ssd", l3_d) if l3_d is not None else ("ram-hicache", ram_d)
        if d is not None:
            r.add(f"offload-{label}-not-on-call1", d[0] < 0.25 * pt,
                  f"call1 delta={d[0]} of {pt} (must not offload on cold 1st call)")
            r.add(f"offload-{label}-not-on-call2", d[1] < 0.25 * pt,
                  f"call2 delta={d[1]} of {pt} (must stay in VRAM on 2nd call)")
            r.add(f"offload-{label}-promoted-on-call3", d[2] >= 0.5 * pt,
                  f"call3 delta={d[2]} of {pt} (must promote to offload on 3rd call, >=50%)")
            print(f"  offload deltas ({label}): call1={d[0]} call2={d[1]} call3={d[2]} "
                  f"(ram={ram_d}, l3={l3_d})")
        else:
            r.add("offload-metrics-available", False,
                  "KV offload enabled on server, but /metrics backup counters unavailable")

    r.finish(args, extra={"runs": runs, "offload_samples": offload_samples})


if __name__ == "__main__":
    main()
