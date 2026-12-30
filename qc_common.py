"""Shared helpers for the sc-llm-test-suite qualification scripts.

Zero third-party dependencies (stdlib only) so the suite runs on any box
with python3. Talks to any OpenAI-compatible endpoint (gateway, vLLM,
sglang, llama-server).
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request

# Defaults follow the standing conventions:
#  - all AI traffic goes through the fleet gateway. The gateway URL is
#    deliberately NOT committed: supply it via env QC_BASE_URL or
#    --base-url.
#  - probes ALWAYS use a large max_tokens: thinking models empty their
#    content field when the budget is eaten by reasoning (4K hard floor,
#    32768 default).
DEFAULT_BASE_URL = os.environ.get("QC_BASE_URL", "")
DEFAULT_API_KEY = os.environ.get("QC_API_KEY", os.environ.get("OPENAI_API_KEY"))
DEFAULT_MAX_TOKENS = int(os.environ.get("QC_MAX_TOKENS", "32768"))

# ---- probe-class budget floor (standing OWNER rule, encoded 2026-12-18) ----
# Model-verification probes ALWAYS request max_tokens >= 32768. A thinking
# model spends a small budget entirely on reasoning and returns empty
# content, which silently voids whatever the probe set out to measure
# (observed live 2026-12-17/18: six temperature-probe shots at max_tokens=8192
# came back finish=length with 0 content chars and ~28k reasoning chars each).
# This is a hard floor enforced in code, not a suggestion: scripts call
# require_probe_budget() before sending anything.
PROBE_MIN_MAX_TOKENS = 32_768


def require_probe_budget(max_tokens, what):
    """Hard gate for probe-class requests (temperature probe, consistency
    probe). Raises SystemExit naming the owner rule; returns max_tokens so
    call sites can use it inline."""
    if max_tokens < PROBE_MIN_MAX_TOKENS:
        raise SystemExit(
            f"FATAL: {what}: max_tokens={max_tokens} < {PROBE_MIN_MAX_TOKENS}. Standing "
            f"owner rule: model-verification probes ALWAYS use "
            f"max_tokens={PROBE_MIN_MAX_TOKENS} -- tiny budgets return empty content on "
            f"this thinking model. Refusing to send.")
    return max_tokens


def make_arg_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help="OpenAI-compatible base URL (default: %(default)s)")
    p.add_argument("--model", default=None,
                   help="model id; default: first model from /models")
    p.add_argument("--api-key", default=DEFAULT_API_KEY)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help="output budget incl. reasoning (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=600.0,
                   help="per-request timeout seconds")
    p.add_argument("--save-result", default=None,
                   help="write JSON result summary to this path")
    return p


# ---------------------------------------------------------------- requests
def openai_base(base_url):
    """Normalise a base URL to end in the OpenAI version prefix.

    Every endpoint here is appended as base_url + "/models" or
    base_url + "/chat/completions", so a base URL without "/v1" asks the engine
    for "/chat/completions" and gets a 404 -- which urllib reports back as
    BrokenPipeError, pointing the reader at the network instead of at the path.
    Cost one needle run that graded nothing before it was caught.
    """
    b = base_url.rstrip("/")
    if not b:
        raise SystemExit("no base URL: set QC_BASE_URL or pass --base-url "
                         "(the fleet gateway URL is deliberately not committed)")
    if not b.endswith("/v1"):
        b += "/v1"
    return b


def http_json(base_url, path, api_key=None, payload=None, timeout=30.0):
    """GET (payload None) or POST json. Returns parsed dict; raises on HTTP error."""
    url = openai_base(base_url) + path
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def tokenize_count(base_url, model, text, timeout=120.0, api_key=None):
    """Exact prompt-token count from the engine tokenizer.

    Honors QC_TOKENIZE_URL (same convention as test_needles_v2.count_tokens):
    engines like FLARE serve /tokenize at the ROOT (no /v1), so the default
    openai_base-prefixed path 404s. Token counts still come from the served
    engine's own tokenizer; chat traffic continues on the base_url.
    """
    url = os.environ.get("QC_TOKENIZE_URL") or (openai_base(base_url) + "/tokenize")
    tok_model = model
    if os.environ.get("QC_TOKENIZE_URL") and "/" in model:
        tok_model = model.split("/", 1)[1]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(
        url,
        data=json.dumps({"model": tok_model, "prompt": text}).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())["count"]


def list_models(base_url, api_key, timeout=30.0):
    return [m["id"] for m in http_json(base_url, "/models", api_key, timeout=timeout)["data"]]


def sampling_temperature_floor(base_url, api_key, model, timeout=20.0):
    """Advertised minimum temperature for `model`, or None when unknown.

    FLARE advertises the served sampling range in /v1/models:
    data[].flare.sampling_ranges.temperature.{min,max}. A min > 0 means a
    temperature=0 request CANNOT be honored -- the engine samples at >= min.
    Other engines advertise nothing -> None (unknown, assumed honored).
    Never raises: an unreachable or differently shaped /models leaves it None.
    """
    try:
        doc = http_json(base_url, "/models", api_key, None, timeout=timeout)
    except Exception:  # noqa: BLE001 - unknown is a valid answer here
        return None
    for m in (doc or {}).get("data") or []:
        if m.get("id") != model:
            continue
        for holder in (m, m.get("flare") or {}):
            sr = holder.get("sampling_ranges") or {}
            t = sr.get("temperature") or {}
            if isinstance(t, dict) and t.get("min") is not None:
                return float(t["min"])
        return None
    return None


def resolve_model(base_url, api_key, model, timeout=30.0):
    if model:
        return model
    ids = list_models(base_url, api_key, timeout)
    if not ids:
        raise RuntimeError("endpoint returned no models")
    return ids[0]


def build_chat_payload(model, messages, temperature, max_tokens, seed=None,
                       stream=False, tools=None, extra=None):
    """The ONE place that assembles an OpenAI chat-completions request body.

    temperature is a REQUIRED positional-style argument, never defaulted: the
    historical incident was a runner that never passed temperature while the
    client default of 1.0 silently governed every 'operating condition'
    claim. The key is written unconditionally (a truthiness gate `if
    temperature:` silently drops the legitimate 0.0/greedy case — same bug
    class). seed is sent only when explicitly given: the engine has
    demonstrated it silently ignores fields it does not implement, so
    honoring it must be verified by probe, not assumed.
    """
    if temperature is None:
        raise ValueError("temperature must be explicit; None is illegal (a "
                         "silently defaulted temperature invalidates every "
                         "operating-condition claim)")
    payload = {"model": model, "messages": messages,
               "temperature": temperature, "stream": stream}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if seed is not None:
        payload["seed"] = seed
    if tools is not None:
        payload["tools"] = tools
    if extra:
        payload.update(extra)
    return payload


def chat(base_url, api_key, model, messages, max_tokens=DEFAULT_MAX_TOKENS,
         timeout=600.0, temperature=0.0, tools=None, extra=None):
    """One non-streaming chat completion.

    Returns dict: content, reasoning, finish, usage, elapsed_s, ttft_s
    (ttft approximated by round-trip time for non-streaming calls).
    """
    payload = {"model": model, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature}
    if os.environ.get("QC_THINKING_OFF", "0") == "1":
        # thinking-off probe arm (shifter has no reasoning parser -> CoT lands in
        # content and the graders read prose); the verdict arm stays thinking-ON
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if tools is not None:
        payload["tools"] = tools
    if extra:
        payload.update(extra)
    t0 = time.monotonic()
    resp = http_json(base_url, "/chat/completions", api_key, payload, timeout)
    elapsed = time.monotonic() - t0
    try:
        choice = resp["choices"][0]
        msg = choice.get("message", {})
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish": choice.get("finish_reason", ""),
            "tool_calls": msg.get("tool_calls") or [],
            "usage": resp.get("usage", {}) or {},
            "elapsed_s": elapsed,
            "ttft_s": elapsed,
            "raw": resp,
        }
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("bad response shape: " + json.dumps(resp)[:500])


def last_answer(content, reasoning):
    """Text to grade: the visible content, falling back to reasoning when the
    engine folded the answer there (some stacks never split reasoning out)."""
    c = (content or "").strip()
    return c if c else (reasoning or "").strip()


def final_number(text):
    """Last integer/float token in the answer (thinking models restate numbers;
    the final one is the answer). If the text contains an '=', prefer the number
    following the LAST '=' — an epilogue after the answer (e.g. "…a string of
    eleven 1s followed by a 0") otherwise steals the last-position slot.

    Markdown emphasis/code is stripped first: models write "= **391**" and
    "= `391`", which a bare `=\\s*(-?\\d)` scan misses, leaving an earlier
    "17 × 23 = 17 × (20 + 3)" as the last match. An explicit "final answer" /
    "answer is" cue wins over both heuristics."""
    import re as _re
    t = _re.sub(r"[*_`$]", "", text.replace(",", ""))
    cue = None
    for cue in _re.finditer(
            r"(?:final answer|answer is|result is)[^\d\-]{0,20}(-?\d+(?:\.\d+)?)",
            t, _re.I):
        pass
    if cue:
        return float(cue.group(1))
    m = None
    for m in _re.finditer(r"=\s*(-?\d+(?:\.\d+)?)", t):
        pass
    if m:
        return float(m.group(1))
    nums = _re.findall(r"-?\d+(?:\.\d+)?", t)
    return float(nums[-1]) if nums else None


# ---------------------------------------------------------------- report
class Result:
    """Accumulates named sub-test outcomes; prints PASS/FAIL lines + summary."""

    def __init__(self, name):
        self.name = name
        self.cases = []

    def add(self, test, ok, detail=""):
        self.cases.append({"test": test, "ok": bool(ok), "detail": str(detail)[:400]})
        print(("PASS  " if ok else "FAIL  ") + test + ("  | " + str(detail)[:160] if detail else ""))
        return bool(ok)

    @property
    def n_pass(self):
        return sum(1 for c in self.cases if c["ok"])

    @property
    def ok(self):
        return self.cases and all(c["ok"] for c in self.cases)

    def finish(self, args=None, extra=None):
        summary = {
            "suite": self.name,
            "ok": self.ok,
            "passed": self.n_pass,
            "total": len(self.cases),
            "cases": self.cases,
        }
        if args is not None:
            summary["base_url"] = getattr(args, "base_url", None)
            summary["model"] = getattr(args, "model", None)
        if extra:
            summary.update(extra)
        print(f"\n{'PASS' if self.ok else 'FAIL'}  {self.name}: {self.n_pass}/{len(self.cases)}")
        if getattr(args, "save_result", None):
            with open(args.save_result, "w") as f:
                json.dump(summary, f, indent=2)
            print("saved: " + args.save_result)
        raise SystemExit(0 if self.ok else 1)


# ---------------------------------------------------------------- lane idle gate
def lane_origin(base_url):
    """Root URL (no /v1) for engine-native routes like /metrics."""
    b = openai_base(base_url)
    return b[:-3] if b.endswith("/v1") else b


def lane_running_requests(base_url, api_key=None, timeout=10.0):
    """tensorfold:num_requests_running from the engine's Prometheus /metrics.

    Returns the summed gauge value, or None when /metrics is unreachable or
    the gauge is absent (a gateway that does not proxy it must not block a
    run -- the caller treats None as 'idle unknown', never as 0).
    """
    import re
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    try:
        req = urllib.request.Request(lane_origin(base_url) + "/metrics", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    vals = re.findall(r"(?m)^tensorfold:num_requests_running(?:\{[^}]*\})?\s+([0-9eE.+-]+)", text)
    if not vals:
        return None
    return sum(float(v) for v in vals)


def wait_lane_idle(base_url, api_key=None, timeout=1800.0, poll_s=15.0, log=print):
    """Block until the lane reports zero running requests (owner rule: a
    concurrent or interrupted measurement is worthless). Never kills anything:
    if the lane stays busy past `timeout`, returns state='timeout' and the
    caller must refuse to measure. state='unknown' when /metrics is absent.
    Returns {state, running, waited_s, polls}.
    """
    t0 = time.monotonic()
    polls = 0
    while True:
        r = lane_running_requests(base_url, api_key)
        polls += 1
        if r is None:
            return {"state": "unknown", "running": None,
                    "waited_s": round(time.monotonic() - t0, 1), "polls": polls}
        if r == 0:
            return {"state": "idle", "running": 0,
                    "waited_s": round(time.monotonic() - t0, 1), "polls": polls}
        if time.monotonic() - t0 > timeout:
            return {"state": "timeout", "running": r,
                    "waited_s": round(time.monotonic() - t0, 1), "polls": polls}
        log(f"lane busy: tensorfold:num_requests_running={r:g}; waiting {poll_s:g}s and "
            f"re-checking (never killing anything)", flush=True)
        time.sleep(poll_s)


def numeric_summary(values):
    """n/mean/sd/min/max over the non-None values; None-safe, empty-safe.
    Spread matters as much as the mean on a shared lane (2026-12-17)."""
    vs = [float(v) for v in values if v is not None]
    if not vs:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    mean = sum(vs) / len(vs)
    var = sum((x - mean) ** 2 for x in vs) / len(vs)
    return {"n": len(vs), "mean": round(mean, 2), "sd": round(var ** 0.5, 2),
            "min": round(min(vs), 2), "max": round(max(vs), 2)}


# ---------------------------------------------------------------- timing record
# ONE timing style for the suite (proven lineage: recipe tools' exact.py/bench.py
# ttft, re-implemented here as qc_stream.stream_chat telemetry):
#   pp_tps = prompt_tokens / ttft_s
#   tg_tps = completion_tokens / (total_s - ttft_s)
# Raw timers are ALWAYS persisted next to the derived rates so the derivation
# is auditable. Non-streaming requests have no observable ttft: pp/tg are
# null, never faked from round-trip time.
def build_timing(st, usage, elapsed_s, running_before, running_after,
                 reasoning_tokens, reasoning_tokens_source):
    """st: the dict from qc_stream.stream_chat (None for a non-streaming arm)."""
    ttft = st.get("ttft_s") if st else None
    total = st.get("total_s") if st else elapsed_s
    decode = (total - ttft) if (st and ttft is not None) else None
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens")
    pp = st.get("pp_tps") if st else None
    tg = st.get("tg_tps") if st else None
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    pp_unc = None
    if st and cached and ttft and pt:
        pp_unc = (pt - cached) / ttft

    def _r(v, nd):
        return None if v is None else round(v, nd)
    valid = None
    if running_before is not None and running_after is not None:
        valid = (running_before == 0 and running_after == 0)
    elif running_before is not None:
        valid = (running_before == 0)
    return {
        "method": "stream" if st else "non-stream",
        "ttft_s": _r(ttft, 3), "total_s": _r(total, 3), "decode_s": _r(decode, 3),
        "prompt_tokens": pt, "completion_tokens": ct,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_tokens_source": reasoning_tokens_source,
        "cached_tokens": cached,
        "pp_tps": _r(pp, 1), "tg_tps": _r(tg, 2), "pp_tps_uncached": _r(pp_unc, 1),
        "lane_running_before": running_before, "lane_running_after": running_after,
        "timing_valid": valid,
    }


def timing_line(tag, t):
    """One printable line carrying pp and tg WITH the raw timers beside them,
    so the derivation is auditable from the terminal output alone."""
    if t is None:
        return f"{tag}: TIMING unavailable (arm aborted before the request)"
    return (f"{tag}: pp={t['pp_tps']} tok/s tg={t['tg_tps']} tok/s "
            f"(ttft_s={t['ttft_s']} total_s={t['total_s']} decode_s={t['decode_s']} "
            f"prompt_tokens={t['prompt_tokens']} completion_tokens={t['completion_tokens']} "
            f"reasoning_tokens={t['reasoning_tokens']} cached_tokens={t['cached_tokens']} "
            f"method={t['method']} lane_running={t['lane_running_before']}/{t['lane_running_after']} "
            f"timing_valid={t['timing_valid']})")
