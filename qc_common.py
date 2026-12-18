"""Shared helpers for the sc-llm-test-suite qualification scripts.

Zero third-party dependencies (stdlib only) so the suite runs on any box
with python3. Talks to any OpenAI-compatible endpoint (Bifrost, vLLM,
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
#  - all AI traffic goes through the fleet Bifrost gateway (retired proxy
#    names: LiteLLM 2026-09-25). The gateway URL is deliberately NOT
#    committed: supply it via env QC_BASE_URL or --base-url.
#  - probes ALWAYS use a large max_tokens: thinking models empty their
#    content field when the budget is eaten by reasoning (4K hard floor,
#    32768 default).
DEFAULT_BASE_URL = os.environ.get("QC_BASE_URL", "")
DEFAULT_API_KEY = os.environ.get("QC_API_KEY", os.environ.get("OPENAI_API_KEY"))
DEFAULT_MAX_TOKENS = int(os.environ.get("QC_MAX_TOKENS", "32768"))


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


def list_models(base_url, api_key, timeout=30.0):
    return [m["id"] for m in http_json(base_url, "/models", api_key, timeout=timeout)["data"]]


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
               "temperature": temperature, "max_tokens": max_tokens,
               "stream": stream}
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
