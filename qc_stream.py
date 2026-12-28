"""Streaming chat completion with prefill/decode rate telemetry.

Stdlib only. Sends stream=true and measures:
  ttft_s   request sent -> first content/reasoning token  (prefill time)
  total_s  request sent -> stream end
  pp_tps   prompt_tokens / ttft_s          (prefill rate)
  tg_tps   completion_tokens / (total-ttft) (decode rate)

If the server rejects stream_options, retry without it and count SSE chunks
(directional token proxy). A per-chunk idle-stall watchdog raises if no SSE
chunk arrives within idle_stall_s seconds. Extra kwargs (e.g.
chat_template_kwargs) are merged into the request payload.
"""
import json
import os
import time
import urllib.error
import urllib.request

from qc_common import openai_base


def _open(url, api_key, payload, timeout):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


class StreamStall(Exception):
    """No SSE chunk arrived within the idle-stall window.

    Carries the partial reply collected so far on `.partial` so the caller can
    persist raw text before failing (N1-N5 rule: the postmortem must never
    have to guess what the engine actually said)."""

    def __init__(self, msg, partial=None):
        super().__init__(msg)
        self.partial = partial or {}


def stream_chat(base_url, api_key, model, messages, max_tokens=32768,
                timeout=3600.0, temperature=None, idle_stall_s=300.0,
                extra=None, payload=None, **kwargs):
    """One streaming chat completion with pp/tg telemetry (the suite's ONE
    timing style: ttft_s, total_s, pp_tps = prompt_tokens/ttft,
    tg_tps = completion_tokens/(total-ttft)).

    `payload` (optional): a caller-built request body -- build it with
    qc_common.build_chat_payload so temperature stays unconditional on the
    wire. When given, it is copied, forced to stream=true and topped up with
    stream_options.include_usage; model/messages/temperature/max_tokens/seed
    all come from the caller's body -- this function adds transport, nothing
    semantic. When absent, the body is built here from the kwargs (legacy
    callers).
    """
    url = openai_base(base_url) + "/chat/completions"
    if payload is not None:
        payload = dict(payload)
        payload["stream"] = True
        payload.setdefault("stream_options", {"include_usage": True})
    else:
        payload = {"model": model, "messages": messages,
                   "max_tokens": max_tokens,
                   "stream": True, "stream_options": {"include_usage": True}}
        if temperature is not None:
            payload["temperature"] = temperature
    if extra:
        payload.update(extra)
    payload.update(kwargs)
    # socket read timeout sits just above the idle window so a dead stream
    # surfaces as a caught URLError and the watchdog classifies it.
    sock_timeout = min(timeout, max(idle_stall_s + 10.0, 60.0))
    t0 = time.monotonic()
    try:
        resp = _open(url, api_key, payload, sock_timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:300]
        if "stream_options" in body:
            payload.pop("stream_options", None)
            resp = _open(url, api_key, payload, sock_timeout)
        else:
            raise
    # ---- SSE parse loop ----
    content = []
    reasoning = []
    usage = {}
    ttft = None
    n_chunks = 0
    n_c = 0          # running content chars (for QC_CHUNK_LOG without O(n) rescans)
    n_r = 0          # running reasoning chars
    empty_reads = 0  # consecutive empty socket reads (idle chunked body != EOF)
    first_delta_keys = None
    finish = None
    last_chunk_t = t0
    _clog = os.environ.get("QC_CHUNK_LOG")
    DONE = '[' + 'DONE' + ']'

    def _partial():
        return {"content": "".join(content), "reasoning": "".join(reasoning),
                "usage": usage, "finish": finish, "n_chunks": n_chunks,
                "ttft_s": ttft, "elapsed_s": time.monotonic() - t0}

    it = iter(resp)
    while True:
        now = time.monotonic()
        if now - t0 > timeout:
            resp.close()
            raise StreamStall('overall timeout %.0fs exceeded' % timeout, _partial())
        if now - last_chunk_t > idle_stall_s:
            resp.close()
            raise StreamStall('no SSE chunk in %.0fs' % idle_stall_s, _partial())
        try:
            raw = next(it)
        except StopIteration:
            break
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            resp.close()
            if time.monotonic() - last_chunk_t > idle_stall_s:
                raise StreamStall('stall: ' + repr(e)[:120], _partial())
            raise
        # An empty read is NOT necessarily end-of-stream: a chunked body that is
        # merely idle (engine buffering a long reply) yields b'' here too. Breaking
        # on it discarded ~99% of a 131,072-token reply on 2026-12-10 (a long-context
        # needle gate), so tolerate a few and only stop on real completion signals.
        if not raw:
            empty_reads += 1
            if finish or empty_reads >= 5:
                break
            continue
        line = raw.decode(errors='replace').strip()
        if not line:
            continue
        if not line.startswith('data:'):
            continue
        last_chunk_t = time.monotonic()
        empty_reads = 0
        data = line[5:].strip()
        if data == DONE:
            break
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if obj.get('usage'):
            usage = obj['usage']
        ch = obj.get('choices') or []
        if not ch:
            continue
        n_chunks += 1
        d = ch[0].get('delta') or {}
        if ch[0].get('finish_reason'):
            finish = ch[0]['finish_reason']
        c = d.get('content')
        rc = d.get('reasoning_content') or d.get('reasoning')
        # qc_common.chat reads BOTH reasoning keys; so must the SSE loop.
        # first_delta_keys records the delta fields of the first content-
        # bearing chunk, so a stack that folds CoT into an unexpected field
        # is visible in the telemetry instead of silently vanishing.
        if (c or rc) and first_delta_keys is None:
            first_delta_keys = ",".join(sorted(d.keys()))
        if c:
            content.append(c)
            n_c += len(c)
        if rc:
            reasoning.append(rc)
            n_r += len(rc)
        if _clog and n_chunks % 256 == 0:
            # Flush-cadence evidence: some engines hold the SSE body and emit
            # one burst at reply end. Timestamps show whether the socket was
            # silent (server-side buffering) or genuinely stalled.
            try:
                with open(_clog, "a") as _f:
                    _f.write("%.1f chunks=%d content_chars=%d reasoning_chars=%d\n"
                             % (time.monotonic() - t0, n_chunks, n_c, n_r))
            except OSError:
                pass
        if (c or rc) and ttft is None:
            ttft = time.monotonic() - t0
    total_s = time.monotonic() - t0
    if ttft is None:
        ttft = total_s
    pt = usage.get('prompt_tokens') or 0
    ct = usage.get('completion_tokens') or 0
    pp_tps = (pt / ttft) if (ttft and pt) else None
    decode_t = total_s - ttft
    tg_tps = (ct / decode_t) if (decode_t > 0 and ct) else None
    return {
        'content': ''.join(content),
        'reasoning': ''.join(reasoning),
        'finish': finish,
        'usage': usage,
        'reasoning_tokens': (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),
        'ttft_s': ttft,
        'total_s': total_s,
        'decode_s': decode_t if ttft is not None else None,
        'first_delta_keys': first_delta_keys,
        'pp_tps': pp_tps,
        'tg_tps': tg_tps,
        'n_chunks': n_chunks,
    }
