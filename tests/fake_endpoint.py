"""Local fake OpenAI-compatible endpoint for fixture tests (no GPU, no network).

Implements exactly the routes the suite clients use:
  POST /v1/tokenize          -> {"count": len(prompt)//4}
  POST /v1/chat/completions  -> responder(body_dict, repeat_index) (captured verbatim);
                                honors body["stream"] with a real SSE body so the
                                streaming timing path is fixture-provable
  GET  /metrics              -> Prometheus text with tensorfold:num_requests_running
                                (settable/scriptable so the idle-gate wait loop is
                                fixture-provable without a GPU or a live lane)

All request bodies are captured in `requests` so tests can assert what actually
went on the WIRE (temperature/seed forwarding), not what a builder function
would have returned.
"""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

NEEDLE_LINE_RE = re.compile(
    r"The archive entry for (\S+) carries the number (\d{5})\.")


def echo_all_needles(body, repeat_index):
    """Fake engine that copies every needle line it can see in the prompt.

    Drives the client's full green path (grade, bins, artifacts) without a model.
    """
    prompt = body["messages"][0]["content"]
    lines = [f"{w} => {v}" for w, v in NEEDLE_LINE_RE.findall(prompt)]
    content = "\n".join(lines) + "\n"
    reasoning = "Scanning the archive and transcribing entries."
    completion_tokens = max(1, (len(content) + len(reasoning)) // 4)
    return {
        "choices": [{"message": {"content": content,
                                 "reasoning_content": reasoning},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": max(1, len(prompt) // 4),
                  "completion_tokens": completion_tokens,
                  "total_tokens": max(1, len(prompt) // 4) + completion_tokens},
    }


def static_reply(content, reasoning="", completion_tokens=None):
    def responder(body, repeat_index):
        c, r = content, reasoning
        ct = completion_tokens
        if ct is None:
            ct = max(1, (len(c) + len(r)) // 4)
        return {
            "choices": [{"message": {"content": c, "reasoning_content": r},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": max(1, len(body["messages"][0]["content"]) // 4),
                      "completion_tokens": ct},
        }
    return responder


def varying_reply(base_fn):
    """responder applying base_fn(repeat_index) -> (content, reasoning, ct|None)."""
    def responder(body, repeat_index):
        content, reasoning, ct = base_fn(repeat_index)
        if ct is None:
            ct = max(1, (len(content) + len(reasoning)) // 4)
        return {
            "choices": [{"message": {"content": content,
                                     "reasoning_content": reasoning},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": max(1, len(body["messages"][0]["content"]) // 4),
                      "completion_tokens": ct},
        }
    return responder


def _split_pieces(text, parts):
    """Split text into <=parts non-empty pieces (SSE delta simulation)."""
    if not text:
        return []
    parts = max(1, min(parts, len(text)))
    step = (len(text) + parts - 1) // parts
    return [text[i:i + step] for i in range(0, len(text), step)]


class FakeEndpoint:
    """responder:      (body, repeat_index) -> full chat.completion dict
       running:        scalar gauge value, or a LIST consumed one value per
                       /metrics GET (repeats the last value when exhausted) --
                       lets a fixture script busy->idle transitions
       metrics_available=False: /metrics answers 404 (gateway-without-metrics path)
       chunk_parts / chunk_delay: SSE shape of streamed replies
    """

    def __init__(self, responder=None, running=0, metrics_available=True,
                 chunk_parts=4, chunk_delay=0.0, models=None):
        self.requests = []          # list of {"path":..., "body":dict}
        self.models = models        # /v1/models data[] entries (None -> 404)
        self.responder = responder or echo_all_needles
        self._calls = {"chat": 0}
        self.metrics_available = metrics_available
        self.metrics_calls = 0
        self._running_seq = running if isinstance(running, list) else [running]
        self._running_i = 0
        self.chunk_parts = chunk_parts
        self.chunk_delay = chunk_delay
        facade = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *a):    # silence
                pass

            def do_GET(self):
                facade.requests.append({"path": self.path, "body": None,
                                        "headers": dict(self.headers)})
                if self.path.rstrip("/").endswith("/models") and facade.models is not None:
                    blob = json.dumps({"object": "list", "data": facade.models}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                elif self.path.rstrip("/").endswith("/metrics"):
                    facade.metrics_calls += 1
                    if not facade.metrics_available:
                        self.send_error(404, "no metrics")
                        return
                    v = facade._running_seq[min(facade._running_i,
                                                 len(facade._running_seq) - 1)]
                    facade._running_i += 1
                    blob = ("# HELP tensorfold:num_requests_running In-flight requests\n"
                            "# TYPE tensorfold:num_requests_running gauge\n"
                            "tensorfold:num_requests_running %s\n" % v).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                else:
                    self.send_error(404, "no route " + self.path)

            def _sse(self, obj):
                # delay BEFORE write: ttft must be real wire time, not ~0
                if facade.chunk_delay:
                    time.sleep(facade.chunk_delay)
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                self.wfile.flush()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(n)
                try:
                    body = json.loads(raw.decode())
                except Exception:
                    self.send_error(400, "bad json")
                    return
                facade.requests.append({"path": self.path, "body": body,
                                        "headers": dict(self.headers)})
                if self.path.endswith("/tokenize"):
                    out = {"count": max(1, len(body.get("prompt", "")) // 4)}
                    blob = json.dumps(out).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                elif self.path.endswith("/chat/completions"):
                    i = facade._calls["chat"]
                    facade._calls["chat"] += 1
                    out = facade.responder(body, i)
                    if body.get("stream"):
                        self._serve_sse(out)
                    else:
                        blob = json.dumps(out).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(blob)))
                        self.end_headers()
                        self.wfile.write(blob)
                else:
                    self.send_error(404, "no route " + self.path)

            def _serve_sse(self, out):
                """Emit the responder's reply as an SSE body: reasoning deltas
                first (thinking engines stream reasoning before content), then
                content deltas, then a final chunk with finish_reason and, when
                the client asked via stream_options.include_usage, usage."""
                ch = out["choices"][0]
                msg = ch.get("message", {}) or {}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for piece in _split_pieces(msg.get("reasoning_content") or "",
                                           facade.chunk_parts):
                    self._sse({"choices": [{"delta": {"reasoning_content": piece},
                                            "finish_reason": None}]})
                for piece in _split_pieces(msg.get("content") or "",
                                           facade.chunk_parts):
                    self._sse({"choices": [{"delta": {"content": piece},
                                            "finish_reason": None}]})
                final = {"choices": [{"delta": {},
                                      "finish_reason": ch.get("finish_reason", "stop")}]}
                if out.get("usage"):
                    final["usage"] = out["usage"]   # clients read usage from any chunk
                self._sse(final)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self.server.server_address[1]

    def chat_bodies(self):
        return [r["body"] for r in self.requests
                if r["body"] is not None and r["path"].endswith("/chat/completions")]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
