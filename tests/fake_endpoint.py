"""Local fake OpenAI-compatible endpoint for fixture tests (no GPU, no network).

Implements exactly the two routes the suite clients use:
  POST /v1/tokenize          -> {"count": len(prompt)//4}
  POST /v1/chat/completions  -> responder(body_dict, repeat_index) (captured verbatim)

All request bodies are captured in `requests` so tests can assert what actually
went on the WIRE (temperature/seed forwarding), not what a builder function
would have returned.
"""
import json
import re
import threading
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


class FakeEndpoint:
    def __init__(self, responder=None):
        self.requests = []          # list of {"path":..., "body":dict}
        self.responder = responder or echo_all_needles
        self._calls = {"chat": 0}
        facade = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *a):    # silence
                pass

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
                elif self.path.endswith("/chat/completions"):
                    i = facade._calls["chat"]
                    facade._calls["chat"] += 1
                    out = facade.responder(body, i)
                else:
                    self.send_error(404, "no route " + self.path)
                    return
                blob = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self.server.server_address[1]

    def chat_bodies(self):
        return [r["body"] for r in self.requests if r["path"].endswith("/chat/completions")]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
