#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"


REPLY_MARK = "[[reply]]"


def _scripted_reply(content) -> str:
    """A prompt carrying ``[[reply]]<text>`` gets ``<text>`` back (``\\n`` = newline), so a scenario can
    put a specific reply (a code fence, a table) in the transcript; any other prompt gets "done"."""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or REPLY_MARK not in content:
        return "done"
    return content.split(REPLY_MARK, 1)[1].replace("\\n", "\n")


class Handler(BaseHTTPRequestHandler):
    def _send(self, ctype: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send("application/json", json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        req = json.loads(raw or b"{}")
        msgs = req.get("messages") or [{}]
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps({"t": time.time(), "path": self.path, "messages": len(msgs),
                                  "last_role": msgs[-1].get("role")}) + "\n")
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        answer = _scripted_reply(msgs[-1].get("content"))
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": answer}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
