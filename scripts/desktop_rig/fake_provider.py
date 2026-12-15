#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count, last role and the start of the last message's text, so a scenario can
assert a turn (and what it said) reached the model.

A streamed turn whose last message contains the word "slowly" gets a held reply instead:
SLOW_REPLY one word every SLOW_STEP seconds, so a scenario can act while a reply is generating.
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
SLOW_STEP = 0.4
LOG_TEXT = 1200  # chars of the last message logged, so a scenario can assert what reached the model
SLOW_REPLY = ("The moon pulls the near side of the sea toward it. The far side bulges because the earth is "
              "pulled away from that water. Those are two bulges, and the earth turns under both of them "
              "each day. The sun adds a smaller pull of its own, so tides are highest when the two line up. "
              "Coasts and sea floors then shape how high each tide actually runs.")


def _content(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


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
                                  "last_role": msgs[-1].get("role"), "stream": bool(req.get("stream")),
                                  "last_text": _content(msgs[-1])[:LOG_TEXT]}) + "\n")
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        if req.get("stream") and "slowly" in _content(msgs[-1]).lower():
            return self._stream_slowly(usage)
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": "done"}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def _stream_slowly(self, usage: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
        words = SLOW_REPLY.split(" ")
        for i, word in enumerate(words):
            delta = {"content": word if i == 0 else f" {word}", **({"role": "assistant"} if i == 0 else {})}
            self.wfile.write(f"data: {json.dumps(dict(base, choices=[{'index': 0, 'delta': delta, 'finish_reason': None}]))}\n\n".encode())
            self.wfile.flush()
            time.sleep(SLOW_STEP)
        end = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)
        self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
        self.close_connection = True

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
