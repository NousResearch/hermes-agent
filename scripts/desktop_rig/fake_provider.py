#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A scenario shapes the reply with directives in the last user message: ``[delay:S]`` waits S
seconds before answering (a quiet, still-working turn), ``[say:WORD]`` answers WORD instead of
"done", and ``[stream:N:MS]`` answers ``w0 w1 ... wN-1`` as N chunks MS milliseconds apart (a
long reply: many events for one session).
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def _directives(msgs: list) -> tuple[float, list[str], float]:
    """(delay seconds, reply chunks, seconds between chunks) from the last user message."""
    text = _text(next((m for m in reversed(msgs) if m.get("role") == "user"), {}))
    delay = float(m.group(1)) if (m := re.search(r"\[delay:(\d+(?:\.\d+)?)\]", text)) else 0.0
    if m := re.search(r"\[stream:(\d+):(\d+)\]", text):
        return delay, [f"w{i} " for i in range(int(m.group(1)))], int(m.group(2)) / 1000
    if m := re.search(r"\[say:([\w-]+)\]", text):
        return delay, [m.group(1)], 0.0
    return delay, ["done"], 0.0


class Handler(BaseHTTPRequestHandler):
    def _send(self, ctype: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send("application/json", json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())

    def _stream(self, chunks: list[str], gap: float, usage: dict) -> None:
        base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for index, chunk in enumerate(chunks):
            delta = {"role": "assistant", "content": chunk} if index == 0 else {"content": chunk}
            frame = dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
            self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            self.wfile.flush()
            if gap:
                time.sleep(gap)
        stop = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)
        self.wfile.write(f"data: {json.dumps(stop)}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        req = json.loads(raw or b"{}")
        msgs = req.get("messages") or [{}]
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps({"t": time.time(), "path": self.path, "messages": len(msgs),
                                  "last_role": msgs[-1].get("role")}) + "\n")
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        delay, chunks, gap = _directives(msgs)
        if delay:
            time.sleep(delay)
        if req.get("stream"):
            return self._stream(chunks, gap, usage)
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(chunks)},
                              "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
