#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A user message containing ``RIG_TERMINAL: <command>`` is answered with one ``terminal`` tool
call running that command (approval-card scenarios); the tool's result then gets "done".
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
TERMINAL_MARKER = "RIG_TERMINAL:"


def _terminal_command(msgs: list) -> str | None:
    """The command a ``RIG_TERMINAL:`` user turn asks for, or None (also after the tool ran)."""
    last = msgs[-1]
    if last.get("role") != "user":
        return None
    content = last.get("content")
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or TERMINAL_MARKER not in content:
        return None
    return content.split(TERMINAL_MARKER, 1)[1].strip().splitlines()[0].strip() or None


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
        command = _terminal_command(msgs)
        if command is not None:
            return self._tool_call(command, usage, stream=bool(req.get("stream")))
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": "done"}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def _tool_call(self, command: str, usage: dict, *, stream: bool) -> None:
        call = {"id": "call_rig_terminal", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}
        if stream:
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "tool_calls": [dict(call, index=0)]},
                                           "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                              "finish_reason": "tool_calls"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
