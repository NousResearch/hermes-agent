#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A scenario can make the model call a tool: each ``rig-tool-call: {"name": "terminal",
"arguments": {...}}`` in the user's message becomes one tool call of the reply; the turn's next
request, which carries the tool results, gets "done" as usual.
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
TOOL_CALL_MARK = "rig-tool-call:"


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def scripted_tool_calls(msgs: list) -> list[dict]:
    """The tool calls the last message asks for, when it is the user's and carries the mark."""
    last = msgs[-1] if msgs else {}
    if last.get("role") != "user":
        return []
    calls, text = [], _text(last.get("content"))
    # Anywhere in the text: a composer may send the message's lines joined.
    for chunk in text.split(TOOL_CALL_MARK)[1:]:
        spec, _ = json.JSONDecoder().raw_decode(chunk.lstrip())
        calls.append({"id": f"call_rig_{len(calls)}", "type": "function",
                      "function": {"name": spec["name"], "arguments": json.dumps(spec.get("arguments", {}))}})
    return calls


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
        calls = scripted_tool_calls(msgs)
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps({"t": time.time(), "path": self.path, "messages": len(msgs),
                                  "last_role": msgs[-1].get("role"), "tool_calls": len(calls)}) + "\n")
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        message = ({"role": "assistant", "content": None, "tool_calls": calls} if calls
                   else {"role": "assistant", "content": "done"})
        finish = "tool_calls" if calls else "stop"
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            delta = (dict(message, tool_calls=[dict(call, index=i) for i, call in enumerate(calls)]) if calls
                     else message)
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
