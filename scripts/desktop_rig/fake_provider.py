#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

Fan-out trigger: a user turn containing ``RIGFANOUT <n>`` (and a ``delegate_task`` tool on offer) gets
one ``delegate_task`` call with ``n`` tasks ("Rig task <k>: ..."). Each child of it answers after
``RIG_CHILD_SECONDS`` (default 4) seconds, so a scenario can shoot the card mid-run.
"""

import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
FANOUT = re.compile(r"RIGFANOUT (\d+)")
CHILD = re.compile(r"Rig task \d+:")


def _user_text(msgs: list) -> str:
    return "\n".join(m["content"] for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str))


def _fanout_call(req: dict, msgs: list) -> dict | None:
    """The delegate_task call a RIGFANOUT turn makes, or None once its result is back."""
    tools = {t.get("function", {}).get("name") for t in req.get("tools") or []}
    match = FANOUT.search(_user_text(msgs[-1:]))
    if "delegate_task" not in tools or not match:
        return None
    tasks = [{"goal": f"Rig task {k}: summarize section {k} of the report"} for k in range(int(match.group(1)))]
    return {"index": 0, "id": "call_rig_fanout", "type": "function",
            "function": {"name": "delegate_task", "arguments": json.dumps({"tasks": tasks})}}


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
        call = _fanout_call(req, msgs)
        if call is None and req.get("tools") and CHILD.search(_user_text(msgs)):
            time.sleep(float(os.environ.get("RIG_CHILD_SECONDS", "4")))
        delta = {"role": "assistant", "tool_calls": [call]} if call else {"role": "assistant", "content": "done"}
        finish = "tool_calls" if call else "stop"
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        message = {"role": "assistant", "content": delta.get("content")}
        if call:
            message["tool_calls"] = [{k: v for k, v in call.items() if k != "index"}]
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
