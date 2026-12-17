#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A scenario can make the model call real tools: a user message containing
``rig-tools: [["tool_name", {args}], ...]`` is answered with those calls, one per round
(the Nth call after N tool results), and ``rig-hold: <seconds>`` delays the final "done" so
the turn is still running while the scenario shoots it. Deferred tools are reached the way a
real model reaches them, through ``tool_call``.
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "fake-model"
TOOLS_MARK = re.compile(r"rig-tools:\s*")
HOLD_RE = re.compile(r"rig-hold:\s*(\d+(?:\.\d+)?)")


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _script(prompt: str) -> list:
    """The JSON value after ``rig-tools:``, decoded whole: brackets inside strings or nested
    arrays, and line breaks, never end it early."""
    mark = TOOLS_MARK.search(prompt)
    if not mark:
        return []
    script, _end = json.JSONDecoder().raw_decode(prompt, mark.end())
    return script


def scripted_step(messages: list[dict]) -> tuple[dict | None, float]:
    """The tool call this round owes (None = answer "done") and how long to hold "done"."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    if last_user < 0:
        return None, 0.0
    prompt = _text(messages[last_user])
    hold = HOLD_RE.search(prompt)
    script = _script(prompt)
    done = sum(1 for m in messages[last_user + 1:] if m.get("role") == "tool")
    if done < len(script):
        name, args = script[done]
        return {"id": f"call_rig_{done}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}, 0.0
    return None, float(hold.group(1)) if hold else 0.0


class Handler(BaseHTTPRequestHandler):
    log_path = ""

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
        call, hold = scripted_step(msgs)
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(json.dumps({"t": time.time(), "path": self.path, "messages": len(msgs),
                                  "last_role": msgs[-1].get("role"),
                                  "tool_call": call and call["function"]["name"]}) + "\n")
        time.sleep(hold)
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        message = {"role": "assistant", "content": None, "tool_calls": [call]} if call else \
            {"role": "assistant", "content": "done"}
        finish = "tool_calls" if call else "stop"
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            delta = {"role": "assistant", "tool_calls": [{"index": 0, **call}]} if call else \
                {"role": "assistant", "content": "done"}
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


if __name__ == "__main__":
    Handler.log_path = sys.argv[2]
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
