#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A scenario that needs real agent work (files written, commands run) writes
``fake_model_script.json`` next to the request log: ``[{"when": "<text in the prompt>",
"steps": [[{"name": "<tool>", "arguments": {...}}, ...], ...]}]``. A prompt containing ``when``
gets one step's tool calls per model call (the Nth call after that prompt plays step N, so a
later step sees the earlier steps' results), then "done".
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(sys.argv[1])
LOG = sys.argv[2]
SCRIPT = Path(LOG).with_name("fake_model_script.json")
MODEL = "fake-model"


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content or "")


def scripted_calls(msgs: list[dict]) -> list[dict]:
    """The tool calls the script plays for this request, or [] for a plain "done"."""
    if not SCRIPT.is_file():
        return []
    prompt_at = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    if prompt_at < 0:
        return []
    prompt = _text(msgs[prompt_at].get("content"))
    step = sum(1 for m in msgs[prompt_at + 1:] if m.get("role") == "assistant" and m.get("tool_calls"))
    for entry in json.loads(SCRIPT.read_text(encoding="utf-8-sig")):
        if entry["when"] in prompt and step < len(entry["steps"]):
            return [{"id": f"call_{prompt_at}_{step}_{n}", "type": "function",
                     "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
                    for n, call in enumerate(entry["steps"][step])]
    return []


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
        calls = scripted_calls(msgs)
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps({"t": time.time(), "path": self.path, "messages": len(msgs),
                                  "last_role": msgs[-1].get("role"), "tool_calls": len(calls)}) + "\n")
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        finish = "tool_calls" if calls else "stop"
        message = {"role": "assistant", "content": None if calls else "done", **({"tool_calls": calls} if calls else {})}
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            delta = {"role": "assistant", **({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]}
                                             if calls else {"content": "done"})}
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
