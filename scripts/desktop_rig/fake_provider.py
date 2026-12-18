#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

Tool-first replay: a user message containing ``[replay:tool-first]`` first gets a ``terminal``
call running ``sleep 2``, then (once the tool result comes back) a streamed answer starting with
``REPLAY-ANSWER``. That answer's log line carries ``done_t``, when the stream finished, so a timing
scenario can tell generation apart from what the window painted. A message containing
``[replay:long-code]`` gets a long fenced code block streamed over ~30 s (a busy workspace load);
``[replay:tool-heavy]`` first runs four quick ``terminal`` calls, then streams that code block.
A ``[turn:<id>]`` tag in the user message is logged as ``turn`` on every replay line, so a scenario
matches its own turn's completion even when several runs share one log.
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
REPLAY_MARKER = "[replay:tool-first]"
REPLAY_COMMAND = "sleep 2"
REPLAY_ANSWER = "REPLAY-ANSWER the tool-first replay finished and the result is ready."
LONG_CODE_MARKER = "[replay:long-code]"
TOOL_HEAVY_MARKER = "[replay:tool-heavy]"
TOOL_HEAVY_CALLS = 4
TURN_TAG = re.compile(r"\[turn:([A-Za-z0-9_-]{1,64})\]")
LONG_CODE = "```python\n" + "".join(
    f"def step_{i}(value: int) -> int:\n    return value * {i} + {i % 7}  # line {i}\n\n" for i in range(220)
) + "```\nLONG-CODE-END"
USAGE = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}


def _text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def _replay_step(req: dict, msgs: list) -> str | None:
    """``tool`` for a replay's first main-turn request, ``answer`` once its tool result is back."""
    users = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
    if not (req.get("tools") and req.get("stream") and users):
        return None
    last = _text(msgs[users[-1]])
    if TOOL_HEAVY_MARKER in last:
        results = sum(1 for m in msgs[users[-1]:] if m.get("role") == "tool")
        return "heavy-tool" if results < TOOL_HEAVY_CALLS else "long-code"
    if LONG_CODE_MARKER in last:
        return "long-code"
    if REPLAY_MARKER not in last:
        return None
    return "answer" if msgs[-1].get("role") == "tool" else "tool"


def _turn(msgs: list) -> str | None:
    users = [m for m in msgs if m.get("role") == "user"]
    match = TURN_TAG.search(_text(users[-1])) if users else None
    return match.group(1) if match else None


def _chunk(delta: dict, finish: str | None = None, **extra) -> dict:
    base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
    return dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": finish}], **extra)


def _replay_chunks(step: str) -> list[dict]:
    if step in ("tool", "heavy-tool"):
        command = REPLAY_COMMAND if step == "tool" else "echo tool-heavy step"
        call = {"index": 0, "id": f"call_{int(time.time() * 1000)}", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}
        return [_chunk({"role": "assistant", "tool_calls": [call]}), _chunk({}, "tool_calls", usage=USAGE)]
    if step == "long-code":
        pieces = [LONG_CODE[i:i + 24] for i in range(0, len(LONG_CODE), 24)]
        return [_chunk({"role": "assistant", "content": p}) for p in pieces] + [_chunk({}, "stop", usage=USAGE)]
    words = REPLAY_ANSWER.split(" ")
    pieces = [w if i == 0 else f" {w}" for i, w in enumerate(words)]
    return [_chunk({"role": "assistant", "content": p}) for p in pieces] + [_chunk({}, "stop", usage=USAGE)]


class Handler(BaseHTTPRequestHandler):
    def _send(self, ctype: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream_slowly(self, chunks: list[dict], delay: float) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for chunk in chunks:
            time.sleep(delay)
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True

    def do_GET(self) -> None:
        self._send("application/json", json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        req = json.loads(raw or b"{}")
        msgs = req.get("messages") or [{}]
        entry = {"t": time.time(), "path": self.path, "messages": len(msgs), "last_role": msgs[-1].get("role")}
        step = _replay_step(req, msgs)
        if step:
            self._stream_slowly(_replay_chunks(step), 0.05)
            entry.update(replay=step, done_t=time.time(), turn=_turn(msgs))
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        if step:
            return None
        if req.get("stream"):
            chunks = [_chunk({"role": "assistant", "content": "done"}), _chunk({}, "stop", usage=USAGE)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": USAGE,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
