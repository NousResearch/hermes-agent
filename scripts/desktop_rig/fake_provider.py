#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

A user message ending in ``[[user-terminal: <command>]]`` is answered instead with one ``terminal`` call
on the user's computer (``device: "user"``), so a scenario can drive a remote agent's reach for the
Desktop's computer; the turn's next request (the tool result) gets "done". A user message containing
``[[stream: N]]`` is answered with N lines streamed a few per second, for mid-reply scroll scenarios.
``[[reply]]<text>`` is answered with <text> (a literal ``\\n`` is a newline), to put a code fence or a
table in the transcript.

A user message containing ``[[tool-loop: <n>]]`` starts a slow working turn: each request after it is
answered, after a 3 s "thinking" pause, with a line of text plus one local ``terminal`` call until <n>
tool results follow the message, then "done", so a scenario can act on a turn mid-work (interrupt,
steer, stop) while a model request or a tool runs. ``[[bg-tool-loop: <n>]]`` instead starts one background
``terminal`` command and ends the turn; the turn its completion notice wakes runs that same loop. ``[[slow: <s>]]`` in the latest user message delays
every reply by <s> seconds.

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A scenario can make the model call a tool: each ``rig-tool-call: {"name": "terminal",
"arguments": {...}}`` in the user's message becomes one tool call of the reply; the turn's next
request, which carries the tool results, gets "done" as usual.
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
SLOW = re.compile(r"\[\[slow: (\d+)\]\]")
TOOL_LOOP = re.compile(r"\[\[tool-loop: (\d+)\]\]")
BG_TOOL_LOOP = re.compile(r"\[\[bg-tool-loop: (\d+)\]\]")
BG_NOTICE = "[IMPORTANT: Background process"
USER_TERMINAL = re.compile(r"\[\[user-terminal: (.+?)\]\]\s*$", re.DOTALL)
STREAM = re.compile(r"\[\[stream: (\d+)\]\]")
TOOL_CALL_MARK = "rig-tool-call:"
REPLY_MARK = "[[reply]]"


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _answer(message: dict) -> str:
    """The text a ``[[reply]]<text>`` user message asks for, else "done"."""
    _, mark, text = _text(message).partition(REPLY_MARK)
    return text.replace("\\n", "\n") if mark and message.get("role") == "user" else "done"


def scripted_tool_calls(msgs: list) -> list[dict]:
    """The tool calls the last message asks for, when it is the user's and carries the mark."""
    last = msgs[-1] if msgs else {}
    if last.get("role") != "user":
        return []
    calls = []
    # Anywhere in the text: a composer may send the message's lines joined.
    for chunk in _text(last).split(TOOL_CALL_MARK)[1:]:
        spec, _ = json.JSONDecoder().raw_decode(chunk.lstrip())
        calls.append({"id": f"call_rig_{len(calls)}", "type": "function",
                      "function": {"name": spec["name"], "arguments": json.dumps(spec.get("arguments", {}))}})
    return calls


def _call(args: dict) -> dict:
    return {"id": f"call_{int(time.time() * 1000)}", "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps(args)}}


def _tool_call(msgs: list) -> tuple[dict, str | None] | None:
    """The scripted ``terminal`` call (and the text before it) the conversation asks for, if any."""
    match = USER_TERMINAL.search(_text(msgs[-1])) if msgs[-1].get("role") == "user" else None
    if match:
        return _call({"command": match.group(1).strip(), "device": "user"}), None
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=None)
    if last_user is None:
        return None
    text = _text(msgs[last_user])
    after = msgs[last_user + 1:]
    if BG_TOOL_LOOP.search(text):
        if any(m.get("role") == "tool" for m in after):
            return None
        return (_call({"command": "sleep 1 && echo started", "background": True, "notify_on_complete": True}),
                "Starting it in the background.")
    loop = TOOL_LOOP.search(text)
    if not loop and BG_NOTICE in text:
        loop = next((found for m in reversed(msgs[:last_user]) if m.get("role") == "user"
                     for found in [BG_TOOL_LOOP.search(_text(m))] if found), None)
    if not loop:
        return None
    step = sum(1 for m in after if m.get("role") == "tool") + 1
    if step > int(loop.group(1)):
        return None
    time.sleep(3)
    return _call({"command": f"sleep 1 && echo step {step}"}), f"Working on step {step}."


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
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        slow = SLOW.search(_text(last_user))
        if slow:
            time.sleep(int(slow.group(1)))
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        if calls:
            return self._tool_reply(req, calls, None, usage)
        scripted = _tool_call(msgs)
        if scripted is not None:
            call, text = scripted
            return self._tool_reply(req, [call], text, usage)
        lines = STREAM.search(_text(msgs[-1])) if msgs[-1].get("role") == "user" else None
        if lines and req.get("stream"):
            return self._slow_stream(int(lines.group(1)), usage)
        answer = _answer(msgs[-1])
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": answer}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def _tool_reply(self, req: dict, calls: list[dict], text: str | None, usage: dict) -> None:
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            delta = {"role": "assistant", "content": text, "tool_calls": [dict(call, index=i) for i, call in enumerate(calls)]}
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        message = {"role": "assistant", "content": text, "tool_calls": calls}
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def _slow_stream(self, count: int, usage: dict) -> None:
        """Stream ``count`` numbered lines, a few per second, so a scenario can act mid-reply."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
        for index in range(count):
            text = f"Line {index + 1} of the long reply.\n\n"
            delta = {"role": "assistant", "content": text} if index == 0 else {"content": text}
            chunk = dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.25)
        done = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage)
        self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
