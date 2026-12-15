#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

A user message ending in ``[[user-terminal: <command>]]`` is answered instead with one ``terminal`` call
on the user's computer (``device: "user"``), so a scenario can drive a remote agent's reach for the
Desktop's computer; the turn's next request (the tool result) gets "done". A user message containing
``[[stream: N]]`` is answered with N lines streamed a few per second, for mid-reply scroll scenarios.

A user message containing ``[[tool-loop: <n>]]`` starts a slow working turn: each request after it is
answered, after a 3 s "thinking" pause, with a line of text plus one local ``terminal`` call until <n>
tool results follow the message, then "done", so a scenario can act on a turn mid-work (interrupt,
steer, stop) while a model request or a tool runs. ``[[bg-tool-loop: <n>]]`` instead starts one background
``terminal`` command and ends the turn; the turn its completion notice wakes runs that same loop. ``[[slow: <s>]]`` in the latest user message delays
every reply by <s> seconds.

``[[steps: <step> | <step> ...]]`` scripts a whole turn, one reply per step. A step reads
``{thought} text > command ; command``, each piece optional: reasoning, prose, then ``terminal`` calls.
The first step without a command ends the turn, e.g. ``[[steps: Checking. > sleep 1 | All green.]]``.

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model. The last user
message can script the reply with marks (the first match wins, so a turn's own marks go before a
``[delegate:…]`` goal carrying the subagent's):

- ``[cache:<read>/<write>]`` makes the usage report those prompt-cache reads and writes (the OpenAI
  ``prompt_tokens_details`` shape). ``[cache:<r1>/<w1>|<r2>/<w2>]`` scripts each request of the turn in
  order (the Nth request after the user message uses the Nth pair, the last pair repeats).
- ``[upstream:<name>]`` names the upstream that served the reply (OpenRouter's ``provider`` field).
- ``[tool]`` in a conversation's first user message (a subagent's goal) answers its first request with a
  harmless ``read_file`` call, so it makes a second request; ``[delegate:<goal>]]`` answers the turn's first
  request with a ``delegate_task`` call for ``<goal>]`` (the goal ends with its own mark, whose closing
  bracket doubles the delimiter). The chat's completion notice quotes the goal, so its first cache pair is
  also what that notice's turn reads, and its ``[tool]`` stays inert there.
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
CACHE_MARK = re.compile(r"\[cache:([\d/|]+)\]")
UPSTREAM_MARK = re.compile(r"\[upstream:([\w .-]+)\]")
DELEGATE_MARK = re.compile(r"\[delegate:(.+?)\]\]")


def _last_user(msgs: list) -> tuple[str, int, bool]:
    """The last user message's text, how many requests of its turn came before this one, and whether it is
    the conversation's first user message."""
    for index in range(len(msgs) - 1, -1, -1):
        if msgs[index].get("role") == "user":
            content = msgs[index].get("content")
            text = content if isinstance(content, str) else json.dumps(content)
            first = not any(m.get("role") == "user" for m in msgs[:index])
            return text or "", sum(1 for m in msgs[index + 1:] if m.get("role") == "assistant"), first
    return "", 0, False


def _usage(text: str, step: int) -> dict:
    """10 prompt tokens, or the cache reads/writes the last user message scripts for this request."""
    mark = CACHE_MARK.search(text)
    if mark is None:
        return {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    pairs = mark.group(1).split("|")
    read, write = (int(n) for n in pairs[min(step, len(pairs) - 1)].split("/"))
    prompt = read + write + 10
    return {"prompt_tokens": prompt, "completion_tokens": 1, "total_tokens": prompt + 1,
            "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": write}}


def _tool_call(text: str, step: int, first: bool, tools: set) -> dict | None:
    """The tool call a ``[tool]`` / ``[delegate:…]]`` mark asks the turn's first request for."""
    if step:
        return None
    delegate = DELEGATE_MARK.search(text)
    if delegate and "delegate_task" in tools:
        return {"name": "delegate_task", "arguments": json.dumps({"goal": delegate.group(1) + "]"})}
    if first and "[tool]" in text and "read_file" in tools:
        return {"name": "read_file", "arguments": json.dumps({"path": "rig-missing-file.txt"})}
    return None


def scripted_step(msgs: list) -> tuple[list[dict], str, str] | None:
    """The calls, text and thought of the ``[[steps: ...]]`` step this request is for, if the turn has one."""
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=None)
    if last_user is None:
        return None
    script = STEPS.search(_text(msgs[last_user]))
    if not script:
        return None
    steps = script.group(1).split(" | ")
    done = sum(1 for m in msgs[last_user + 1:] if m.get("role") == "assistant")
    step = STEP.match(steps[min(done, len(steps) - 1)])
    if not step:
        return None
    commands = [c.strip() for c in (step["commands"] or "").split(" ; ") if c.strip()]
    calls = [dict(_call({"command": command}), id=f"call_{done}_{i}") for i, command in enumerate(commands)]
    return calls, step["text"], step["thought"] or ""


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
                                  "last_role": msgs[-1].get("role")}) + "\n")
        text, step, first = _last_user(msgs)
        usage = _usage(text, step)
        tools = {(t.get("function") or {}).get("name") for t in req.get("tools") or [] if isinstance(t, dict)}
        call = _tool_call(text, step, first, tools)
        upstream = UPSTREAM_MARK.search(text)
        extra = {"provider": upstream.group(1)} if upstream else {}
        rid = f"x{time.time_ns()}"
        if call:
            calls = [{"index": 0, "id": f"call_{rid}", "type": "function", "function": call}]
            delta = {"role": "assistant", "tool_calls": calls}
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{k: v for k, v in calls[0].items() if k != "index"}]}
            finish = "tool_calls"
        else:
            delta = message = {"role": "assistant", "content": "done"}
            finish = "stop"
        if req.get("stream"):
            base = {"id": rid, "object": "chat.completion.chunk", "created": 0, "model": MODEL, **extra}
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": rid, "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage, **extra,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return self._send("application/json", json.dumps(reply).encode())

    def _tool_reply(self, req: dict, calls: list[dict], text: str | None, usage: dict, thought: str = "") -> None:
        finish = "tool_calls" if calls else "stop"
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            delta = {"role": "assistant", "content": text, "tool_calls": [dict(call, index=i) for i, call in enumerate(calls)]}
            if thought:
                delta["reasoning_content"] = thought
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        message = {"role": "assistant", "content": text, "tool_calls": calls}
        if thought:
            message["reasoning_content"] = thought
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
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
