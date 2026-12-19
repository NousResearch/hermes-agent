#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model. The last user
message can script the reply with marks (the first match wins, so a turn's own marks go before a
``[delegate:…]`` goal carrying the subagent's):

- ``[cache:<read>/<write>]`` makes the usage report those prompt-cache reads and writes (the OpenAI
  ``prompt_tokens_details`` shape). ``[cache:<r1>/<w1>|<r2>/<w2>]`` scripts each request of the turn in
  order (the Nth request after the user message uses the Nth pair, the last pair repeats). A ``-`` write
  (``[cache:900/-]``) leaves the write counter out, as providers that report only reads do.
- ``[usage:none]`` answers with no usage object at all.
- ``[upstream:<name>]`` names the upstream that served the reply (OpenRouter's ``provider`` field).
- ``[tool]`` in a conversation's first user message (a subagent's goal) answers its first request with a
  harmless ``read_file`` call, so it makes a second request; ``[delegate:<goal>]]`` answers the turn's first
  request with a ``delegate_task`` call for ``<goal>]`` (the goal ends with its own mark, whose closing
  bracket doubles the delimiter). The chat's completion notice quotes the goal, so its first cache pair is
  also what that notice's turn reads, and its ``[tool]`` stays inert there.

A request that offers no tools is an auxiliary call (the compaction summarizer, a title): it answers a short
synthetic summary, so a rig home can compact for real.
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
CACHE_MARK = re.compile(r"\[cache:([\d/|-]+)\]")
UPSTREAM_MARK = re.compile(r"\[upstream:([\w .-]+)\]")
DELEGATE_MARK = re.compile(r"\[delegate:(.+?)\]\]")
SUMMARY = "## Synthetic summary\nThe earlier turns asked the rig model for scripted replies; nothing else happened."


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


def _usage(text: str, step: int) -> dict | None:
    """10 prompt tokens, or the cache reads/writes the last user message scripts for this request."""
    if "[usage:none]" in text:
        return None
    mark = CACHE_MARK.search(text)
    if mark is None:
        return {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    pairs = mark.group(1).split("|")
    read_text, write_text = pairs[min(step, len(pairs) - 1)].split("/")
    read, write = int(read_text), None if write_text == "-" else int(write_text)
    prompt = read + (write or 0) + 10
    details = {"cached_tokens": read} if write is None else {"cached_tokens": read, "cache_write_tokens": write}
    return {"prompt_tokens": prompt, "completion_tokens": 1, "total_tokens": prompt + 1,
            "prompt_tokens_details": details}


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
                                  "last_role": msgs[-1].get("role"), "tools": bool(req.get("tools"))}) + "\n")
        text, step, first = _last_user(msgs)
        usage = _usage(text, step)
        tools = {(t.get("function") or {}).get("name") for t in req.get("tools") or [] if isinstance(t, dict)}
        call = _tool_call(text, step, first, tools) if tools else None
        upstream = UPSTREAM_MARK.search(text)
        extra = {"provider": upstream.group(1)} if upstream and tools else {}
        if not tools:
            usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        usage_field = {} if usage is None else {"usage": usage}
        rid = f"x{time.time_ns()}"
        if call:
            calls = [{"index": 0, "id": f"call_{rid}", "type": "function", "function": call}]
            delta = {"role": "assistant", "tool_calls": calls}
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{k: v for k, v in calls[0].items() if k != "index"}]}
            finish = "tool_calls"
        else:
            delta = message = {"role": "assistant", "content": "done" if tools else SUMMARY}
            finish = "stop"
        if req.get("stream"):
            base = {"id": rid, "object": "chat.completion.chunk", "created": 0, "model": MODEL, **extra}
            chunks = [dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], **usage_field)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": rid, "object": "chat.completion", "created": 0, "model": MODEL, **usage_field, **extra,
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}]}
        return self._send("application/json", json.dumps(reply).encode())

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
