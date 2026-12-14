#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

Usage: fake_provider.py <port> <requests.jsonl>. Streams when asked to; logs each request's
path, message count and last role so a scenario can assert a turn reached the model.

A streamed turn whose last user message contains ``[slow]`` answers one word a second for
SLOW_WORDS seconds instead, so a scenario can stop a turn while it is still running.

Two scripted turns let a scenario show one chat's result reused in another:
- a message asking for a ``packing list`` gets a fixed five-item list (PACKING);
- a message carrying an ``@session:<profile>/<id>`` link (backticked or not) (the sidebar drag's chip) first calls the
  real ``session_search`` tool on that link, then answers from the tool's result, quoting the list
  items it actually read back. Nothing is quoted that the tool did not return.
"""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
LOG = sys.argv[2]
MODEL = "fake-model"
SLOW_MARK = "[slow]"
SLOW_WORDS = 40
PACKING = ("Packing list for a three-day work trip:\n- Laptop and charger\n- Three shirts and a blazer\n"
           "- Toiletry bag\n- Passport and ID\n- Phone charger and travel adapter")
SESSION_LINK = re.compile(r"@session:`?([\w.-]+)/([\w.-]+)`?")  # the composer wraps the link in backticks
LIST_ITEM = re.compile(r"- ([A-Z][^\\\n\"]{2,60})")


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _scripted(req: dict, msgs: list, last_user: str) -> tuple[dict, str]:
    """The streamed answer's delta and finish reason: a scripted turn, else "done"."""
    link = SESSION_LINK.search(last_user)
    last = msgs[-1] if msgs else {}
    if link and last.get("role") == "tool":
        items = LIST_ITEM.findall(_text(last))
        if not items:
            return {"content": "I opened the linked chat but found no list in it."}, "stop"
        quoted = "; ".join(dict.fromkeys(items))
        return {"content": (f"I read the list in the linked chat ({quoted}). Worth adding: a reusable water "
                            "bottle, headphones for the flight, and a printed copy of the itinerary.")}, "stop"
    tools = {t.get("function", {}).get("name") for t in req.get("tools") or []}
    if link and last.get("role") == "user" and tools & {"session_search", "tool_call"}:
        args = {"session_id": link.group(2), "profile": link.group(1)}
        # session_search is a deferred tool in Desktop sessions: it is reached through tool_call.
        name, arguments = (("session_search", args) if "session_search" in tools
                           else ("tool_call", {"calls": [{"name": "session_search", "arguments": args}]}))
        call = {"index": 0, "id": "call_read_linked_chat", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}
        return {"content": None, "tool_calls": [call]}, "tool_calls"
    if "packing list" in last_user.lower() and last.get("role") == "user":
        return {"content": PACKING}, "stop"
    return {"content": "done"}, "stop"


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
                                  "last_role": msgs[-1].get("role"),
                                  "tools": sorted(t.get("function", {}).get("name", "") for t in req.get("tools") or [])})
                      + "\n")
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        last_user = next((_text(m) for m in reversed(msgs) if m.get("role") == "user"), "")
        if req.get("stream") and SLOW_MARK in last_user:
            return self._stream_slowly()
        if req.get("stream"):
            base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
            delta, finish = _scripted(req, msgs, last_user)
            chunks = [dict(base, choices=[{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None}]),
                      dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=usage)]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return self._send("text/event-stream", body.encode())
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": MODEL, "usage": usage,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]}
        return self._send("application/json", json.dumps(reply).encode())

    def _stream_slowly(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": MODEL}
        try:
            for i in range(SLOW_WORDS):
                delta = {"role": "assistant", "content": "working "} if i == 0 else {"content": "working "}
                chunk = dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(1.0)
            end = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
            self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # the turn was stopped: the client hung up mid-stream

    def log_message(self, format, *args) -> None:
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
