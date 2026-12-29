#!/usr/bin/env python3
"""Spend-free OpenAI-compatible model for rig homes: every chat completion answers "done".

A user message ending in ``[[user-terminal: <command>]]`` is answered instead with one ``terminal`` call
on the user's computer (``device: "user"``), so a scenario can drive a remote agent's reach for the
Desktop's computer; the turn's next request (the tool result) gets "done". A user message containing
``[[stream: N]]`` is answered with N lines streamed a few per second, for mid-reply scroll scenarios.
``[[diagrams: N]]`` is answered with N Mermaid flowcharts, each followed by a "After diagram K." line.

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
path, message count and last role so a scenario can assert a turn reached the model.

A scenario can make the model call a tool: each ``rig-tool-call: {"name": "terminal",
"arguments": {...}}`` in the user's message becomes one tool call of the reply; the turn's next
request, which carries the tool results, gets "done" as usual.

Tool-first replay: a user message containing ``[replay:tool-first]`` first gets a ``terminal``
call running ``sleep 2``, then (once the tool result comes back) a streamed answer starting with
``REPLAY-ANSWER``. That answer's log line carries ``done_t``, when the last chunk carrying answer
text was written (not the later stop chunk), so a timing scenario can tell generation apart from
what the window painted. A message containing ``[replay:long-code]`` gets a long fenced code block
streamed over ~30 s (a busy workspace load); ``[replay:tool-heavy]`` first runs four quick
``terminal`` calls, then streams that code block. A ``[turn:<id>]`` tag in the user message is
logged as ``turn`` on every replay line, so a scenario matches its own turn's completion even when
several runs share one log.

Fan-out trigger: a user turn containing ``RIGFANOUT <n>`` (and a ``delegate_task`` tool on offer) gets
one ``delegate_task`` call with ``n`` tasks ("Rig task <k>: ..."). Each child of it answers after
``RIG_CHILD_SECONDS`` (default 4) seconds, so a scenario can shoot the card mid-run.

The last user message can also script the default reply with marks (the first match wins, so a turn's
own marks go before a ``[delegate:…]`` goal carrying the subagent's):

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
import os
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
DIAGRAMS = re.compile(r"\[\[diagrams: (\d+)\]\]")
STEPS = re.compile(r"\[\[steps: (.+?)\]\]", re.DOTALL)
STEP = re.compile(r"\s*(?:\{(?P<thought>[^}]*)\})?\s*(?P<text>[^>]*?)\s*(?:>(?P<commands>.*))?$", re.DOTALL)
TOOL_CALL_MARK = "rig-tool-call:"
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
FANOUT = re.compile(r"RIGFANOUT (\d+)")
CHILD = re.compile(r"Rig task \d+:")
CACHE_MARK = re.compile(r"\[cache:([\d/|-]+)\]")
UPSTREAM_MARK = re.compile(r"\[upstream:([\w .-]+)\]")
DELEGATE_MARK = re.compile(r"\[delegate:(.+?)\]\]")
SUMMARY = "## Synthetic summary\nThe earlier turns asked the rig model for scripted replies; nothing else happened."


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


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


def _diagrams(count: int) -> str:
    """``count`` flowcharts, a line of prose after each. Labels are new per reply, so no drawing is cached yet."""
    stamp = int(time.time())
    return "\n\n".join(
        f"```mermaid\nflowchart TD\n  R{k}[Request {stamp}.{k}] --> G{k}{{Allowed?}}\n  G{k} -->|yes| S{k}[Service]\n"
        f"  G{k} -->|no| X{k}[Refuse]\n  S{k} --> D{k}[(Store)]\n```\n\nAfter diagram {k}."
        for k in range(1, count + 1))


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
        return [_chunk({"role": "assistant", "tool_calls": [dict(_call({"command": command}), index=0)]}),
                _chunk({}, "tool_calls", usage=USAGE)]
    if step == "long-code":
        pieces = [LONG_CODE[i:i + 24] for i in range(0, len(LONG_CODE), 24)]
        return [_chunk({"role": "assistant", "content": p}) for p in pieces] + [_chunk({}, "stop", usage=USAGE)]
    words = REPLAY_ANSWER.split(" ")
    pieces = [w if i == 0 else f" {w}" for i, w in enumerate(words)]
    return [_chunk({"role": "assistant", "content": p}) for p in pieces] + [_chunk({}, "stop", usage=USAGE)]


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


def _step_script(text: str) -> str | None:
    """A turn's steps: written in its message, or kept by its exact text in the run's ``steps.json``."""
    found = STEPS.search(text)
    if found:
        return found.group(1)
    named = os.path.join(os.path.dirname(LOG), "steps.json")
    if not os.path.exists(named):
        return None
    with open(named, encoding="utf-8-sig") as file:
        return json.load(file).get(text.strip())


def scripted_step(msgs: list) -> tuple[list[dict], str, str] | None:
    """The calls, text and thought of the ``[[steps: ...]]`` step this request is for, if the turn has one."""
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=None)
    if last_user is None:
        return None
    script = _step_script(_text(msgs[last_user]))
    if not script:
        return None
    steps = script.split(" | ")
    done = sum(1 for m in msgs[last_user + 1:] if m.get("role") == "assistant")
    step = STEP.match(steps[min(done, len(steps) - 1)])
    if not step:
        return None
    commands = [c.strip() for c in (step["commands"] or "").split(" ; ") if c.strip()]
    calls = [dict(_call({"command": command}), id=f"call_{done}_{i}") for i, command in enumerate(commands)]
    return calls, step["text"], step["thought"] or ""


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


def _mark_tool_call(text: str, step: int, first: bool, tools: set) -> dict | None:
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

    def _stream_slowly(self, chunks: list[dict], delay: float) -> float:
        """Stream ``chunks`` one per ``delay``; return when the last one carrying output was written.

        That is when the complete answer (or tool call) reached the client. The trailing stop chunk
        and ``[DONE]`` carry nothing the user can see, so they never move the completion time.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        finished = time.time()
        for chunk in chunks:
            time.sleep(delay)
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            delta = chunk["choices"][0]["delta"]
            if delta.get("content") or delta.get("tool_calls"):
                finished = time.time()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True
        return finished

    def do_GET(self) -> None:
        self._send("application/json", json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        req = json.loads(raw or b"{}")
        msgs = req.get("messages") or [{}]
        calls = scripted_tool_calls(msgs)
        entry = {"t": time.time(), "path": self.path, "messages": len(msgs), "last_role": msgs[-1].get("role"),
                 "tools": bool(req.get("tools")), "tool_calls": len(calls)}
        # Dispatch precedence: rig-tool-call, then the replay markers (a streamed request with tools only;
        # streamed and logged with done_t before any [[slow]] delay, with the fixed usage), then [[slow]],
        # [[steps]], the tool loops, [[stream]], RIGFANOUT, the [delegate:..]] / [tool] marks and the default
        # reply, which reads the [cache:..] / [usage:none] / [upstream:..] marks or summarizes a tool-less call.
        replay = None if calls else _replay_step(req, msgs)
        if replay:
            done_t = self._stream_slowly(_replay_chunks(replay), 0.05)
            entry.update(replay=replay, done_t=done_t, turn=_turn(msgs))
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        if replay:
            return None
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), {})
        slow = SLOW.search(_text(last_user))
        if slow:
            time.sleep(int(slow.group(1)))
        usage = USAGE
        if calls:
            return self._tool_reply(req, calls, None, usage)
        script = scripted_step(msgs)
        if script is not None:
            time.sleep(1)
            return self._tool_reply(req, script[0], script[1], usage, script[2])
        scripted = _tool_call(msgs)
        if scripted is not None:
            call, text = scripted
            return self._tool_reply(req, [call], text, usage)
        lines = STREAM.search(_text(msgs[-1])) if msgs[-1].get("role") == "user" else None
        diagrams = DIAGRAMS.search(_text(msgs[-1])) if msgs[-1].get("role") == "user" else None
        if diagrams:
            return self._tool_reply(req, [], _diagrams(int(diagrams.group(1))), usage)
        if lines and req.get("stream"):
            return self._slow_stream(int(lines.group(1)), usage)
        text, step, first = _last_user(msgs)
        usage = _usage(text, step)
        tools = {(t.get("function") or {}).get("name") for t in req.get("tools") or [] if isinstance(t, dict)}
        fanout = _fanout_call(req, msgs)
        call = fanout["function"] if fanout else _mark_tool_call(text, step, first, tools) if tools else None
        if call is None and tools and CHILD.search(_user_text(msgs)):
            time.sleep(float(os.environ.get("RIG_CHILD_SECONDS", "4")))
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
