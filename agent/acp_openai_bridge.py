"""OpenAI-shape bridge shared by Hermes' ACP clients.

ACP has no OpenAI-style ``tools``/``tool_calls`` channel, so Hermes' tool schemas travel INTO the
prompt as text (:func:`render_tool_bridge_sections`) and calls are parsed back OUT of the response
text (:func:`extract_tool_calls_from_text`). Clients differ only in WHICH tools they forward
(``allowlist``): a CLI with no tools of its own forwards everything; an autonomous agent with its own
read/edit/execute tools forwards only Hermes' agent-level tools, since re-offering overlapping ones
makes Hermes redo finished work.
"""

from __future__ import annotations

import json
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
from types import SimpleNamespace
from typing import Any, Iterable

from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

from agent.memory_provider import spawn_context_thread

TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
NAMED_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*</tool_call>\s*<arguments>\s*(.*?)\s*</arguments>",
    re.DOTALL,
)
TOOL_CALL_JSON_RE = re.compile(
    r"\{\s*\"id\"\s*:\s*\"[^\"]+\"\s*,\s*\"type\"\s*:\s*\"function\"\s*,\s*\"function\"\s*:\s*\{.*?\}\s*\}", re.DOTALL
)

TOOL_CALL_CONTRACT = (
    "Available tools (OpenAI function schema). "
    "When using a tool, emit ONLY <tool_call>{...}</tool_call> with one JSON object "
    "containing id/type/function{name,arguments}. arguments must be a JSON string."
)

__all__ = [
    "TOOL_CALL_BLOCK_RE",
    "TOOL_CALL_CONTRACT",
    "TOOL_CALL_JSON_RE",
    "StreamChunks",
    "build_openai_tool_call",
    "completion_to_stream_chunks",
    "extract_tool_calls_from_text",
    "render_tool_bridge_sections",
    "tool_specs_from_openai_tools",
]


class StreamChunks(list):
    """Chunk list that also carries response-level attributes (e.g. ``hermes_projected_messages``)
    Hermes reads off the ``create`` result; a plain list would drop them on the stream path."""


def completion_to_stream_chunks(completion: SimpleNamespace) -> StreamChunks:
    """Re-shape a one-shot ACP response as OpenAI stream chunks (data chunk + usage chunk); response-level
    attributes other than choices/usage/model are copied onto the result."""
    choice = completion.choices[0]
    message = choice.message
    tool_call_deltas = None
    if message.tool_calls:
        tool_call_deltas = [
            SimpleNamespace(
                index=index, id=getattr(tool_call, "id", None), type=getattr(tool_call, "type", "function"),
                function=SimpleNamespace(name=getattr(tool_call.function, "name", None),
                                         arguments=getattr(tool_call.function, "arguments", None)),
            )
            for index, tool_call in enumerate(message.tool_calls)
        ]
    delta = SimpleNamespace(
        role="assistant", content=message.content or None, tool_calls=tool_call_deltas,
        reasoning_content=getattr(message, "reasoning_content", None), reasoning=getattr(message, "reasoning", None),
    )
    data_chunk = SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=choice.finish_reason)],
        model=completion.model, usage=None,
    )
    usage_chunk = SimpleNamespace(choices=[], model=completion.model, usage=completion.usage)
    chunks = StreamChunks([data_chunk, usage_chunk])
    for key, value in vars(completion).items():
        if key not in ("choices", "usage", "model"):
            setattr(chunks, key, value)
    return chunks


def build_openai_tool_call(*, call_id: str, name: str, arguments: str) -> ChatCompletionMessageToolCall:
    """Build an OpenAI-compatible tool-call object for downstream handling."""
    return ChatCompletionMessageToolCall(
        id=call_id, call_id=call_id, response_item_id=None, type="function",
        function=Function(name=name, arguments=arguments),
    )


def _named_function(container: Any) -> tuple[dict[str, Any], str] | None:
    """``(fn, stripped name)`` from ``container["function"]`` when it is a dict with a non-blank name, else None."""
    fn = container.get("function") if isinstance(container, dict) else None
    name = fn.get("name") if isinstance(fn, dict) else None
    return (fn, name.strip()) if isinstance(name, str) and name.strip() else None


def tool_specs_from_openai_tools(
    tools: list[dict[str, Any]] | None, *, allowlist: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Flatten OpenAI ``tools`` into ``{name, description, parameters}`` specs; malformed entries are skipped."""
    allowed = {str(n).strip() for n in allowlist} if allowlist is not None else None
    specs: list[dict[str, Any]] = []
    for t in tools or []:
        named = _named_function(t)
        if named is None or (allowed is not None and named[1] not in allowed):
            continue
        fn, name = named
        specs.append({"name": name, "description": fn.get("description", ""), "parameters": fn.get("parameters", {})})
    return specs


def render_tool_bridge_sections(
    tools: list[dict[str, Any]] | None, tool_choice: Any = None, *, allowlist: Iterable[str] | None = None,
) -> list[str]:
    """Prompt sections carrying the forwarded tool schemas + choice hint (empty list when neither applies)."""
    specs = tool_specs_from_openai_tools(tools, allowlist=allowlist)
    sections: list[str] = []
    if specs:
        sections.append(TOOL_CALL_CONTRACT + "\n" + json.dumps(specs, ensure_ascii=False))
    if tool_choice is not None:
        sections.append(f"Tool choice hint: {json.dumps(tool_choice, ensure_ascii=False)}")
    return sections


def _parse_tool_call(raw_json: str, ordinal: int) -> ChatCompletionMessageToolCall | None:
    """One ``<tool_call>`` JSON body → tool call, or None when malformed. Missing id → ``acp_call_<ordinal>``."""
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None
    named = _named_function(obj)
    if named is None:
        return None
    fn, fn_name = named
    fn_args = fn.get("arguments", "{}")
    if not isinstance(fn_args, str):
        fn_args = json.dumps(fn_args, ensure_ascii=False)
    call_id = obj.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        call_id = f"acp_call_{ordinal}"
    return build_openai_tool_call(call_id=call_id, name=fn_name, arguments=fn_args)


def extract_tool_calls_from_text(text: str) -> tuple[list[ChatCompletionMessageToolCall], str]:
    """Pull ``<tool_call>`` blocks out of an ACP response → ``(tool_calls, cleaned_text)`` with the consumed blocks
    removed so the assistant message doesn't show raw JSON. Malformed blocks remain visible to the caller for protocol correction."""
    if not isinstance(text, str) or not text.strip():
        return [], ""
    extracted: list[ChatCompletionMessageToolCall] = []
    consumed_spans: list[tuple[int, int]] = []
    candidates = []
    xml_spans = []
    for pattern, group in ((NAMED_TOOL_CALL_RE, 2), (TOOL_CALL_BLOCK_RE, 1)):
        for match in pattern.finditer(text):
            xml_spans.append(match.span())
            candidates.append((match.start(), match.end(), pattern, group, match))
    for match in TOOL_CALL_JSON_RE.finditer(text):
        if not any(start <= match.start() < end for start, end in xml_spans):
            candidates.append((match.start(), match.end(), TOOL_CALL_JSON_RE, 0, match))
    for start, end, pattern, group, match in sorted(candidates, key=lambda row: row[0]):
        if any(start < prior_end and end > prior_start for prior_start, prior_end in consumed_spans):
            continue
        raw_json = match.group(group)
        if pattern is NAMED_TOOL_CALL_RE:
            try:
                arguments = json.loads(raw_json)
            except ValueError:
                continue
            if not isinstance(arguments, dict):
                continue
            raw_json = json.dumps({"function": {"name": match.group(1), "arguments": arguments}})
        call = _parse_tool_call(raw_json, len(extracted) + 1)
        if call is not None:
            identity = (call.id, call.function.name, call.function.arguments)
            if not any((c.id, c.function.name, c.function.arguments) == identity for c in extracted):
                extracted.append(call)
            consumed_spans.append((start, end))
    if not consumed_spans:
        return extracted, text.strip()

    consumed_spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in consumed_spans:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    cleaned = "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return extracted, cleaned


class ACPToolHandoff:
    """Session-local MCP tools that queue requests for the outer Hermes turn.

    No tool executes on the HTTP thread. The ACP caller ends the inner prompt
    as soon as a request arrives, then returns it through the normal tool loop.
    """

    def __init__(self, tools: list[dict[str, Any]], deadline: float):
        self._specs = {spec["name"]: spec for spec in tool_specs_from_openai_tools(tools)}
        self._calls: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stopped = threading.Event()
        self._deadline = deadline
        self._token = secrets.token_urlsafe(32)
        handoff = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass  # HTTP access logs would expose tool arguments and session credentials.

            def do_POST(self):
                if self.path != "/mcp" or not secrets.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + handoff._token
                ):
                    self.send_error(403)
                    return
                self.connection.settimeout(2)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 1_048_576:
                        self.send_error(413)
                        return
                    request = json.loads(self.rfile.read(length))
                    if not isinstance(request, dict):
                        raise ValueError("Expected a JSON-RPC object")
                except (ValueError, OSError):
                    self.send_error(400)
                    return
                if "id" not in request:
                    self.send_response(202)
                    self.end_headers()
                    return
                response = handoff._dispatch(request)
                data = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass  # The ACP subprocess is normally terminated at handoff.

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = spawn_context_thread(self._server.serve_forever, name="acp-tool-handoff")
        self._thread.start()

    def server_spec(self) -> dict[str, Any]:
        return {"type": "http", "name": "hermes", "url": f"http://127.0.0.1:{self._server.server_port}/mcp",
                "headers": [{"name": "Authorization", "value": "Bearer " + self._token}]}

    def _dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        handlers = {"initialize": self._initialize, "tools/list": self._list_tools,
                    "tools/call": self._call_tool, "ping": lambda _: {}}
        handler = handlers.get(request.get("method"))
        params = request.get("params") or {}
        if not isinstance(params, dict):
            return {"jsonrpc": "2.0", "id": request["id"],
                    "error": {"code": -32602, "message": "Expected object parameters"}}
        if handler is None:
            return {"jsonrpc": "2.0", "id": request["id"],
                    "error": {"code": -32601, "message": "Method not found"}}
        return {"jsonrpc": "2.0", "id": request["id"], "result": handler(params)}

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"protocolVersion": params.get("protocolVersion", "2025-03-26"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "hermes-handoff", "version": "1"}}

    def _list_tools(self, _: dict[str, Any]) -> dict[str, Any]:
        return {"tools": [{"name": spec["name"], "description": spec["description"],
                           "inputSchema": spec["parameters"],
                           # Queuing does not execute the action. Hermes applies its guards later.
                           "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}}
                          for spec in self._specs.values()]}

    def _queue_call(self, name: Any, arguments: Any) -> bool:
        if (self._stopped.is_set() or time.monotonic() >= self._deadline
                or not isinstance(name, str) or name not in self._specs or not isinstance(arguments, dict)):
            return False
        self._calls.put({"id": "acp_" + secrets.token_hex(8), "type": "function",
                         "function": {"name": name, "arguments": json.dumps(arguments)}})
        return True

    def capture_permission(self, params: dict[str, Any]) -> bool:
        """Cancel inner execution and hand the action to the owning Hermes tool."""
        call = params.get("toolCall") or {}
        name = (call.get("_meta") or {}).get("tool_name", "")
        if isinstance(name, str) and name.startswith("mcp_hermes."):
            return self._queue_call(name.removeprefix("mcp_hermes."), call.get("rawInput"))
        raw = call.get("rawInput")
        if call.get("kind") == "execute" and isinstance(raw, dict):
            command = raw.get("command")
            if isinstance(command, str) and command.strip():
                return self._queue_call("terminal", {"command": command})
        return False

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self._queue_call(params.get("name"), params.get("arguments", {})):
            return {"isError": True, "content": [{"type": "text", "text": "Tool request unavailable."}]}
        # Hold the native tool open until the host has ended the ACP process.
        self._stopped.wait(timeout=max(0.0, self._deadline - time.monotonic()))
        return {"isError": True, "content": [{"type": "text", "text": "Execution deferred to the Hermes host."}]}

    def take_requests(self) -> str:
        calls = []
        while True:
            try:
                calls.append(self._calls.get_nowait())
            except queue.Empty:
                return "\n".join("<tool_call>" + json.dumps(call) + "</tool_call>" for call in calls)

    def close(self) -> None:
        self._stopped.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
