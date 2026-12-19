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
import re
import threading
import time
from contextvars import ContextVar, copy_context
from types import SimpleNamespace
from typing import Any, Iterable

from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOL_CALL_JSON_RE = re.compile(
    r"\{\s*\"id\"\s*:\s*\"[^\"]+\"\s*,\s*\"type\"\s*:\s*\"function\"\s*,\s*\"function\"\s*:\s*\{.*?\}\s*\}", re.DOTALL
)

_OPEN_TAG = "<tool_call>"
_CLOSE_TAG = "</tool_call>"
_TAG_START = re.compile(r"</?tool_call")

TOOL_CALL_CONTRACT = (
    "Available tools (OpenAI function schema). "
    "When using a tool, emit ONLY <tool_call>{...}</tool_call> with one JSON object "
    "containing id/type/function{name,arguments}. arguments must be a JSON string."
)

__all__ = [
    "ACTIVE_ACP_STREAM",
    "TOOL_CALL_BLOCK_RE",
    "TOOL_CALL_CONTRACT",
    "TOOL_CALL_JSON_RE",
    "ACPCompletionStream",
    "StreamChunks",
    "build_openai_tool_call",
    "completion_to_stream_chunks",
    "extract_stream_tool_calls",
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
    return (fn, name.strip()) if isinstance(fn, dict) and isinstance(name, str) and name.strip() else None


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
    removed so the assistant message doesn't show raw JSON. Bare-JSON fallback runs only when no XML block parsed."""
    if not isinstance(text, str) or not text.strip():
        return [], ""
    extracted: list[ChatCompletionMessageToolCall] = []
    consumed_spans: list[tuple[int, int]] = []
    for pattern, group in ((TOOL_CALL_BLOCK_RE, 1), (TOOL_CALL_JSON_RE, 0)):
        for m in pattern.finditer(text):
            call = _parse_tool_call(m.group(group), len(extracted) + 1)
            if call is not None:
                extracted.append(call)
            consumed_spans.append((m.start(), m.end()))
        if extracted:
            break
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


def _without_partial_tag(text: str) -> str:
    """Drop an unfinished prefix, including a split closing marker."""
    for length in range(min(len(text), len(_CLOSE_TAG) - 1), 0, -1):
        if text.endswith((_OPEN_TAG[:length], _CLOSE_TAG[:length])):
            return text[:-length]
    return text


def extract_stream_tool_calls(text: str) -> tuple[list[ChatCompletionMessageToolCall], str, bool]:
    """Stream-only parser: never use a bare-JSON fallback inside a broken tagged block."""
    calls, prose = [], []
    cursor = 0
    malformed = False
    while (tag := _TAG_START.search(text, cursor)) is not None:
        prose.append(text[cursor:tag.start()])
        start = tag.start() + len(_OPEN_TAG)
        # A literal closing marker in a JSON string must not release its payload.
        if not text.startswith(_OPEN_TAG, tag.start()):
            malformed = True
            break
        body = text[start:].lstrip()
        try:
            _, end = json.JSONDecoder().raw_decode(body)
        except (ValueError, RecursionError):
            malformed = True
            break
        rest = body[end:].lstrip()
        if not rest.startswith(_CLOSE_TAG):
            malformed = True
            break
        cursor = len(text) - len(rest) + len(_CLOSE_TAG)
        call = _parse_tool_call(body[:end], len(calls) + 1)
        if call is None:
            malformed = True
        else:
            calls.append(call)
    else:
        tail = _without_partial_tag(text[cursor:])
        malformed |= tail != text[cursor:]
        prose.append(tail)
    if not calls and not malformed:
        return (*extract_tool_calls_from_text(text), False)
    # Don't mine outside prose for bare executable calls if tagged syntax was used.
    visible = "\n".join(part for item in prose if (part := TOOL_CALL_JSON_RE.sub("", item).strip()))
    return calls, visible, malformed


class _StreamPrefix:
    """Emit only an irrevocable prefix; stage ambiguous XML/JSON until completion.

    Inspired by Alex Stein's tool-call stream filter in NousResearch/hermes-agent#101791.
    Here an ambiguous marker freezes prose so text never overtakes validation.
    """

    def __init__(self):
        self.sent: list[str] = []
        self.pending = ""
        self.staged = False

    def feed(self, text: str) -> str:
        if self.staged:
            return ""
        text = self.pending + text
        boundary = re.search(r"[<{]", text)
        self.staged = boundary is not None
        safe = text[:boundary.start()] if boundary else text
        if not self.sent:
            safe = safe.lstrip()
        visible = safe.rstrip()
        self.pending = safe[len(visible):]
        if visible:
            self.sent.append(visible)
        return visible

    def remainder(self, final: str | None) -> str | None:
        sent = "".join(self.sent)
        return final[len(sent):] if final and final.startswith(sent) else None


ACTIVE_ACP_STREAM: ContextVar[ACPCompletionStream | None] = ContextVar("active_acp_stream", default=None)
_CLOSED = object()


class ACPCompletionStream:
    """One worker runs the provider's normal completion path; one consumer sees deltas."""

    def __init__(self, client, model, complete, *, live: bool):
        self.client, self.model, self.live = client, model, live
        self._events: queue.Queue = queue.Queue()
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._process = None
        self._text, self._reasoning = _StreamPrefix(), _StreamPrefix()
        self._next_activity_at = 0.0
        scope = copy_context()
        self._worker = threading.Thread(target=scope.run, args=(self._produce, complete), name="acp-stream", daemon=True)
        self._worker.start()

    def _produce(self, complete):
        token = ACTIVE_ACP_STREAM.set(self)
        try:
            completion = complete()
            message = completion.choices[0].message
            message.content = self._text.remainder(message.content)
            message.reasoning = message.reasoning_content = self._reasoning.remainder(message.reasoning_content)
            for chunk in completion_to_stream_chunks(completion):
                self._events.put(chunk)
        except BaseException as exc:  # health: allow BLE001 -- Reraise the worker failure in the stream consumer.
            self._events.put(exc)
        finally:
            ACTIVE_ACP_STREAM.reset(token)
            self._events.put(_CLOSED)

    def forward_update(self, text: str, reasoning: str) -> None:
        if (text or reasoning) and not (self.live and self.emit(text=text, reasoning=reasoning)):
            self._note_activity()

    def emit(self, *, text: str, reasoning: str) -> bool:
        visible = self._text.feed(text) if text else None
        thought = self._reasoning.feed(reasoning) if reasoning else None
        if visible or thought:
            delta = SimpleNamespace(role="assistant", content=visible, reasoning=thought,
                                    reasoning_content=thought, tool_calls=None)
            self._events.put(SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)],
                                             model=self.model, usage=None))
            return True
        return False

    def _note_activity(self) -> None:
        """Coalesce real but withheld ACP updates before the managed stream consumes them."""
        with self._lock:
            now = time.monotonic()
            if not self._closed.is_set() and now >= self._next_activity_at:
                self._next_activity_at = now + 0.1  # No per-token status flood; reset liveness well inside the stale floor.
                self._events.put(SimpleNamespace(choices=[], model=self.model, usage=None,
                                                 hermes_acp_activity=True, hermes_acp_activity_live=self.live))

    def check_open(self) -> None:
        if self._closed.is_set():
            raise InterruptedError("ACP stream closed")

    def set_process(self, process) -> None:
        with self._lock:
            if process is not None:
                self.check_open()
            self._process = process

    def __iter__(self):
        while not self._closed.is_set():
            chunk = self._events.get()
            if chunk is _CLOSED or self._closed.is_set():
                return
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    def abort(self) -> None:
        """Wake both consumers without closing a pipe owned by another thread."""
        with self._lock:
            if self._closed.is_set():
                return
            self._closed.set()
            self._events.put(_CLOSED)
            if self._process is not None:
                self.client._abort_stream_process(self._process)

    def close(self) -> None:
        self.abort()
        if self._worker is not threading.current_thread():
            self._worker.join(timeout=2)
