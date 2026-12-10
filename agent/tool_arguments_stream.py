"""Opt-in forwarding of streamed tool-call argument fragments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable


_TOOL_CALL_NAME = "tool_call"
_DEFERRED_TOOL_NAMES = frozenset({_TOOL_CALL_NAME, "mcp__tool_call"})
_MAX_DEFERRED_HEADER_CHARS = 8192
_MAX_PENDING_ARGUMENT_CHARS = 65536
_MAX_ARGUMENT_FRAGMENT_CHARS = 16384
_MAX_DEFERRED_NESTING = 128
# What an injected registry lookup can raise; the stream is an optional presentation channel, so any
# of these fails closed (the call simply is not streamed).
_LOOKUP_ERRORS = (ImportError, LookupError, RuntimeError, AttributeError, TypeError, ValueError)
_CLOSERS = {"{": "}", "[": "]"}
_DEFERRED_CALL_HEADER = re.compile(
    r'\s*\{\s*"calls"\s*:\s*\[\s*\{\s*"name"\s*:\s*("(?:\\.|[^"\\])*")\s*,\s*"arguments"\s*:\s*',
    re.DOTALL,
)


@dataclass(slots=True)
class _CallState:
    call_key: str
    call_index: int | None = None
    call_id: str | None = None
    tool_name: str | None = None
    plugin_id: str | None = None
    enabled: bool | None = None
    pending: list[str] = field(default_factory=list)
    pending_chars: int = 0
    pending_overflow: bool = False
    offset: int = 0
    final: bool = False
    deferred: _DeferredCallState | None = None


@dataclass(slots=True)
class _DeferredCallState:
    """Bounded parser state for the single local call accepted by ``tool_call``."""

    header: str = ""
    mode: str = "header"
    target_name: str | None = None
    target_plugin_id: str | None = None
    leading: str = ""
    child: _CallState | None = None
    stack: list[str] = field(default_factory=list)
    in_string: bool = False
    escaped: bool = False


def _open_string(state: _DeferredCallState, _char: str) -> bool:
    state.in_string = True
    return False


def _open_container(state: _DeferredCallState, char: str) -> bool:
    state.stack.append(_CLOSERS[char])
    if len(state.stack) > _MAX_DEFERRED_NESTING:
        state.mode = "invalid"
        return True
    return False


def _close_container(state: _DeferredCallState, char: str) -> bool:
    if not state.stack or state.stack[-1] != char:
        state.mode = "invalid"
        return True
    state.stack.pop()
    if not state.stack:
        state.mode = "complete"
        return True
    return False


# Structural character -> handler; a handler returns True when scanning must stop.
_STRUCTURE_HANDLERS = {
    '"': _open_string,
    "{": _open_container,
    "[": _open_container,
    "}": _close_container,
    "]": _close_container,
}


def _scan_string_char(state: _DeferredCallState, char: str) -> None:
    if state.escaped:
        state.escaped = False
    elif char == "\\":
        state.escaped = True
    elif char == '"':
        state.in_string = False


def _scan_arguments(state: _DeferredCallState, fragment: str) -> str:
    """Advance the bracket scanner over ``fragment``; returns the prefix that belongs to the arguments."""
    captured: list[str] = []
    for char in fragment:
        captured.append(char)
        if state.in_string:
            _scan_string_char(state, char)
            continue
        handler = _STRUCTURE_HANDLERS.get(char)
        if handler is not None and handler(state, char):
            break
    return "".join(captured)


class ToolArgumentsDeltaStream:
    """Build ordered, offset-stamped events for the calls whose tools opted in.

    The provider may send argument fragments before it sends the function name. Those fragments
    are held only until the name is known, then either forwarded or discarded according to the
    tool registry. Offsets use UTF-16 code units, matching ``message.delta``.
    """

    def __init__(
        self,
        *,
        session_id: str,
        turn_id: str,
        is_enabled: Callable[[str], bool],
        plugin_id_for_tool: Callable[[str], str | None] | None = None,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        self.session_id = str(session_id or "")
        self.turn_id = str(turn_id or "")
        self.is_enabled = is_enabled
        self.plugin_id_for_tool = plugin_id_for_tool or (lambda _name: None)
        self.emit = emit
        self._calls: dict[str, _CallState] = {}

    def _state(self, call_key: str) -> _CallState:
        key = str(call_key or "")
        if not key:
            raise ValueError("tool argument stream call_key must be non-empty")
        return self._calls.setdefault(key, _CallState(call_key=key))

    @staticmethod
    def _utf16_length(text: str) -> int:
        return len(text.encode("utf-16-le")) // 2

    def _resolve(self, state: _CallState, *, call_index=None, call_id=None, tool_name=None) -> None:
        if call_index is not None:
            state.call_index = call_index
        if isinstance(call_id, str) and call_id:
            state.call_id = call_id
        if state.deferred is not None and state.deferred.child is not None:
            state.deferred.child.call_index = state.call_index
            state.deferred.child.call_id = state.call_id
        if not state.tool_name and isinstance(tool_name, str) and tool_name:
            state.tool_name = tool_name
            if state.pending_overflow:
                state.enabled = False
                state.pending.clear()
                return
            if tool_name in _DEFERRED_TOOL_NAMES:
                state.deferred = _DeferredCallState()
                pending, state.pending = state.pending, []
                state.pending_chars = 0
                for fragment in pending:
                    self._feed_deferred(state, fragment)
                return
            try:
                state.plugin_id = self.plugin_id_for_tool(tool_name)
                state.enabled = bool(self.is_enabled(tool_name) and state.plugin_id)
            except _LOOKUP_ERRORS:
                state.enabled = False
            if state.enabled and not state.pending_overflow:
                pending, state.pending = state.pending, []
                state.pending_chars = 0
                for fragment in pending:
                    self._emit_fragment(state, fragment)
            else:
                state.pending.clear()

    def _emit_fragment(self, state: _CallState, fragment: str) -> None:
        for start in range(0, len(fragment), _MAX_ARGUMENT_FRAGMENT_CHARS):
            part = fragment[start:start + _MAX_ARGUMENT_FRAGMENT_CHARS]
            self.emit({
                "session_id": self.session_id,
                "plugin_id": state.plugin_id,
                "turn_id": self.turn_id,
                "call_key": state.call_key,
                "call_index": state.call_index,
                "call_id": state.call_id,
                "tool_name": state.tool_name,
                "fragment": part,
                "offset": state.offset,
                "final": False,
                "aborted": False,
            })
            state.offset += self._utf16_length(part)

    def feed(self, *, call_key: str, call_index=None, call_id=None, tool_name=None, fragment: str) -> None:
        state = self._state(call_key)
        if state.final:
            return
        self._resolve(state, call_index=call_index, call_id=call_id, tool_name=tool_name)
        if not isinstance(fragment, str) or not fragment:
            return
        if state.tool_name in _DEFERRED_TOOL_NAMES:
            self._feed_deferred(state, fragment)
        elif state.enabled is True:
            self._emit_fragment(state, fragment)
        elif state.enabled is None:
            size = self._utf16_length(fragment)
            if state.pending_chars + size > _MAX_PENDING_ARGUMENT_CHARS:
                state.pending.clear()
                state.pending_chars = 0
                state.pending_overflow = True
            elif not state.pending_overflow:
                state.pending.append(fragment)
                state.pending_chars += size

    def finish(self, call_key: str, *, call_index=None, call_id=None, tool_name=None, aborted: bool = False) -> None:
        state = self._state(call_key)
        if state.final:
            return
        self._resolve(state, call_index=call_index, call_id=call_id, tool_name=tool_name)
        state.final = True
        if state.tool_name in _DEFERRED_TOOL_NAMES:
            deferred = state.deferred
            child = deferred.child if deferred is not None else None
            if child is not None and deferred is not None:
                self._finish_child(child, aborted=aborted or deferred.mode == "invalid")
            if deferred is not None:
                deferred.header = ""
                deferred.leading = ""
            return
        if state.enabled is not True:
            state.pending.clear()
            state.pending_chars = 0
            return
        self.emit({
            "session_id": self.session_id,
            "plugin_id": state.plugin_id,
            "turn_id": self.turn_id,
            "call_key": state.call_key,
            "call_index": state.call_index,
            "call_id": state.call_id,
            "tool_name": state.tool_name,
            "fragment": "",
            "offset": state.offset,
            "final": True,
            "aborted": bool(aborted),
        })

    def _finish_child(self, state: _CallState, *, aborted: bool) -> None:
        if state.final:
            return
        state.final = True
        self.emit({
            "session_id": self.session_id,
            "plugin_id": state.plugin_id,
            "turn_id": self.turn_id,
            "call_key": state.call_key,
            "call_index": state.call_index,
            "call_id": state.call_id,
            "tool_name": state.tool_name,
            "fragment": "",
            "offset": state.offset,
            "final": True,
            "aborted": bool(aborted),
        })

    def _feed_deferred(self, state: _CallState, fragment: str) -> None:
        deferred = state.deferred
        if deferred is None or deferred.mode in {"complete", "ignored", "invalid"}:
            return
        if deferred.mode == "header":
            deferred.header += fragment
            if len(deferred.header) > _MAX_DEFERRED_HEADER_CHARS:
                deferred.header = ""
                deferred.mode = "ignored"
                return
            match = _DEFERRED_CALL_HEADER.match(deferred.header)
            if match is None:
                return
            try:
                target_name = json.loads(match.group(1))
                target_plugin_id = self.plugin_id_for_tool(target_name) if isinstance(target_name, str) else None
                enabled = isinstance(target_name, str) and bool(
                    self.is_enabled(target_name) and target_plugin_id)
            except _LOOKUP_ERRORS:
                enabled = False
                target_name = None
                target_plugin_id = None
            if not enabled:
                deferred.header = ""
                deferred.mode = "ignored"
                return
            deferred.target_name = target_name
            deferred.target_plugin_id = target_plugin_id
            tail = deferred.header[match.end():]
            deferred.header = ""
            deferred.mode = "argument-start"
            self._capture_deferred(state, tail)
            return
        self._capture_deferred(state, fragment)

    def _start_capture(self, parent: _CallState, deferred: _DeferredCallState, fragment: str) -> str | None:
        """Leave ``argument-start``: returns the fragment from the opening brace, or None to wait/stop."""
        index = next((i for i, char in enumerate(fragment) if char not in " \t\r\n"), None)
        if index is None:
            deferred.leading += fragment
            if len(deferred.leading) > _MAX_DEFERRED_HEADER_CHARS:
                deferred.leading = ""
                deferred.mode = "ignored"
            return None
        if fragment[index] != "{":
            deferred.leading = ""
            deferred.mode = "ignored"
            return None
        child = _CallState(
            call_key=f"{parent.call_key}:deferred:0",
            call_index=parent.call_index,
            call_id=parent.call_id,
            tool_name=deferred.target_name,
            plugin_id=deferred.target_plugin_id,
            enabled=True,
        )
        deferred.child = child
        self._emit_fragment(child, '{"calls":[{"name":'
                            + json.dumps(deferred.target_name, ensure_ascii=False)
                            + ',"arguments":')
        deferred.mode = "capturing"
        return fragment[index:]

    def _capture_deferred(self, parent: _CallState, fragment: str) -> None:
        deferred = parent.deferred
        if deferred is None or deferred.mode in {"complete", "ignored", "invalid"}:
            return
        if deferred.mode == "argument-start":
            started = self._start_capture(parent, deferred, fragment)
            if started is None:
                return
            fragment = started
        child = deferred.child
        if child is None:
            return
        captured = _scan_arguments(deferred, fragment)
        if captured:
            self._emit_fragment(child, captured)
        if deferred.mode == "complete":
            self._emit_fragment(child, "}]}")

    def finish_all(self, *, aborted: bool = False) -> None:
        for call_key in tuple(self._calls):
            self.finish(call_key, aborted=aborted)


def for_agent(agent: Any) -> ToolArgumentsDeltaStream | None:
    """Return a stream only for a gateway-enabled agent with the new event callback."""
    if not callable(getattr(agent, "tool_arguments_delta_callback", None)):
        return None
    emit = getattr(agent, "_fire_tool_arguments_delta", None)
    if not callable(emit):
        return None

    def _entry_for(tool_name: str):
        try:
            from tools.registry import registry

            return registry.get_entry(tool_name)
        except _LOOKUP_ERRORS:
            return None

    def is_enabled(tool_name: str) -> bool:
        entry = _entry_for(tool_name)
        return bool(entry and getattr(entry, "stream_arguments", False))

    def plugin_id_for_tool(tool_name: str) -> str | None:
        entry = _entry_for(tool_name)
        return getattr(entry, "owner_plugin_id", None) if entry and getattr(entry, "stream_arguments", False) else None

    return ToolArgumentsDeltaStream(
        session_id=getattr(agent, "session_id", "") or "",
        turn_id=getattr(agent, "_current_turn_id", "") or "",
        is_enabled=is_enabled,
        plugin_id_for_tool=plugin_id_for_tool,
        emit=emit,
    )


def attach_chat_completions_stream(agent: Any, holder: dict) -> Callable[..., None] | None:
    """Park a stream for ``agent`` in ``holder`` (closed with the managed stream) and return the
    accumulator's ``on_arguments_delta`` hook, or None when the agent does not stream arguments."""
    stream = for_agent(agent)
    if stream is None:
        return None
    holder["tool_arguments_stream"] = stream
    holder["tool_arguments_aborted"] = True

    def on_delta(index, call_id, tool_name, fragment):
        stream.feed(call_key=f"index:{index}", call_index=index, call_id=call_id,
                    tool_name=tool_name, fragment=fragment)

    return on_delta


def settle_chat_completions_stream(holder: dict, *, aborted: bool) -> None:
    """Record whether the finished chat-completions stream ended cleanly (no-op without a stream)."""
    if "tool_arguments_stream" in holder:
        holder["tool_arguments_aborted"] = bool(aborted)


class AnthropicToolArguments:
    """Feeds Anthropic ``tool_use`` blocks and ``input_json_delta`` events to a stream, if any."""

    def __init__(self, agent: Any) -> None:
        self._stream = for_agent(agent)
        self._calls: dict[Any, tuple[str, Any, Any]] = {}

    def block_started(self, event: Any, block: Any) -> None:
        if self._stream is None:
            return
        index = getattr(event, "index", None)
        call_key = f"index:{index}" if index is not None else f"block:{len(self._calls)}"
        call_id, tool_name = getattr(block, "id", None), getattr(block, "name", None)
        self._calls[index] = (call_key, call_id, tool_name)
        self._stream.feed(call_key=call_key, call_index=index if isinstance(index, int) else None,
                          call_id=call_id, tool_name=tool_name, fragment="")

    def observe_delta(self, event: Any, delta: Any) -> None:
        """Forward an ``input_json_delta``; any other delta type is not tool arguments."""
        if self._stream is None or getattr(delta, "type", None) != "input_json_delta":
            return
        index = getattr(event, "index", None)
        call = self._calls.get(index)
        if call is None:
            return
        call_key, call_id, tool_name = call
        self._stream.feed(call_key=call_key, call_index=index if isinstance(index, int) else None,
                          call_id=call_id, tool_name=tool_name,
                          fragment=getattr(delta, "partial_json", "") or "")

    def finish_all(self, *, aborted: bool) -> None:
        if self._stream is not None:
            self._stream.finish_all(aborted=bool(aborted))
