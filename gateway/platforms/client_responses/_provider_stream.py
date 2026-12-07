"""Native provider stream collectors with callbacks for client-owned Responses."""

from contextlib import closing
from types import SimpleNamespace

from agent.auxiliary_client import _ChatStreamAccumulator, _CodexStreamGuard
from agent.auxiliary_codex_response import _parse_codex_final_response
from agent.auxiliary_stream_watchdog import chat_stream_windows, consume_chat_stream
from agent.codex_runtime import _consume_codex_event_stream
from agent.sdk_transform_bypass import bypass_sdk_request_transform


class _ClientChatAccumulator(_ChatStreamAccumulator):
    def __init__(self, model, emit):
        super().__init__(model=model)
        self.emit = emit

    def feed(self, chunk):
        progress = super().feed(chunk)
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            return progress
        delta = getattr(choices[0], "delta", None)
        text = getattr(delta, "content", None)
        if text:
            self.emit("text", text)
        for call in getattr(delta, "tool_calls", None) or []:
            function = getattr(call, "function", None)
            self.emit("call", {
                "index": call.index, "id": call.id,
                "name": getattr(function, "name", None),
                "arguments": getattr(function, "arguments", None) or "",
            })
        return progress


def chat_stream(client, request, emit):
    request = {**request, "stream": True, "stream_options": {"include_usage": True}}
    accumulator = _ClientChatAccumulator(request["model"], emit)
    with closing(client.chat.completions.create(**request)) as stream:
        consume_chat_stream(stream, accumulator, chat_stream_windows(client, request, None))
    if accumulator.finish_reason not in ("stop", "tool_calls"):
        raise ValueError("The provider stream ended without a completed response")
    return accumulator.finish()


class _CodexEventRelay:
    def __init__(self, emit, aliases):
        self.emit, self.aliases = emit, aliases
        self.calls = {}
        self.text = []
        self.completed = False

    def feed(self, event):
        kind = event.type
        if kind == "response.output_text.delta":
            self.text.append(event.delta)
            self.emit("text", event.delta)
        elif kind == "response.output_item.added" and event.item.type == "function_call":
            item = event.item
            self.calls[event.output_index] = item.arguments or ""
            self.emit("call", {
                "index": event.output_index, "id": item.call_id,
                "name": self.aliases.get(item.name, item.name), "arguments": item.arguments or "",
            })
        elif kind == "response.function_call_arguments.delta":
            index = event.output_index
            self.calls[index] = self.calls.get(index, "") + event.delta
            self.emit("call", {"index": index, "id": None, "name": None, "arguments": event.delta})
        elif kind == "response.output_item.done" and event.item.type == "function_call":
            self._finish_call(event)
        elif kind == "response.completed":
            self.completed = True

    def _finish_call(self, event):
        item, index = event.item, event.output_index
        emitted = self.calls.get(index, "")
        if not item.arguments.startswith(emitted):
            raise ValueError("Provider function arguments changed after streaming")
        self.emit("call", {
            "index": index, "id": item.call_id, "name": self.aliases.get(item.name, item.name),
            "arguments": item.arguments[len(emitted):],
        })
        self.calls[index] = item.arguments


def _codex_events(stream, guard, relay):
    for event in stream:
        guard.on_event(event)
        relay.feed(event)
        yield event


def codex_stream(completion, request, emit):
    payload, model, timeout = completion._build_responses_kwargs(request)
    aliases = payload.pop("_wire_aliases", {})
    issuer = payload.pop("_issuer_kind", None)
    wire_model = payload.get("model") or model
    relay = _CodexEventRelay(emit, aliases)
    guard = _CodexStreamGuard(completion._client, timeout)
    try:
        guard.start()
        stream = completion._client.responses.create(**bypass_sdk_request_transform({**payload, "stream": True}))
        guard.adopt_stream(stream)
        try:
            final = _consume_codex_event_stream(_codex_events(stream, guard, relay), model=wire_model)
        finally:
            guard.release_stream(stream)
    finally:
        guard.finish()
    if guard.timed_out.is_set():
        raise TimeoutError(guard.timeout_message())
    if not relay.completed or getattr(final, "status", None) != "completed":
        raise ValueError("The provider stream ended without response.completed")
    _, calls, usage, finish = _parse_codex_final_response(final, issuer_kind=issuer, issuer_model=wire_model)
    for call in calls or []:
        call.function.name = aliases.get(call.function.name, call.function.name)
    message = SimpleNamespace(content="".join(relay.text), tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)
