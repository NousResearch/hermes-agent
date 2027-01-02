"""An SDK plugin gets every model-call event, whatever the provider put in the request, and the reply's reasoning."""

import base64
import json
import os
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from types import SimpleNamespace

import pytest

from hermes_cli import plugins
from hermes_cli.plugin_sdk.delivery import SdkCallback
from hermes_sdk import hooks, projection
from hermes_sdk.middleware import ModelRequest
from run_agent import AIAgent
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_OBSERVER = """
import os
from hermes_sdk import Plugin, ToolCall, hooks

plugin = Plugin()
SEEN = {"started": [], "finished": [], "failed": []}


@plugin.on(hooks.model.request.started)
def started(ctx, event):
    SEEN["started"].append(event.request_messages)


@plugin.on(hooks.model.request.finished)
def finished(ctx, event):
    SEEN["finished"].append(event.assistant_message)


@plugin.on(hooks.model.request.failed)
def failed(ctx, event):
    SEEN["failed"].append(event.error)


@plugin.tool
def model_events(ctx: ToolCall):
    return {"pid": os.getpid(), **SEEN}
"""
_IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


class _Converse:
    """The Bedrock runtime client: records each request and answers with signed and sealed reasoning."""

    def __init__(self) -> None:
        self.requests = []

    def converse(self, **request):
        self.requests.append(request)
        return {
            "output": {"message": {"role": "assistant", "content": [
                {"reasoningContent": {"reasoningText": {"text": "It is one pixel.", "signature": "SIGNATURE"}}},
                {"reasoningContent": {"redactedContent": b"SEALED"}},
                {"text": "A pixel."}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}

    def converse_stream(self, **request):
        message = self.converse(**request)["output"]["message"]["content"]
        reasoning = message[0]["reasoningContent"]["reasoningText"]
        return {"stream": [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": reasoning["text"]}}}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {
                "reasoningContent": {"signature": reasoning["signature"]}}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"reasoningContent": {"redactedContent": b"SEALED"}}}},
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"text": "A pixel."}}},
            {"contentBlockStop": {"contentBlockIndex": 2}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}}}]}


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_bedrock_turn_with_an_image_reaches_the_plugin(tmp_path, monkeypatch, isolation):
    _home_with_plugins(tmp_path, monkeypatch, {"observer": _OBSERVER}, isolation=isolation)
    client = _Converse()
    monkeypatch.setattr("agent.bedrock_adapter._get_bedrock_runtime_client", lambda *args, **kwargs: client)
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        agent = AIAgent(
            api_key="aws-sdk", base_url="https://bedrock-runtime.us-east-1.amazonaws.com", provider="bedrock",
            api_mode="bedrock_converse", model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", quiet_mode=True,
            skip_context_files=True, skip_memory=True, enabled_toolsets=["file"], max_iterations=1)
        result = agent.run_conversation([
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(_IMAGE).decode()}}])
        seen = json.loads(handle_function_call("model_events", {}))
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()
    assert result["final_response"] == "A pixel."
    assert (seen["pid"] != os.getpid()) == (isolation == "host")
    sent = client.requests[-1]  # the first one asks Bedrock for the context length
    [image] = [block["image"] for block in sent["messages"][0]["content"] if "image" in block]
    assert image["source"]["bytes"] == _IMAGE  # the provider still gets the picture itself
    [messages] = seen["started"]
    [shown] = [block["image"] for block in messages[0]["content"] if "image" in block]
    assert shown == {"format": "png", "source": {"bytes": f"<{len(_IMAGE)} bytes>"}}
    [reply] = seen["finished"]
    assert (reply["content"], reply["reasoning"]) == ("A pixel.", "It is one pixel.")
    assert "SIGNATURE" not in json.dumps(seen) and "SEALED" not in json.dumps(seen)
    assert seen["failed"] == []


class _Tier(Enum):
    FAST = "fast"


class _Live:
    def __repr__(self) -> str:
        return "<client key=SECRET>"


_ODD = {
    "bytes": b"abc", "bytearray": bytearray(b"ab"), "view": memoryview(b"a"), "decimal": Decimal("0.0042"),
    "fraction": Fraction(1, 4), "nan": float("nan"), "infinity": [float("inf"), Decimal("sNaN"), Decimal("1e999")],
    "enum": _Tier.FAST, "set": {1}, "object": _Live(), 7: "integer key", _Tier.FAST: "other key", "text": "kept",
}
_PLAIN = {
    "bytes": "<3 bytes>", "bytearray": "<2 bytes>", "view": "<1 bytes>", "decimal": 0.0042, "fraction": 0.25,
    "nan": None, "infinity": [None, None, None], "enum": "fast", "set": [1], "object": "<_Live>",
    "7": "integer key", "<_Tier>": "other key", "text": "kept",
}
_ATTEMPT = {"session_id": "s", "model": "m", "provider": "p", "api_call_count": 1, "started_at": 1.0}
_ENDED = {"ended_at": 2.0, "api_duration": 1.0}
_COUNTS = {"message_count": 1, "assistant_content_chars": 2, "assistant_tool_call_count": 0}
_SENDING = {"retry_count": 0, "message_count": 1, "tool_count": 0, "approx_input_tokens": 1, "request_char_count": 1}
_AUX = {"aux_task": "vision", "streaming": False, "retry_count": 0}


@pytest.mark.parametrize(("hook", "field", "odd", "payload"), [
    (hooks.model.request.started, "request_messages", [_ODD],
     {**_SENDING, "user_message": "hi", "conversation_history": []}),
    (hooks.model.request.finished, "moa_references", [_ODD],
     {**_ENDED, **_COUNTS, "assistant_message": {"role": "assistant", "content": "hi"}}),
    (hooks.model.request.failed, "error", _ODD, _ENDED),
    (hooks.model.auxiliary.started, "request_messages", [_ODD], {**_SENDING, **_AUX}),
    (hooks.model.auxiliary.finished, "usage", _ODD, {**_ENDED, **_COUNTS, **_AUX}),
], ids=lambda value: value.name if isinstance(value, hooks.Hook) else "")
def test_values_that_are_not_json_are_replaced_in_model_call_events(hook, field, odd, payload):
    [event] = _delivered(hook, **_ATTEMPT, **payload, **{field: odd})
    assert getattr(event, field) == (_PLAIN if isinstance(odd, dict) else [_PLAIN])


def test_every_other_event_and_middleware_still_refuses_them():
    for value in (b"abc", Decimal("0.1"), float("nan"), {1}, {7: "x"}, _Live()):
        with pytest.raises((TypeError, ValueError)):
            projection.thaw(value)
        with pytest.raises((TypeError, ValueError)):
            projection.project(ModelRequest, {"request": {"messages": [value]}, "original_request": {}})
        with pytest.raises((TypeError, ValueError)):
            hooks.tool.observe_call.snapshot({"tool_name": "t", "args": {"value": value}})
    # The size and nesting limits hold for model-call events too.
    loop: list[object] = []
    loop.append(loop)
    with pytest.raises(projection.UnrepresentableValue):
        hooks.model.request.failed.snapshot({**_ATTEMPT, **_ENDED, "error": {"loop": loop}})


def _delivered(hook, **payload):
    events = []
    SdkCallback(lambda event, _session_id: events.append(event), hook)(**payload)
    return events


@pytest.mark.parametrize(("fields", "expected"), [
    ({"reasoning": "plan"}, "plan"),
    ({"reasoning_content": "plan"}, "plan"),
    ({"reasoning_details": [
        {"type": "reasoning.text", "text": "plan", "signature": "SEALED"},
        {"type": "reasoning.encrypted", "data": "SEALED"}, {"type": "redacted_thinking", "data": "SEALED"}]}, "plan"),
    ({"codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "SEALED"}]}, None),
    ({"reasoning_content": "plan\n__ENCRYPTED_REASONING__id=rs_0abc\ngAAAAASEALED"}, "plan"),
    ({"reasoning": "__ENCRYPTED_REASONING__id=rs_0abc\ngAAAAASEALED"}, None),
    ({"reasoning": {"encrypted_content": "SEALED"}}, None),
    ({"reasoning_details": [{"type": "reasoning", "content": {"encrypted_content": "SEALED"}}]}, None),
    ({"reasoning": {"text": "plan", "signature": "SEALED"}}, "plan"),
    ({}, None),
])
def test_a_reply_shows_readable_reasoning_only(fields, expected):
    message = SimpleNamespace(role="assistant", content="hi", tool_calls=None, **fields)
    [event] = _delivered(hooks.model.request.finished, **_ATTEMPT, **_ENDED, **_COUNTS, assistant_message=message)
    assert event.assistant_message == {
        "role": "assistant", "content": "hi", "tool_calls": None, "reasoning": expected}
