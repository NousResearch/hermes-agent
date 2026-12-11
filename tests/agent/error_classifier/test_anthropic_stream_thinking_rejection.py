"""Anthropic HTTP-200 stream errors get the signed-thinking repair (#168248)."""

import json

import anthropic
import httpx
import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from run_agent import AIAgent
from tests.fakes.providers.anthropic_messages import (
    MODEL_ID,
    ApiError,
    Reply,
    Text,
    Thinking,
    _event_bytes,
    error_envelope,
    stream_events,
)

_SIGNATURE = "EqRejected+/Sig=="
_REJECTION = "messages.1.content.0: Invalid `signature` in `thinking` block"


def _sse(events):
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=events
    )


@pytest.mark.parametrize(
    "start_events", [0, 1, 2], ids=["first-frame", "after-start", "after-ping"]
)
def test_resumed_turn_recovers_from_in_stream_thinking_rejection(
    monkeypatch, start_events
):
    payloads = []

    def respond(request):
        assert request.url.path == "/v1/messages"
        payload = json.loads(request.content)
        payloads.append(payload)
        if len(payloads) == 1:
            reply = Reply([Thinking("First thought", _SIGNATURE), Text("First answer")])
        else:
            reply = Reply([Text("Recovered answer")])
        # The fixture pairs every block with a tool ID, even when no tools are used.
        events = stream_events(reply, [""] * len(reply.blocks))
        if _SIGNATURE in json.dumps(payload["messages"]):
            body = error_envelope(ApiError(400, "invalid_request_error", _REJECTION))
            prefix = b"".join(map(_event_bytes, events[:start_events]))
            return _sse(prefix + f"event: error\ndata: {json.dumps(body)}\n\n".encode())
        return _sse(b"".join(map(_event_bytes, events)))

    def build_client(self, *, reason):
        return anthropic.Anthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )

    monkeypatch.setattr(AIAgent, "_create_request_anthropic_client", build_client)
    agent = AIAgent(
        model=MODEL_ID,
        provider="anthropic",
        api_mode="anthropic_messages",
        base_url="https://api.anthropic.com",
        api_key="test-key",
        enabled_toolsets=[],
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        max_iterations=3,
    )
    try:
        first = agent.run_conversation("First question")
        assert first["final_response"] == "First answer"
        second = agent.run_conversation(
            "Second question", conversation_history=first["messages"]
        )
        assert second["final_response"] == "Recovered answer"
        assert len(payloads) == 3
        assert _SIGNATURE in json.dumps(payloads[1]["messages"])
        assert _SIGNATURE not in json.dumps(payloads[2]["messages"])
        assert "First answer" in json.dumps(payloads[2]["messages"])
        third = agent.run_conversation(
            "Third question", conversation_history=second["messages"]
        )
        assert third["final_response"] == "Recovered answer"
        assert len(payloads) == 4
        assert _SIGNATURE not in json.dumps(payloads[3]["messages"])
    finally:
        agent.close()


@pytest.mark.parametrize(
    ("status", "error_type", "message", "expect_repair"),
    [
        (200, "invalid_request_error", _REJECTION, True),
        (None, "invalid_request_error", _REJECTION, True),
        (400, "invalid_request_error", _REJECTION, True),
        (200, "authentication_error", _REJECTION, False),
        (200, "invalid_request_error", "Invalid data in image block", False),
        (529, "overloaded_error", _REJECTION, False),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["normalized", "wire-envelope"])
def test_thinking_recovery_requires_a_replay_rejection(
    status, error_type, message, expect_repair, wrapped
):
    body = {"type": error_type, "message": message}
    if wrapped:
        body = {"type": "error", "error": body}
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = (
        anthropic.APIError(message, request, body=body)
        if status is None
        else anthropic.APIStatusError(
            message, response=httpx.Response(status, request=request), body=body
        )
    )
    result = classify_api_error(error, provider="anthropic", model=MODEL_ID)
    assert (result.reason == FailoverReason.thinking_signature) is expect_repair
