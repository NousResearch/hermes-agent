"""In-stream error frames classified by their error ``type`` when no ``code`` is sent."""

import json

import httpx
import openai
import pytest

from agent.api_error_summary import ApiErrorSummaryMixin
from agent.auxiliary_client import _aggregate_chat_stream
from agent.chat_completion_helpers import _iter_provider_stream_chunks
from agent.codex_runtime import _consume_codex_event_stream
from agent.error_classifier import FailoverReason, classify_api_error


@pytest.mark.parametrize(("provider", "error", "reason", "retryable"), [
    ("custom", {"type": "insufficient_quota", "message": "Request denied."}, FailoverReason.billing, False),
    ("openai", {"type": "server_error", "message": "Something went wrong."}, FailoverReason.server_error, True),
    ("anthropic", {"type": "rate_limit_error", "message": "Request denied."}, FailoverReason.rate_limit, True),
    # The type is generic; the message names the wall (Anthropic's monthly cap), so the message wins.
    ("anthropic", {"type": "rate_limit_error", "message": "You have reached your API usage limits: your organization "
                   "has crossed its monthly API usage threshold."}, FailoverReason.billing, False),
])
def test_responses_stream_error_frame_classified_by_type(provider, error, reason, retryable):
    # The openai SDK raises on the frame and hands over only the inner error object as ``body``.
    frame = f"event: error\ndata: {json.dumps({'type': 'error', 'error': error})}\n\n".encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=frame,
    ))
    client = openai.OpenAI(api_key="dummy-key", base_url="https://example.invalid/v1", max_retries=0,
                           http_client=httpx.Client(transport=transport, trust_env=False))
    with pytest.raises(openai.APIError) as raised:
        list(client.responses.create(model="test-model", input="hello", stream=True))

    result = classify_api_error(raised.value, provider=provider, model="test-model")
    assert (result.reason, result.retryable) == (reason, retryable)


def _chat(client):
    return client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}], stream=True)


@pytest.mark.parametrize("consume", [
    lambda client: list(_iter_provider_stream_chunks(_chat(client))),
    lambda client: _aggregate_chat_stream(_chat(client)),
    lambda client: _consume_codex_event_stream(client.responses.create(model="m", input="hi", stream=True), model="m"),
], ids=["main", "auxiliary", "responses"])
@pytest.mark.parametrize(("text", "reason", "shown"), [
    ("Invalid API key provided: sk-proj-" + "Ab3dEf6hIj" * 5, FailoverReason.auth, "Invalid API key provided: sk-"),
    ("This model's maximum context length is 8192 tokens.", FailoverReason.context_overflow, "8192 tokens"),
    # Words in the markup of a proxy's page, or far down a long dump, say nothing about the cause.
    ("<html><title>Gateway busy</title><body>quota billing invalid api key</body></html>", FailoverReason.unknown, "Gateway busy"),
    ("worker log line\n" * 100 + "invalid api key", FailoverReason.unknown, "worker log line"),
], ids=["bad-key", "overflow", "html-page", "long-dump"])
def test_plain_text_stream_error_is_classified_and_shown(consume, text, reason, shown):
    """The SDK drops a string ``error`` from the exception message, so a bad key was retried and never named."""
    frame = f"data: {json.dumps({'error': text})}\n\n".encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=frame))
    client = openai.OpenAI(api_key="dummy-key", base_url="https://example.invalid/v1", max_retries=0,
                           http_client=httpx.Client(transport=transport, trust_env=False))
    with pytest.raises(openai.APIError) as raised:
        consume(client)

    assert classify_api_error(raised.value, provider="custom", model="m").reason == reason
    summary = ApiErrorSummaryMixin._summarize_api_error(raised.value)
    assert shown in summary
    assert "Ab3dEf6hIjAb3dEf6hIj" not in summary
