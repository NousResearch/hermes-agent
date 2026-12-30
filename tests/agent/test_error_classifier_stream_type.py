"""In-stream error frames classified by their error ``type`` when no ``code`` is sent."""

import json

import httpx
import openai
import pytest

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
