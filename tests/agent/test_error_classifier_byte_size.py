"""Request-body byte caps reported as HTTP 400 (or status-less) route to payload_too_large."""

import httpx
import openai
import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code, self.body = status_code, body or {}


# Verbatim bodies: a byte-capped gateway, Novita (20 MB) and Z.AI (code 1214).
_NOVITA = {"code": 400, "reason": "INVALID_REQUEST_BODY", "message": "request body too large, must be less than 20MB"}
_ZAI = {"code": 1214, "msg": "Request size exceeds the limit of {0}", "success": False}
_OPENCODE_GO = ("Upstream request failed: [invalid_request_error] decoded body exceeds 50331648 bytes "
                "(request_id: 01KB7Z3)")


@pytest.mark.parametrize("message,status,body", [
    ("Server received a request which exceeds maximum allowed content length. "
     "RequestSize(bytes): 34021227, Limit(bytes): 33554432.", 400, None),
    ("Request body size exceeds the maximum allowed limit", 400, None),
    ("Content-Length exceeds the maximum allowed request size", 400, None),
    ("Error code: 400 - " + str(_NOVITA), 400, _NOVITA),
    ("Error code: 400 - " + str(_ZAI), 400, _ZAI),
    ("Server received a request which exceeds maximum allowed content length. "
     "RequestSize(bytes): 34021227, Limit(bytes): 33554432.", None, None),
    # OpenCode Go's 48 MiB cap: its "Upstream request failed" prefix also reads as a transient upstream error.
    (_OPENCODE_GO, 400, None),
    (_OPENCODE_GO, None, None),
    # Hosted 400 byte caps (anomalyco/opencode#68824): parenthetical byte size and bare max-size wording.
    ("The message size (30037042 bytes) exceeds 30.000MB limit.", 400, None),
    ("Request exceeds the maximum size", 400, None),
])
def test_request_body_byte_cap_compresses(message, status, body):
    result = classify_api_error(_APIError(message, status_code=status, body=body))
    assert (result.reason, result.retryable, result.should_compress) == (FailoverReason.payload_too_large, True, True)


@pytest.mark.parametrize("message,reason", [
    ("Request Entity Too Large", FailoverReason.payload_too_large),
    ('{"type":"error","error":{"type":"request_too_large","message":"Request exceeds the maximum size"}}',
     FailoverReason.payload_too_large),
    ("Rate limit exceeded: too many requests, try again in 20s", FailoverReason.rate_limit),
    ("prompt is too long: 250000 tokens > 200000 maximum", FailoverReason.context_overflow),
    # Groq reports per-request TPM oversize as HTTP 413 with rate_limit_exceeded: waiting never shrinks
    # a single oversized body (Requested > Limit), so it must compact rather than spin on backoff.
    ("Request too large for model `llama-3.3-70b-versatile` on tokens per minute (TPM): "
     "Limit 6000, Requested 7934, please reduce your message size (code: rate_limit_exceeded)",
     FailoverReason.context_overflow),
    # A body echoing request fields names ``max_tokens``, which is not token wording on its own.
    ('Error code: 413 - {"error": "request too large", "max_tokens": 4096}', FailoverReason.payload_too_large),
    # A byte-cap 413 mentioning "tokens" in advice must still fit images rather than byte-blind compact.
    ("Request body too large (25MB > 20MB). Reduce images or tokens.", FailoverReason.payload_too_large),
    # Bare (TPM) marker without "tokens per minute" and shorthand "8k tokens" still compact.
    ("Request too large (TPM): Limit 6000, Requested 7934", FailoverReason.context_overflow),
    ("Request body too large. Max size: 8k tokens.", FailoverReason.context_overflow),
    # A 413 that names bytes stays a byte cap (so images shrink) even with token or throttle words in it.
    ("Request too large. Max body size is 20MB (about 1,000,000 tokens).", FailoverReason.payload_too_large),
    ("413 Request Entity Too Large. Tip: large images use ~1600 tokens; reduce image size.", FailoverReason.payload_too_large),
    ("413 Request Entity Too Large. Please reduce the size and try again in a few minutes.", FailoverReason.payload_too_large),
    # An explicit token cap whose number follows the wording is still a token cap (Greptile #171261).
    ("Payload size exceeds the token limit of 8192", FailoverReason.context_overflow),
])
def test_413_is_three_way(message, reason):
    """A 413 names a size, not which one: a throttle backs off, a token cap compacts, bytes fit images."""
    assert classify_api_error(_APIError(message, status_code=413)).reason == reason


@pytest.mark.parametrize("param,reason", [
    ("messages", FailoverReason.context_overflow),
    ("input", FailoverReason.context_overflow),
    ("tools", FailoverReason.format_error),
    ("messages[3].tool_calls", FailoverReason.format_error),
])
def test_message_count_cap_compacts_without_becoming_a_token_window(param, reason):
    """OpenAI's cap on how many messages a request carries (live wording): fewer messages fix it, so it
    compacts; an over-long tool list does not. Its number counts messages, never a context window."""
    from agent.model_metadata import get_context_length_from_provider_error
    error = {"message": f"Invalid '{param}': array too long. Expected an array with maximum length 16384, "
                        "but got an array with length 16385 instead.",
             "type": "invalid_request_error", "param": param, "code": "array_above_max_length"}
    message = f"Error code: 400 - {{'error': {error}}}"
    result = classify_api_error(_APIError(message, status_code=400, body={"error": error}))
    assert (result.reason, result.should_compress) == (reason, reason is FailoverReason.context_overflow)
    if result.should_compress:
        assert get_context_length_from_provider_error(message, 1_000_000) is None


@pytest.mark.parametrize("status", [400, None])
def test_whole_payload_byte_cap_is_payload_too_large(status):
    """NVIDIA NIM's cap covers the whole request, so it is a payload byte error, not one large image."""
    message = "Please make sure your payload is below 26214400 bytes in size. For larger payloads, please use the Assets API."
    assert classify_api_error(_APIError(message, status_code=status)).reason == FailoverReason.payload_too_large


@pytest.mark.parametrize("message", [
    "metadata length exceeds maximum allowed",
    "Invalid request body: temperature exceeds maximum allowed value",
    "tools[0].description content length exceeds maximum allowed",
    "response body size exceeds the maximum allowed",
    "response body exceeds 50331648 bytes",
    "response: body exceeds 50331648 bytes",
    "response message size (30037042 bytes) exceeds 30.000MB limit.",
    "message size exceeds 1000 characters",
    "tool message size exceeds 1 kb limit",
    "system message size exceeds 32 kb",
    "image message size exceeds 5 mb",
    "Request exceeds the maximum size of 100 tools",
    "request size parameter page_size exceeds the maximum of 100",
    # Token cap in byte wording (GitHub Models / Azure AI Inference, code tokens_limit_reached).
    "Request body too large for gpt-4.1 model. Max size: 8000 tokens.",
])
def test_field_or_response_length_errors_are_not_a_body_byte_cap(message):
    result = classify_api_error(_APIError(message, status_code=400))
    assert result.reason not in (FailoverReason.payload_too_large, FailoverReason.context_overflow), message


_FIELD_LENGTH = "tools[0].description content length exceeds maximum allowed"


@pytest.mark.parametrize("body", [
    {"error": {"message": _FIELD_LENGTH, "type": "invalid_request_error", "param": None, "code": None}},
    {"type": "error", "error": {"type": "invalid_request_error", "message": _FIELD_LENGTH}, "request_id": "req_011a"},
])
def test_sdk_400_field_length_is_not_a_body_byte_cap(body):
    # The SDK builds the error itself, so str() embeds the body, so "invalid_request_error" / "request_id" must not count as
    # naming the request.
    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    client = openai.OpenAI(api_key="test", base_url="https://provider.test/v1")
    error = client._make_status_error_from_response(httpx.Response(400, request=request, json=body))
    assert isinstance(error, openai.BadRequestError)
    result = classify_api_error(error)
    assert (result.reason, result.should_compress) == (FailoverReason.format_error, False), str(error)


def test_groq_413_tpm_limit_is_not_parsed_as_context_window():
    """Groq 413 TPM classifies as context_overflow so the request compacts, but its TPM Limit
    must never be parsed as the model's context_length and cached into metadata."""
    from agent.model_metadata import get_context_length_from_provider_error, parse_context_limit_from_error

    msg = "Request too large for model `llama-3.3-70b-versatile` on tokens per minute (TPM): Limit 6000, Requested 12000"
    assert classify_api_error(_APIError(msg, status_code=413)).reason == FailoverReason.context_overflow
    assert parse_context_limit_from_error(msg) is None
    assert get_context_length_from_provider_error(msg, 128_000) is None


@pytest.mark.parametrize("unit", ["tokens per minute", "(TPM)", "tokens/min", "output tokens"])
def test_quota_with_context_advice_is_not_a_window(unit):
    from agent.model_metadata import get_context_length_from_provider_error as reported

    quota = f"Request too large on {unit}: Limit 6000, Requested 36000."
    window = "Maximum context length is 65536 tokens."
    echo = "Prompt is too long: 36000 tokens > 6000 maximum."
    assert reported(f"{quota} Reduce context and retry.", 128_000) is None
    assert reported(f"{quota} {echo}", 128_000) is None
    assert reported(f"{echo} {quota}", 128_000) is None
    assert reported(f"{quota} {echo} {window}", 128_000) == 65_536
    assert reported(f"{quota} {window}", 128_000) == 65_536
    assert reported(f"{window} {quota}", 128_000) == 65_536


@pytest.mark.parametrize("message, expected", [
    ("Tokens per minute. Current context length is 36000 tokens. Maximum context length is 32768 tokens.", 32768),
    ("Prompt is too long: max_model_len=32768. Reduce context or output tokens.", 32768),
    ("The prompt does not fit: it is 40000 tokens and the context is 32768. Reduce output tokens.", 32768),
    ("The prompt does not fit: it is 40000 tokens and the context is 6000 tokens per minute.", None),
    ("The prompt does not fit: it is 40000 tokens and the context is 6000 output tokens.", None),
    ("tokens /min: Limit 6000. Reduce context.", None),
    ("Request too large on tokens per minute. Current context window is 36000. Context limit: 32768.", 32768),
    ("TPM: Current context window is 36000.", None),
    ("Prompt is too long: model context window is 32768 tokens. Reduce output tokens.", 32768),
    ("Error: Context window: 32768. TPM: 6000.", 32768),
    ("Prompt is too long: 36000 tokens > 6000 maximum TPM. Context window: 32768.", 32768),
    ("Prompt is too long: 36000 tokens > 6000 maximum tokens per minute.", None),
    ("Prompt is too long: 36000 tokens > 6000 maximum output tokens.", None),
    ("Prompt is too long: 36000 tokens > 32768 maximum. TPM: 6000.", 32768),
    ("Prompt is too long: 36000 tokens > 32768 maximum context length. Reduce output tokens.", 32768),
    ("TPM: 36000 tokens > 6000 maximum. Reduce context.", None),
    ("TPM: current context window is 36000. Maximum context window: 32768.", 32768),
    ("Output limit 6000. Current context length is 36000 tokens.", None),
    ("output limits: Max 8192 tokens", None),
])
def test_mixed_quota_only_adopts_capacity(message, expected):
    from agent.model_metadata import get_context_length_from_provider_error

    assert get_context_length_from_provider_error(message, 128_000) == expected


def test_rate_limit_words_beside_a_real_context_limit_keep_the_parse():
    from agent.model_metadata import parse_context_limit_from_error

    assert parse_context_limit_from_error("prompt is too long: 250000 tokens > 200000 maximum. Rate limit tier: 4") == 200_000


@pytest.mark.parametrize("message", ["Payload size exceeds the token limit of 8192", "Request body too large: too many tokens"])
def test_explicit_token_cap_400_is_context_overflow(message):
    assert classify_api_error(_APIError(message, status_code=400)).reason == FailoverReason.context_overflow


@pytest.mark.parametrize("status", [400, None])
@pytest.mark.parametrize("message", [
    "Response payload too large",
    "Response size exceeds the limit of 8000 bytes",
    "Response body is larger than the maximum allowed size",
    "Response: body size exceeds 50331648 bytes",
    "Response content-length exceeds 50331648 bytes",
    "Response content-length exceeds the limit of 50331648 bytes",
    "Response content-length 50331649 exceeds 50331648 bytes",
    "Response content-length 50331649 exceeds the limit of 50331648 bytes",
    "Response  decoded body exceeds 50331648 bytes",
])
def test_response_size_does_not_trigger_request_compression(message, status):
    for count in (1, 100):
        assert not classify_api_error(_APIError(message, status_code=status), num_messages=count).should_compress
    token = message + "; prompt is too long"
    assert classify_api_error(_APIError(token, status_code=status)).reason == FailoverReason.context_overflow
    mixed = message + "; request body too large"
    assert classify_api_error(_APIError(mixed, status_code=status)).reason == FailoverReason.payload_too_large


@pytest.mark.parametrize("message", [
    "MCP tool response payload too large",
    "function response size exceeds the limit",
    "function_response.response payload exceeds the limit of 1048576 bytes",
    "The request/response size exceeds the limit",
    "request and response size exceeds the limit",
])
def test_request_history_response_caps_still_compress(message):
    assert classify_api_error(_APIError(message, status_code=400), num_messages=1).should_compress


def test_max_tokens_maximum_size_400_stays_context_overflow():
    result = classify_api_error(_APIError("request exceeds the maximum size allowed for max_tokens", status_code=400))
    assert result.reason == FailoverReason.context_overflow
