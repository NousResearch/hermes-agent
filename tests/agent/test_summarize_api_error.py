"""Regression: empty-body HTTP 4xx errors must still surface a real provider message.

Reported on Windows (#36109): an LLM API call returned HTTP 400 with an *empty*
parsed SDK ``body`` ({}), so ``_summarize_api_error`` fell through to the bare
``str(error)`` path and the user saw only "HTTP 400" with no provider detail.
The SDK leaves ``body`` empty in this case, but the underlying httpx
``response`` still carries the real payload in ``.text``. These tests lock the
contract: when ``body`` is empty, fall back to ``response.text`` (parsing a JSON
``error.message`` / ``message`` when present) so logs and CLI show the real
provider error. This is a diagnostic improvement and is platform-agnostic.
"""

import json
import time
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from agent.error_classifier import classify_api_error
from run_agent import AIAgent


def _make_empty_body_error(response_text: str, status_code: int = 400) -> Exception:
    """Mimic an OpenAI-SDK error whose parsed body is empty but whose httpx
    response still holds the payload text."""
    err = Exception("")  # str(error) is empty/uninformative on this path
    err.status_code = status_code
    err.body = {}  # empty dict — the #36109 trigger
    err.response = SimpleNamespace(text=response_text)
    return err


def test_empty_body_falls_back_to_response_json_error_message():
    """A JSON payload with error.message is surfaced (not a bare HTTP 400)."""
    err = _make_empty_body_error(
        '{"error": {"message": "model `foo` does not exist", "type": "invalid_request_error"}}'
    )
    summary = AIAgent._summarize_api_error(err)
    assert "HTTP 400" in summary
    assert "model `foo` does not exist" in summary

@pytest.mark.parametrize(
    "technical_message",
    [
        "Temporary failure in name resolution",
        "Name or service not known",
        "nodename nor servname provided, or not known",
        "getaddrinfo failed",
        "No address associated with hostname",
        "Network is unreachable",
    ],
)
def test_network_resolution_failure_explains_that_the_user_may_be_offline(
    technical_message,
):
    error = OSError(-3, technical_message)

    summary = AIAgent._summarize_api_error(error)

    assert "You may be offline" in summary
    assert "name resolution" not in summary.lower()


def test_wrapped_dns_resolution_failure_gets_the_same_friendly_message():
    try:
        try:
            raise OSError(-3, "Temporary failure in name resolution")
        except OSError as cause:
            raise RuntimeError("Connection error.") from cause
    except RuntimeError as error:
        summary = AIAgent._summarize_api_error(error)

    assert "You may be offline" in summary
    assert "Connection error" not in summary


def _sdk_connection_error(cause_text: str):
    import openai
    request = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
    try:
        try:
            raise httpx.ConnectError(cause_text)
        except httpx.ConnectError as cause:
            raise openai.APIConnectionError(request=request) from cause
    except openai.APIConnectionError as error:
        return error


@pytest.mark.parametrize("cause_text, expected", [
    ("[Errno 111] Connection refused", "Couldn't connect to 127.0.0.1:8080 (connection refused)"),
    ("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate (_ssl.c:1032)",
     "TLS certificate verification failed for 127.0.0.1:8080 (self-signed certificate)"),
    ("[Errno 113] No route to host", "Couldn't reach 127.0.0.1:8080 (no route to host)"),
])
def test_sdk_wrapped_connect_failure_names_the_cause_and_endpoint(cause_text, expected):
    """The SDK's bare "Connection error." hides why the connect failed."""
    summary = AIAgent._summarize_api_error(_sdk_connection_error(cause_text))

    assert summary.startswith(expected)


@pytest.mark.parametrize("detail", [
    "self-signed certificate",
    "IP address mismatch, certificate is not valid for '127.0.0.1'.",
    "permitted subtree violation",  # a CA name-constraint the leaf falls outside
])
def test_sdk_wrapped_cert_verify_failure_fails_fast(detail):
    """The cert failure under the SDK's "Connection error." gets the non-retryable TLS verdict
    (and its fix-it guidance) instead of a retry/auto-recovery loop."""
    from agent.error_classifier import FailoverReason, classify_api_error

    result = classify_api_error(_sdk_connection_error(
        f"[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: {detail} (_ssl.c:1082)"))

    assert result.reason == FailoverReason.ssl_cert_verification
    assert result.retryable is False


def test_gateway_that_answered_keeps_its_status_and_message():
    """A 502 relaying "connection refused" was reached: name the gateway's error, not a failed connect to it."""
    import openai
    request = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
    body = {"error": {"message": "connection refused to upstream"}}
    error = openai.APIStatusError("connection refused to upstream", body=body,
                                  response=httpx.Response(502, json=body, request=request))

    assert AIAgent._summarize_api_error(error) == "HTTP 502: connection refused to upstream"
    in_stream = openai.APIError("connection refused to upstream", request, body=body["error"])  # after a 200
    assert AIAgent._summarize_api_error(in_stream) == "connection refused to upstream"


def test_unread_streaming_response_does_not_crash_and_falls_back_to_exception_message():
    """Unread streaming responses must not replace the real provider error."""

    class _StreamingError(Exception):
        def __init__(self):
            super().__init__("Gemini HTTP 429: quota exceeded")
            self.status_code = 429
            self.response: Any = None

    err = _StreamingError()

    class _UnreadStreamingResponse:
        @property
        def text(self):
            raise httpx.ResponseNotRead()

    err.response = _UnreadStreamingResponse()
    summary = AIAgent._summarize_api_error(err)
    assert "HTTP 429" in summary
    assert "Gemini HTTP 429: quota exceeded" in summary


def test_google_list_wrapped_error_reads_like_a_plain_one():
    """Google's OpenAI-compatible endpoint answers ``[{"error": {...}}]``: the user sees the sentence, not
    the JSON, and a quota error keeps the wait stated past the first 500 characters."""
    from agent.agent_runtime_helpers import extract_api_error_context

    message = "You exceeded your current quota. " + "* Quota exceeded for metric: requests. " * 15 + "Please retry in 41.5s."
    body = [{"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}}]
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    err = openai.RateLimitError(f"Error code: 429 - {body}", response=httpx.Response(429, json=body, request=request), body=body)

    assert AIAgent._summarize_api_error(err).startswith("HTTP 429: You exceeded your current quota.")
    err.body = None  # the SDK could not parse it: the response text carries the same list
    assert AIAgent._summarize_api_error(err).startswith("HTTP 429: You exceeded your current quota.")
    err.body = body
    assert classify_api_error(err).message.startswith("You exceeded your current quota.")
    assert extract_api_error_context(err)["reset_at"] > time.time() + 30


@pytest.mark.parametrize("wrap", [lambda e: [{"error": e}], lambda e: {"error": e}], ids=["list", "dict"])
def test_key_quoted_in_a_provider_error_is_masked_on_every_path(monkeypatch, wrap):
    """Google names the refused key in its message, here across the 300-character cut."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    key = "AIza" + "Sy" + "Q7" * 16 + "x"
    message = "p" * 270 + f" Consumer 'api_key:{key}' has been suspended."
    body = wrap({"code": 403, "message": message, "status": "PERMISSION_DENIED"})
    err = Exception(f"Error code: 403 - {message}")
    err.status_code = 403
    for err.body, text in ((body, ""), (None, json.dumps(body)), (None, "")):
        err.response = SimpleNamespace(text=text)
        summary = AIAgent._summarize_api_error(err)
        assert summary.startswith("HTTP 403") and key[:16] not in summary


@pytest.mark.parametrize("raw, reason", [
    ("Access denied by security policy", "Access denied by security policy"),
    ('{"type": "error", "error": {"type": "invalid", "message": "image exceeds 8000 pixels"}}', "image exceeds 8000 pixels"),
    ('[{"error": {"message": "User location is not supported"}}]', "User location is not supported"),
    # Another account's refusal: no advice about an xAI sign-in the user does not have.
    ("Your team does not have permission to use model grok-4", "Your team does not have permission to use model grok-4"),
])
def test_openrouter_error_names_the_upstream_and_its_reason_on_every_path(monkeypatch, raw, reason):
    """OpenRouter says "Provider returned error" and keeps who refused, and why, in ``error.metadata``. A key the
    upstream quotes is masked before the text is cut, wherever the cut falls."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    key = "AIza" + "Sy" + "Q7" * 16 + "x"

    def summaries(raw, name="Azure"):
        inner = {"message": "Provider returned error", "code": 403, "metadata": {"raw": raw, "provider_name": name}}
        err: Any = Exception("Error code: 403")
        err.status_code = 403
        for err.body, text in ((inner, ""), ({"error": inner}, ""), (None, json.dumps({"error": inner}))):
            err.response = SimpleNamespace(text=text)
            yield AIAgent._summarize_api_error(err)

    assert set(summaries(raw)) == {f"HTTP 403: Provider returned error: Azure: {reason}"}
    for summary in summaries("upstream config\npassword=mysecretvalue123\nend"):
        assert "mysecretvalue123" not in summary and "\n" not in summary
    for pad in range(200, 300, 7):
        for summary in summaries("p" * pad + f" key {key} suspended", name="n" * 50 + f" {key} " + "n" * 500):
            assert "AIzaSy" not in summary.replace(key[:6] + "...", "") and len(summary) < 400
def _make_body_error(body: dict, status_code: int = 400) -> Exception:
    """Mimic an OpenAI-SDK error whose parsed ``body`` dict carries the provider error."""
    err = Exception("Error code: 400")
    err.status_code = status_code
    err.body = body
    return err


def test_stepfun_step_plan_400_gets_a_legible_subscription_hint():
    """A Step Plan 400 for an unsubscribed account must read as 'wrong id / not subscribed',

    not 'the model is broken'. The raw StepFun body is a 400 ``request_params_invalid`` (not a
    401/403), so we decorate it with a hint pointing credit-only accounts at ``stepfun`` / ``stepfun-cn``.
    """
    err = _make_body_error(
        {"error": {"message": "you have no active step plan subscription",
                   "type": "request_params_invalid"}}
    )
    summary = AIAgent._summarize_api_error(err)
    assert "you have no active step plan subscription" in summary  # raw text preserved
    assert "Credit-only accounts" in summary
    assert "`stepfun`" in summary and "`stepfun-cn`" in summary


def test_stepfun_step_plan_hint_is_idempotent():
    """Decorating an already-decorated message must not append the hint twice."""
    once = AIAgent._decorate_stepfun_step_plan_error(
        "HTTP 400: you have no active step plan subscription"
    )
    twice = AIAgent._decorate_stepfun_step_plan_error(once)
    assert once == twice
    assert once.count("Credit-only accounts") == 1


def test_unrelated_400_is_not_decorated_with_stepfun_hint():
    """The hint fires only on the Step Plan subscription body, not any 400."""
    err = _make_body_error(
        {"error": {"message": "model `foo` does not exist", "type": "invalid_request_error"}}
    )
    summary = AIAgent._summarize_api_error(err)
    assert "Credit-only accounts" not in summary
