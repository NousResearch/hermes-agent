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

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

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


def test_json_body_error_redacts_standard_and_custom_encoded_api_keys(monkeypatch):
    """Regression for #168290: _summarize_api_error must scrub Bearer/sk keys and the
    active outbound custom-prefix api_key (plain, percent-encoded, and unicode-escaped)
    on JSON body errors even when security.redact_secrets is disabled."""
    from agent.api_error_summary import ApiErrorSummaryMixin

    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    sk_key = "sk-demo-reflected-key-0001"
    custom_key = "custom-token-8a3f9c"

    class _DummyAgent(ApiErrorSummaryMixin):
        provider = "custom"
        api_key = custom_key

    err = Exception("HTTP 401")
    err.status_code = 401
    err.body = {
        "error": {
            "type": "authentication_error",
            "message": (
                f"Incorrect API key. Header: Authorization: Bearer {sk_key} "
                f"(plain: {custom_key}; pct: custom%2Dtoken%2D8a3f9c; "
                r"uni: custom\u002dtoken\u002d8a3f9c)"
            ),
        }
    }

    summary = _DummyAgent()._summarize_api_error(err)
    assert "HTTP 401" in summary
    assert sk_key not in summary
    assert custom_key not in summary
    assert "custom%2Dtoken%2D8a3f9c" not in summary
    assert r"custom\u002dtoken\u002d8a3f9c" not in summary


def test_fallback_error_and_request_header_key_are_redacted(monkeypatch):
    """Regression for #168290: fallback str(error) path and outbound request auth headers
    must be scrubbed even on static _summarize_api_error calls."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    custom_key = "opaque-vendor-9f8e7d"

    err = Exception(
        f"401 rejected token {custom_key} / opaque%2Dvendor%2D9f8e7d / "
        r"opaque\u002dvendor\u002d9f8e7d"
    )
    err.status_code = 401
    err.request = SimpleNamespace(headers={"X-API-Key": custom_key})

    summary = AIAgent._summarize_api_error(err)
    assert custom_key not in summary
    assert "opaque%2Dvendor%2D9f8e7d" not in summary
    assert r"opaque\u002dvendor\u002d9f8e7d" not in summary


def test_secret_source_redaction_scrubs_percent_and_unicode_encoded_variants(tmp_path, monkeypatch):
    """Regression for #168290: log/formatter redaction via redact_secret_source_values
    must also scrub percent-encoded and JSON unicode-escaped forms of registered secrets."""
    from agent.redact import redact_sensitive_text
    from agent.redact_secret_sources import publish_secret_source_values

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    custom_key = "custom-token-8a3f9c"
    publish_secret_source_values(home, {"CUSTOM_API_KEY": custom_key}, origin="test-168290")
    try:
        log_line = (
            f"Provider 401: {custom_key} / custom%2Dtoken%2D8a3f9c / "
            r"custom\u002dtoken\u002d8a3f9c"
        )
        redacted = redact_sensitive_text(log_line)
        assert custom_key not in redacted
        assert "custom%2Dtoken%2D8a3f9c" not in redacted
        assert r"custom\u002dtoken\u002d8a3f9c" not in redacted
    finally:
        publish_secret_source_values(home, {}, origin="test-168290")
