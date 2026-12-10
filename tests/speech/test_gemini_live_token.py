"""Contract tests for ``create_ephemeral_token`` (Gemini Live ephemeral-token mint).

The browser receives only connection facts; the locked setup (persona + seeded history) and
the permanent key must never leave the host, in the response, in client errors or in logs.
"""

import email.message
import http.client
import io
import json
import logging
import urllib.error
from datetime import UTC, datetime, timedelta, timezone

import pytest

from speech.voice import gemini_live

KEY = "fake-gemini-live-key-for-tests"
NOW = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
RESULT_KEYS = {
    "token", "ws_url", "model", "voice", "thinking_level", "expires_at",
    "new_session_expires_at", "scheduling_supported", "capabilities",
}


class _Response:
    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        return self._body if n < 0 else self._body[:n]


class _ReadFails:
    """Outcome whose response opens fine and then fails while the body is read."""

    def __init__(self, exc):
        self.exc = exc


class _FailingResponse(_Response):
    def __init__(self, exc):
        super().__init__(b"")
        self._exc = exc

    def read(self, n=-1):
        raise self._exc


class _Opener:
    """Stands in for ``open_credentialed_url``: records requests, replays one outcome."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.requests = []
        self.follow_redirects = []

    def __call__(self, req, timeout=None, follow_redirects=True):
        self.requests.append(req)
        self.follow_redirects.append(follow_redirects)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if isinstance(self.outcome, _ReadFails):
            return _FailingResponse(self.outcome.exc)
        return _Response(self.outcome)

    @property
    def body(self):
        return json.loads(self.requests[0].data)


def _token_body(name="auth_tokens/abc123"):
    return json.dumps({"name": name}).encode()


@pytest.fixture
def mint(monkeypatch):
    """Configure the section/key and install a fake opener; returns ``(configure, opener)``."""
    state = {"section": {}, "key": KEY}
    holder = {}

    def configure(section=None, *, key=KEY, outcome=None):
        state["section"] = section or {}
        state["key"] = key
        holder["opener"] = _Opener(_token_body() if outcome is None else outcome)
        monkeypatch.setattr(gemini_live, "open_credentialed_url", holder["opener"])
        return holder["opener"]

    monkeypatch.setattr(gemini_live, "gemini_live_section", lambda voice=None: state["section"])
    monkeypatch.setattr(gemini_live, "resolve_gemini_live_api_key", lambda: state["key"])
    configure()
    return configure


def _http_error(code, message):
    body = json.dumps({"error": {"code": code, "message": message}}).encode()
    return urllib.error.HTTPError(
        "https://generativelanguage.googleapis.com/v1beta/auth_tokens",
        code,
        "err",
        email.message.Message(),
        io.BytesIO(body),
    )


def test_mint_request_shape_and_locked_setup(mint):
    opener = mint()
    gemini_live.create_ephemeral_token(now=NOW)

    (req,) = opener.requests
    assert req.full_url == "https://generativelanguage.googleapis.com/v1beta/auth_tokens"
    assert req.get_method() == "POST"
    assert opener.follow_redirects == [False]
    assert req.get_header("X-goog-api-key") == KEY
    body = opener.body
    assert body["uses"] == 1
    assert body["expireTime"] == "2026-12-10T12:30:00Z"
    assert body["newSessionExpireTime"] == "2026-12-10T12:02:00Z"
    setup = body["bidiGenerateContentSetup"]
    assert setup["model"] == "models/gemini-4-live"
    assert setup["systemInstruction"]["parts"][0]["text"]


def test_result_exposes_only_connection_facts(mint):
    mint()
    result = gemini_live.create_ephemeral_token(now=NOW)

    assert set(result) == RESULT_KEYS
    assert result["token"] == "auth_tokens/abc123"
    assert result["model"] == "models/gemini-4-live"
    assert result["voice"] == "Kore"
    assert result["thinking_level"] == "auto"
    assert result["expires_at"] == "2026-12-10T12:30:00Z"
    assert result["new_session_expires_at"] == "2026-12-10T12:02:00Z"
    assert result["capabilities"] == {
        "thinking_level": True, "non_blocking_tools": True, "interaction_status": True, "context_update": True,
    }
    assert result["ws_url"].startswith("wss://generativelanguage.googleapis.com/ws/")
    assert result["ws_url"].endswith("BidiGenerateContentConstrained")
    assert "access_token" not in result["ws_url"]
    assert KEY not in json.dumps(result)


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ({"thinking_level": "auto"}, True),
        ({"thinking_level": "minimal"}, True),
        ({"thinking_level": "high"}, False),
        ({"model": "gemini-3.1-flash-live-preview"}, False),
    ],
)
def test_scheduling_supported(mint, section, expected):
    mint(section)
    assert gemini_live.create_ephemeral_token(now=NOW)["scheduling_supported"] is expected


def test_resume_handle_is_locked_into_the_setup(mint):
    opener = mint()
    gemini_live.create_ephemeral_token(resume_handle="handle-123", now=NOW)
    assert opener.body["bidiGenerateContentSetup"]["sessionResumption"]["handle"] == "handle-123"


def test_base_url_override_moves_request_and_socket(mint):
    opener = mint({"base_url": "http://127.0.0.1:8123/"})
    result = gemini_live.create_ephemeral_token(now=NOW)

    assert opener.requests[0].full_url == "http://127.0.0.1:8123/v1beta/auth_tokens"
    assert result["ws_url"].startswith("ws://127.0.0.1:8123/ws/")
    assert result["ws_url"].endswith("BidiGenerateContentConstrained")


def test_rejection_is_reported_with_fixed_text_and_no_vendor_content(mint, caplog):
    vendor_text = f"API key not valid {KEY} contact vendor-secret-detail"
    mint(outcome=_http_error(403, vendor_text))
    caplog.set_level(logging.WARNING, logger="speech.voice.gemini_live")

    with pytest.raises(RuntimeError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)

    message = str(excinfo.value)
    assert message == f"Gemini Live token request failed (403): {gemini_live._VENDOR_STATUS_MESSAGES[403]}"
    assert "403" in message
    assert "API key not valid" not in message
    assert "vendor-secret-detail" not in message
    assert KEY not in message
    # The vendor HTTPError (whose body holds the vendor text) is not chained to the client error.
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True
    assert caplog.records
    logged = caplog.text + "".join(r.getMessage() for r in caplog.records)
    assert KEY not in logged
    assert "vendor-secret-detail" not in logged
    assert "API key not valid" not in logged


def test_redirect_is_refused_with_a_redirect_message(mint):
    mint(outcome=_http_error(302, "moved"))
    with pytest.raises(RuntimeError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)
    assert "302" in str(excinfo.value)
    assert "redirect" in str(excinfo.value)
    assert KEY not in str(excinfo.value)


def test_unmapped_vendor_status_gets_the_generic_text(mint):
    mint(outcome=_http_error(500, f"internal vendor-secret-detail {KEY}"))
    with pytest.raises(RuntimeError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)
    assert str(excinfo.value) == "Gemini Live token request failed (500): Gemini API error"


def test_vendor_error_is_truncated(mint):
    mint(outcome=_http_error(400, "x" * 2000))
    with pytest.raises(RuntimeError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)
    assert len(str(excinfo.value)) < 500
    assert "xxxx" not in str(excinfo.value)


def test_transport_failure_is_runtime_error(mint):
    mint(outcome=urllib.error.URLError("connection refused"))
    with pytest.raises(RuntimeError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)
    assert KEY not in str(excinfo.value)


@pytest.mark.parametrize("body", [b"{}", b'{"name": ""}', b"not json", b'["auth_tokens/x"]'])
def test_malformed_response_is_runtime_error(mint, body):
    mint(outcome=body)
    with pytest.raises(RuntimeError):
        gemini_live.create_ephemeral_token(now=NOW)


@pytest.mark.parametrize("name", ["auth_tokens/a b", "auth\x00x", "auth_tokens/\u00e9"])
def test_token_name_with_whitespace_or_control_characters_is_malformed(mint, name):
    mint(outcome=_token_body(name))
    with pytest.raises(RuntimeError, match="malformed"):
        gemini_live.create_ephemeral_token(now=NOW)


def test_vendor_expiry_times_are_preferred(mint):
    mint(outcome=json.dumps({
        "name": "auth_tokens/abc123",
        "expireTime": "2026-12-10T12:10:00Z",
        "newSessionExpireTime": "2026-12-10T12:01:00Z",
    }).encode())
    result = gemini_live.create_ephemeral_token(now=NOW)
    assert result["expires_at"] == "2026-12-10T12:10:00Z"
    assert result["new_session_expires_at"] == "2026-12-10T12:01:00Z"


def test_local_expiry_times_are_used_when_the_vendor_omits_them(mint):
    mint(outcome=_token_body())
    result = gemini_live.create_ephemeral_token(now=NOW)
    assert result["expires_at"] == "2026-12-10T12:30:00Z"
    assert result["new_session_expires_at"] == "2026-12-10T12:02:00Z"


def test_oversized_response_is_runtime_error(mint):
    mint(outcome=json.dumps({"name": "a" * (2 * 1024 * 1024)}).encode())
    with pytest.raises(RuntimeError):
        gemini_live.create_ephemeral_token(now=NOW)


def test_missing_key_never_reaches_the_network(mint):
    opener = mint(key="")
    with pytest.raises(ValueError, match="GEMINI_LIVE_API_KEY"):
        gemini_live.create_ephemeral_token(now=NOW)
    assert opener.requests == []


def test_key_with_control_characters_is_refused_without_echoing_it(mint):
    bad_key = "AIza-bad\nkey"
    opener = mint(key=bad_key)
    with pytest.raises(ValueError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)
    assert "AIza-bad" not in str(excinfo.value)
    assert opener.requests == []


def test_http_protocol_failure_while_reading_is_runtime_error(mint):
    mint(outcome=_ReadFails(http.client.IncompleteRead(b"")))
    with pytest.raises(RuntimeError) as excinfo:
        gemini_live.create_ephemeral_token(now=NOW)
    assert KEY not in str(excinfo.value)


def test_timezone_aware_now_is_converted_to_utc(mint):
    mint()
    plus_one = datetime(2026, 12, 10, 13, 0, tzinfo=timezone(timedelta(hours=1)))
    result = gemini_live.create_ephemeral_token(now=plus_one)
    assert result["expires_at"] == "2026-12-10T12:30:00Z"


def test_unsupported_thinking_level_is_rejected_before_any_request(mint):
    opener = mint({"model": "gemini-3.8-live", "thinking_level": "high"})
    with pytest.raises(ValueError, match="thinking_level high"):
        gemini_live.create_ephemeral_token(now=NOW)
    assert opener.requests == []
