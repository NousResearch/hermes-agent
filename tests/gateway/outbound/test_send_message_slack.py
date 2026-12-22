"""Slack-specific send_message delivery regressions.

Salvaged from #47547 and adapted to the post-#41112 plugin layout: the legacy
``_send_slack`` helper moved to ``plugins/platforms/slack/adapter.py::
_standalone_send`` and text sends now route through ``_send_via_adapter``
(live adapter first, registry standalone fallback).
"""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest



def _ensure_slack_mock(monkeypatch):
    """Install lightweight Slack modules when optional Slack deps are absent."""
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return

    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock

    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock

    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        ("slack_bolt.adapter.socket_mode.async_handler", slack_bolt.adapter.socket_mode.async_handler),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)




class _SlackResponse:
    def __init__(self, payload):
        self._payload = payload

    async def json(self):
        return self._payload


class _SlackPostContext:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _SlackSession:
    """Fake aiohttp session whose good-token posts succeed."""

    def __init__(self):
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def post(self, url, *, headers, json, **kwargs):
        token = headers["Authorization"].removeprefix("Bearer ")
        self.calls.append((token, json))
        if token == "good-token":
            payload = {"ok": True, "ts": "171.123"}
        else:
            payload = {"ok": False, "error": "invalid_auth"}
        return _SlackPostContext(_SlackResponse(payload))


@pytest.fixture
def _standalone_send(monkeypatch):
    _ensure_slack_mock(monkeypatch)
    from plugins.platforms.slack import adapter as slack_adapter

    return slack_adapter._standalone_send


def test_standalone_send_stops_on_non_token_error(monkeypatch, _standalone_send):
    """Terminal errors (not token-scoped) must not burn the remaining tokens."""

    class _FatalSession(_SlackSession):
        def post(self, url, *, headers, json, **kwargs):
            token = headers["Authorization"].removeprefix("Bearer ")
            self.calls.append((token, json))
            return _SlackPostContext(
                _SlackResponse({"ok": False, "error": "msg_too_long"})
            )

    fake_session = _FatalSession()
    monkeypatch.setattr(
        "aiohttp.ClientSession", lambda *args, **kwargs: fake_session
    )

    pconfig = SimpleNamespace(enabled=True, token="tok-a,tok-b", extra={})
    result = asyncio.run(_standalone_send(pconfig, "C123", "hello"))

    assert result == {"error": "Slack API error: msg_too_long"}
    assert len(fake_session.calls) == 1


def test_slack_dm_resolution_error_never_echoes_the_proxy_password(monkeypatch):
    """aiohttp's InvalidURL text is the raw proxy URL; the surfaced tool error must not carry it."""
    import asyncio

    from gateway.outbound.senders import _resolve_slack_user_target

    for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY", "all_proxy",
                "NO_PROXY", "no_proxy", "SLACK_PROXY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://bob:S3cretPW@127.0.0.1:notaport")
    chat_id, error = asyncio.run(_resolve_slack_user_target("xoxb-test", "user:U123"))
    assert chat_id is None
    assert error["error"].startswith("Slack DM resolution failed: ")
    assert "S3cretPW" not in error["error"]
    assert "InvalidURL" in error["error"]


def _session_answering(*payloads):
    """Fake aiohttp session replaying ``payloads`` in order (an exception instance is raised)."""

    class _Scripted(_SlackSession):
        def post(self, url, *, headers, json, **kwargs):
            token = headers["Authorization"].removeprefix("Bearer ")
            self.calls.append((url.rsplit("/", 1)[-1], token))
            answer = payloads[len(self.calls) - 1]
            if isinstance(answer, BaseException):
                raise answer
            return _SlackPostContext(_SlackResponse(answer))

    return _Scripted()


def _run_text_send(monkeypatch, send, session, token, chat_id="C12345678"):
    monkeypatch.setattr("aiohttp.ClientSession", lambda *args, **kwargs: session)
    pconfig = SimpleNamespace(enabled=True, token=token, extra={})
    return asyncio.run(send(pconfig, chat_id, "hello"))


def test_standalone_invalid_auth_proves_nothing_was_sent(monkeypatch, _standalone_send):
    """Slack refusing the token posts nothing: the result must say so, or cron drops the queued post."""
    from gateway.platforms._shared import NONE, delivery_state

    session = _session_answering({"ok": False, "error": "invalid_auth"})
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a")

    assert result["error"] == "Slack API error: invalid_auth"
    assert result.get("retryable") is True
    assert delivery_state(result) == NONE
    assert session.calls == [("chat.postMessage", "tok-a")]


def test_standalone_every_token_rejected_proves_nothing_was_sent(monkeypatch, _standalone_send):
    from gateway.platforms._shared import NONE, delivery_state

    session = _session_answering(
        {"ok": False, "error": "invalid_auth"}, {"ok": False, "error": "channel_not_found"})
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a,tok-b")

    assert result["error"] == "Slack API error: channel_not_found"
    assert delivery_state(result) == NONE
    assert [c[1] for c in session.calls] == ["tok-a", "tok-b"]


@pytest.mark.parametrize("last", [
    {"ok": False, "error": "internal_error"},  # Slack may have acted before failing
    {"ok": False},  # no error code: unknown
    {"ok": False, "error": "fatal_error"},
])
def test_standalone_ambiguous_rejection_stays_uncertain(monkeypatch, _standalone_send, last):
    """Only an auth/workspace refusal proves nothing posted; any other failure may have landed."""
    from gateway.platforms._shared import UNCERTAIN, delivery_state

    session = _session_answering({"ok": False, "error": "invalid_auth"}, last)
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a,tok-b")

    assert "retryable" not in result
    assert delivery_state(result) == UNCERTAIN


@pytest.mark.parametrize("error", [
    "ratelimited", "rate_limited", "is_archived", "restricted_action",
    "restricted_action_read_only_channel"])
def test_standalone_definite_refusal_proves_nothing_sent_without_token_rotation(
        monkeypatch, _standalone_send, error):
    """A rate limit, archived channel or posting restriction posts nothing, but is no workspace
    mismatch: the queued post stays, and the next workspace token is not tried."""
    from gateway.platforms._shared import NONE, delivery_state

    session = _session_answering({"ok": False, "error": error})
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a,tok-b")

    assert result["error"] == f"Slack API error: {error}"
    assert delivery_state(result) == NONE
    assert session.calls == [("chat.postMessage", "tok-a")]


def test_standalone_http_429_with_unparseable_body_proves_nothing_sent(monkeypatch, _standalone_send):
    """Slack's rate limit is an HTTP 429 with ``Retry-After``; its body need not parse as JSON."""
    from gateway.platforms._shared import NONE, delivery_state

    class _RateLimited:
        status = 429
        headers = {"Retry-After": "30"}

        async def json(self):
            raise ValueError("Attempt to decode JSON with unexpected mimetype: text/plain")

    class _Session(_SlackSession):
        def post(self, url, *, headers, json, **kwargs):
            self.calls.append(url.rsplit("/", 1)[-1])
            return _SlackPostContext(_RateLimited())

    session = _Session()
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a,tok-b")

    assert result["error"] == "Slack API error: ratelimited"
    assert delivery_state(result) == NONE
    assert session.calls == ["chat.postMessage"]


def test_standalone_read_failure_after_rejection_stays_uncertain(monkeypatch, _standalone_send):
    """A request that left (read timeout) after an earlier refusal may still have posted."""
    from gateway.platforms._shared import UNCERTAIN, delivery_state

    session = _session_answering(
        {"ok": False, "error": "invalid_auth"}, TimeoutError("read timed out"))
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a,tok-b")

    assert delivery_state(result) == UNCERTAIN


def test_standalone_rejected_then_accepted_is_delivered(monkeypatch, _standalone_send):
    from gateway.platforms._shared import DELIVERED, delivery_state

    session = _session_answering(
        {"ok": False, "error": "invalid_auth"}, {"ok": True, "ts": "171.5"})
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a,tok-b")

    assert result["success"] is True and result["message_id"] == "171.5"
    assert delivery_state(result) == DELIVERED


def test_standalone_dm_open_rejected_proves_nothing_was_sent(monkeypatch, _standalone_send):
    """conversations.open never posts a message: failing to open the DM sends nothing."""
    from gateway.platforms._shared import NONE, delivery_state
    from plugins.platforms.slack import adapter as slack_adapter

    monkeypatch.setattr(slack_adapter, "_slack_dm_cache", {})
    session = _session_answering({"ok": False, "error": "invalid_auth"})
    result = _run_text_send(monkeypatch, _standalone_send, session, "tok-a", chat_id="U12345678")

    assert result["error"].startswith("Slack user ID resolution failed for U12345678")
    assert delivery_state(result) == NONE
    assert session.calls == [("conversations.open", "tok-a")]


class _MediaClient:
    """``AsyncWebClient`` stand-in: the text post answers ``post``; uploads succeed."""

    def __init__(self, post):
        self._post = post
        self.uploads = 0

    async def chat_postMessage(self, **kwargs):
        if isinstance(self._post, BaseException):
            raise self._post
        return self._post

    async def files_upload_v2(self, **kwargs):
        self.uploads += 1
        return {"ok": True, "file": {"timestamp": "172.1"}}


def _run_media_send(monkeypatch, tmp_path, post):
    from plugins.platforms.slack import adapter as slack_adapter

    client = _MediaClient(post)
    async_client = SimpleNamespace(AsyncWebClient=lambda token: client)
    monkeypatch.setitem(sys.modules, "slack_sdk.web.async_client", async_client)
    monkeypatch.setattr(slack_adapter, "_apply_slack_proxy", lambda *a, **k: None)
    media = tmp_path / "report.pdf"
    media.write_bytes(b"%PDF-1.4")
    pconfig = SimpleNamespace(enabled=True, token="tok-a", extra={})
    result = asyncio.run(slack_adapter._standalone_send(
        pconfig, "C12345678", "hello", media_files=[(str(media), False)]))
    return result, client


class _SlackApiError(Exception):
    """Shape of ``slack_sdk.errors.SlackApiError``: the refused response rides on ``.response``."""

    def __init__(self, error):
        super().__init__(f"The request to the Slack API failed. error: {error}")
        self.response = {"ok": False, "error": error}


class _SdkRateLimited(Exception):
    """What slack_sdk raises for Slack's real rate limit: ``.response`` is an ``AsyncSlackResponse``
    with ``status_code`` 429, a ``Retry-After`` header and ``data`` the parsed body."""

    def __init__(self, data):
        super().__init__("The request to the Slack API failed. (url: https://slack.com/api/chat.postMessage)")
        self.response = SimpleNamespace(status_code=429, headers={"Retry-After": "30"}, data=data)


@pytest.mark.parametrize("post", [
    {"ok": False, "error": "invalid_auth"}, _SlackApiError("invalid_auth"), _SlackApiError("is_archived"),
    {"ok": False, "error": "restricted_action"}, _SdkRateLimited({"ok": False, "error": "ratelimited"}),
    _SdkRateLimited({})])
def test_media_text_post_rejected_proves_nothing_was_sent(monkeypatch, tmp_path, _standalone_send, post):
    """The text post is the first request: a refusal there leaves the chat untouched."""
    from gateway.platforms._shared import NONE, delivery_state

    result, client = _run_media_send(monkeypatch, tmp_path, post)

    assert delivery_state(result) == NONE
    assert client.uploads == 0


@pytest.mark.parametrize("post", [
    {"ok": False, "error": "internal_error"}, _SlackApiError("fatal_error"), RuntimeError("reset")])
def test_media_text_post_ambiguous_failure_stays_uncertain(monkeypatch, tmp_path, _standalone_send, post):
    from gateway.platforms._shared import UNCERTAIN, delivery_state

    result, _client = _run_media_send(monkeypatch, tmp_path, post)

    assert delivery_state(result) == UNCERTAIN
