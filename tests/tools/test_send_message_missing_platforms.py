"""Tests for _send_mattermost, _send_matrix."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

# ``_send_matrix`` moved into its bundled plugin
# (``plugins/platforms/<x>/adapter.py::_standalone_send``) in #41112. Keep
# thin pre-migration-shaped shims so existing test bodies work unchanged.
from plugins.platforms.matrix.adapter import (
    _standalone_send as _matrix_standalone_send,
)


async def _send_matrix(token, extra, chat_id, message):
    """Pre-migration ``(token, extra, chat_id, message)`` shim around the matrix
    plugin's ``_standalone_send(pconfig, chat_id, message)``."""
    pconfig = SimpleNamespace(token=token, extra=extra or {})
    return await _matrix_standalone_send(pconfig, chat_id, message)

# ``_send_mattermost`` moved into the mattermost plugin
# (``plugins/platforms/mattermost/adapter.py::_standalone_send``).  Keep a
# thin ``(token, extra, chat_id, message)``-shaped wrapper so existing test
# bodies continue to work without rewriting every signature.
from plugins.platforms.mattermost.adapter import (
    _standalone_send as _mattermost_standalone_send,
)


async def _send_mattermost(token, extra, chat_id, message):
    """Pre-migration ``(token, extra, chat_id, message)`` shim around the
    plugin's ``_standalone_send(pconfig, chat_id, message)``.
    """
    pconfig = SimpleNamespace(token=token, extra=extra or {})
    return await _mattermost_standalone_send(pconfig, chat_id, message)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_aiohttp_resp(status, json_data=None, text_data=None):
    """Build a minimal async-context-manager mock for an aiohttp response."""
    resp = AsyncMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data or {})
    resp.text = AsyncMock(return_value=text_data or "")
    return resp


def _make_aiohttp_session(resp):
    """Wrap a response mock in a session mock that supports async-with for post/put."""
    request_ctx = MagicMock()
    request_ctx.__aenter__ = AsyncMock(return_value=resp)
    request_ctx.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.post = MagicMock(return_value=request_ctx)
    session.put = MagicMock(return_value=request_ctx)

    session_ctx = MagicMock()
    session_ctx.__aenter__ = AsyncMock(return_value=session)
    session_ctx.__aexit__ = AsyncMock(return_value=False)
    return session_ctx, session


# ---------------------------------------------------------------------------
# _send_mattermost
# ---------------------------------------------------------------------------


class TestSendMattermost:
    def test_success(self):
        resp = _make_aiohttp_resp(201, json_data={"id": "post123"})
        session_ctx, session = _make_aiohttp_session(resp)

        with patch("aiohttp.ClientSession", return_value=session_ctx), \
             patch.dict(os.environ, {"MATTERMOST_URL": "", "MATTERMOST_TOKEN": ""}, clear=False):
            extra = {"url": "https://mm.example.com"}
            result = asyncio.run(_send_mattermost("tok-abc", extra, "channel1", "hello"))

        assert result == {"success": True, "platform": "mattermost", "chat_id": "channel1", "message_id": "post123"}
        session.post.assert_called_once()
        call_kwargs = session.post.call_args
        assert call_kwargs[0][0] == "https://mm.example.com/api/v4/posts"
        assert call_kwargs[1]["headers"]["Authorization"] == "Bearer tok-abc"
        assert call_kwargs[1]["json"] == {"channel_id": "channel1", "message": "hello",
                                         "props": {"disable_mentions": True}}

    @staticmethod
    def _send_long(first, second=None):
        """A 1000-char message at max_post_length 500: two posts with the given outcomes."""
        def post(url, **kwargs):
            outcome = (first, second)[session.post.call_count - 1]
            if isinstance(outcome, BaseException):
                raise outcome
            status, body, failure = outcome
            resp = _make_aiohttp_resp(status, json_data=body)
            if failure:
                resp.json.side_effect = failure
            ctx = MagicMock()
            ctx.__aenter__ = AsyncMock(return_value=resp)
            ctx.__aexit__ = AsyncMock(return_value=False)
            return ctx
        session_ctx, session = _make_aiohttp_session(None)
        session.post = MagicMock(side_effect=post)
        with patch("aiohttp.ClientSession", return_value=session_ctx):
            extra = {"url": "https://mm.example.com", "max_post_length": 500}
            result = asyncio.run(_send_mattermost("tok", extra, "channel1", "a" * 500 + "b" * 500))
        return result, [c.kwargs["json"] for c in session.post.call_args_list]

    @pytest.mark.parametrize("first", [
        pytest.param((500, {}, None), id="server-error"),
        pytest.param((503, {"id": "unconfirmed"}, None), id="proxy-error-with-id"),
        pytest.param((201, {}, None), id="missing-id"),
        pytest.param((201, {"id": " \t"}, None), id="blank-id"),
        pytest.param((201, {"id": 7}, None), id="numeric-id"),
        pytest.param((201, None, TimeoutError()), id="lost-body"),
        pytest.param((201, None, ValueError("invalid JSON")), id="malformed-json"),
    ])
    def test_unacknowledged_post_is_uncertain_and_stops(self, first):
        """Direct and cron standalone sends share the adapter's classifier: never replayable."""
        result, posts = self._send_long(first)
        assert not result.get("success") and result["delivery"] == "uncertain"
        assert "retryable" not in result and result["message_id"] is None
        assert [p["message"] for p in posts] == ["a" * 500]

    @pytest.mark.parametrize("first, error", [
        ((400, {}, None), "Mattermost API error (400)"),
        (aiohttp.ClientConnectorError(SimpleNamespace(host="mm", port=443, ssl=True), OSError("refused")),
         "Mattermost connection failed before sending"),
    ], ids=["rejected", "connector"])
    def test_rejection_and_connector_failure_stay_distinct(self, first, error):
        result, posts = self._send_long(first)
        assert result["delivery"] == "none" and result["retryable"] is True
        assert result["error"].startswith(error) and len(posts) == 1

    def test_later_lost_acknowledgement_keeps_landed_receipt(self):
        result, posts = self._send_long((201, {"id": "prefix"}, None), (201, None, TimeoutError()))
        assert result["delivery"] == "partial" and result["delivered_message_ids"] == ["prefix"]
        assert result["message_id"] == "prefix" and "retryable" not in result
        assert [p["message"] for p in posts] == ["a" * 500, "b" * 500]
        assert all(p["props"] == {"disable_mentions": True} for p in posts)

    def test_env_var_fallback(self):
        resp = _make_aiohttp_resp(200, json_data={"id": "p99"})
        session_ctx, session = _make_aiohttp_session(resp)

        with patch("aiohttp.ClientSession", return_value=session_ctx), \
             patch.dict(os.environ, {"MATTERMOST_URL": "https://mm.env.com", "MATTERMOST_TOKEN": "env-tok"}, clear=False):
            result = asyncio.run(_send_mattermost("", {}, "ch", "hi"))

        assert result["success"] is True
        call_kwargs = session.post.call_args
        assert "https://mm.env.com" in call_kwargs[0][0]
        assert call_kwargs[1]["headers"]["Authorization"] == "Bearer env-tok"


# ---------------------------------------------------------------------------
# _send_matrix
# ---------------------------------------------------------------------------


class TestSendMatrix:
    def test_success(self):
        resp = _make_aiohttp_resp(200, json_data={"event_id": "$abc123"})
        session_ctx, session = _make_aiohttp_session(resp)

        with patch("aiohttp.ClientSession", return_value=session_ctx), \
             patch.dict(os.environ, {"MATRIX_HOMESERVER": "", "MATRIX_ACCESS_TOKEN": ""}, clear=False):
            extra = {"homeserver": "https://matrix.example.com"}
            result = asyncio.run(_send_matrix("syt_tok", extra, "!room:example.com", "hello matrix"))

        assert result == {
            "success": True,
            "platform": "matrix",
            "chat_id": "!room:example.com",
            "message_id": "$abc123",
        }
        session.put.assert_called_once()
        call_kwargs = session.put.call_args
        url = call_kwargs[0][0]
        assert url.startswith("https://matrix.example.com/_matrix/client/v3/rooms/%21room%3Aexample.com/send/m.room.message/")
        assert call_kwargs[1]["headers"]["Authorization"] == "Bearer syt_tok"
        payload = call_kwargs[1]["json"]
        assert payload["msgtype"] == "m.text"
        assert payload["body"] == "hello matrix"


    def test_txn_id_is_unique_across_calls(self):
        """Each call should generate a distinct transaction ID in the URL."""
        txn_ids = []

        def capture(*args, **kwargs):
            url = args[0]
            txn_ids.append(url.rsplit("/", 1)[-1])
            ctx = MagicMock()
            ctx.__aenter__ = AsyncMock(return_value=_make_aiohttp_resp(200, json_data={"event_id": "$x"}))
            ctx.__aexit__ = AsyncMock(return_value=False)
            return ctx

        session = MagicMock()
        session.put = capture
        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(return_value=session)
        session_ctx.__aexit__ = AsyncMock(return_value=False)

        extra = {"homeserver": "https://matrix.example.com"}

        import time
        with patch("aiohttp.ClientSession", return_value=session_ctx):
            asyncio.run(_send_matrix("tok", extra, "!r:example.com", "first"))
        time.sleep(0.002)
        with patch("aiohttp.ClientSession", return_value=session_ctx):
            asyncio.run(_send_matrix("tok", extra, "!r:example.com", "second"))

        assert len(txn_ids) == 2
        assert txn_ids[0] != txn_ids[1]
