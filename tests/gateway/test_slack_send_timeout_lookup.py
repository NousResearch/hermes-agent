"""Regression: a Slack send that times out is looked up in history, never re-sent as plain text.

The SDK's aiohttp client timeout raises a bare ``TimeoutError`` whose ``str()`` is empty, whether it
fired before the request reached Slack or after Slack accepted the post. ``_is_timeout_error`` cannot
match an empty string, so ``_send_with_retry`` used to fall through to the plain-text fallback and the
reply showed up twice (#166639). The adapter now tags every chunk with message metadata and, after
such a timeout, asks Slack whether every part of this reply is already in the conversation.
"""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig


def _ensure_slack_mock():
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
        sys.modules.setdefault(name, mod)


_ensure_slack_mock()


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture(autouse=True)
def _pin_legacy_assistant_threads_api():
    """Keep the mocked SDK on the legacy assistant.threads path (see tests/gateway/test_slack.py)."""
    prev = _slack_mod._AGENT_SESSIONS_SUPPORTED
    _slack_mod._AGENT_SESSIONS_SUPPORTED = False
    yield
    _slack_mod._AGENT_SESSIONS_SUPPORTED = prev


@pytest.fixture()
def adapter():
    a = SlackAdapter(PlatformConfig(enabled=True, token="***"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._bot_user_id = "U_BOT"
    a._running = True
    return a


class TestSlackSendTimeoutLookup:
    # A bare TimeoutError cannot say whether Slack got the post, so the adapter asks Slack.
    # Every part is posted with message metadata; history is matched on that, never on the text.

    @staticmethod
    def _recording_post(outcomes):
        """chat_postMessage mock: records kwargs, then returns or raises the next outcome."""
        posted = []

        async def post(**kwargs):
            posted.append(kwargs)
            outcome = outcomes[len(posted) - 1]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return AsyncMock(side_effect=post), posted

    @staticmethod
    def _history(posted, *, user="U_BOT", text_override=None, ts_offset=1.0):
        """conversations_replies payload showing ``posted`` kwargs as Slack would return them."""
        import time as _time
        messages = [{"ts": "parent_ts", "user": "U_USER"}]
        for i, kwargs in enumerate(posted):
            messages.append({
                "ts": f"{_time.time() + ts_offset + i:.6f}", "user": user,
                "text": text_override or kwargs["text"], "metadata": kwargs.get("metadata")})
        return {"messages": messages}

    @pytest.mark.asyncio
    async def test_timeout_after_slack_accepted_post_is_success(self, adapter):
        """The reply is already in the thread (URLs / emoji rewritten by Slack): success, no re-send."""
        adapter._app.client.chat_postMessage, posted = self._recording_post([TimeoutError()])
        adapter._app.client.conversations_replies = AsyncMock(
            side_effect=lambda **kw: self._history(posted, text_override="<https://example.com|x> :smile:"))

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry(
                "C123", "see https://example.com 😄", reply_to="parent_ts")

        assert result.success
        assert result.message_id
        assert adapter._app.client.chat_postMessage.await_count == 1
        assert posted[0]["metadata"]["event_type"] == "hermes_reply_part"
        kwargs = adapter._app.client.conversations_replies.await_args.kwargs
        assert kwargs["channel"] == "C123" and kwargs["ts"] == "parent_ts"
        assert kwargs["include_all_metadata"] is True

    @pytest.mark.asyncio
    async def test_timeout_before_post_reached_slack_stays_redeliverable(self, adapter, monkeypatch):
        """Nothing in the thread (e.g. DNS / connect timed out): no plain-text re-send now, and the
        delivery ledger keeps the obligation failed so its timed redelivery posts the reply."""
        import gateway.delivery_ledger as ledger
        from gateway.dead_targets import classify_dead_error

        adapter._app.client.chat_postMessage, _ = self._recording_post([TimeoutError()])
        adapter._app.client.conversations_replies = AsyncMock(
            return_value={"messages": [{"ts": "parent_ts", "user": "U_USER"}]})

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert not result.success
        assert "timed out" in result.error
        assert adapter._app.client.chat_postMessage.await_count == 1
        assert adapter._app.client.conversations_replies.await_count == 2
        assert classify_dead_error(result.error) is None

        marked = []
        monkeypatch.setattr(ledger, "mark_delivered", lambda oid: marked.append(("delivered", oid)))
        monkeypatch.setattr(ledger, "mark_failed", lambda oid, error="": marked.append(("failed", oid)))
        adapter.gateway_runner = MagicMock()
        await adapter._finalize_delivery_obligation("obl-1", result, MagicMock(), adapter)
        assert marked == [("failed", "obl-1")]
        adapter.gateway_runner._schedule_flood_redelivery.assert_called_once()

    @pytest.mark.asyncio
    async def test_timeout_on_retry_after_slack_accepted_post_is_success(self, adapter):
        """A retry whose post Slack accepted must not fall through to the plain-text re-send."""
        adapter._app.client.chat_postMessage, posted = self._recording_post(
            [RuntimeError("Connection reset by peer"), TimeoutError()])
        adapter._app.client.conversations_replies = AsyncMock(
            side_effect=lambda **kw: self._history(posted[1:]))

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert result.success
        assert adapter._app.client.chat_postMessage.await_count == 2

    @pytest.mark.asyncio
    async def test_timeout_on_retry_not_yet_in_history_is_not_resent_as_plain_text(self, adapter):
        """A retry that times out before Slack shows it stops there: two posts in all, no plain-text
        re-send (the ledger's timed redelivery decides later)."""
        adapter._app.client.chat_postMessage, _ = self._recording_post(
            [RuntimeError("Connection reset by peer"), TimeoutError(), {"ok": True, "ts": "9"}])
        adapter._app.client.conversations_replies = AsyncMock(
            return_value={"messages": [{"ts": "parent_ts", "user": "U_USER"}]})

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert not result.success
        assert "timed out" in result.error
        assert adapter._app.client.chat_postMessage.await_count == 2

    @pytest.mark.asyncio
    async def test_timeout_check_retries_a_failed_lookup(self, adapter):
        """A history API error is not "not posted": the second check still finds the reply."""
        adapter._app.client.chat_postMessage, posted = self._recording_post([TimeoutError()])
        calls = []

        async def replies(**kw):
            calls.append(kw)
            if len(calls) == 1:
                raise RuntimeError("ratelimited")
            return self._history(posted)
        adapter._app.client.conversations_replies = AsyncMock(side_effect=replies)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert result.success
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_timeout_check_reads_every_history_page(self, adapter):
        """The reply on a later page of the thread is found."""
        adapter._app.client.chat_postMessage, posted = self._recording_post([TimeoutError()])
        pages = []

        async def replies(**kw):
            pages.append(kw.get("cursor"))
            if kw.get("cursor") is None:
                # Slack may omit has_more; next_cursor alone means another page.
                return {"messages": [{"ts": "parent_ts", "user": "U_USER"}],
                        "response_metadata": {"next_cursor": "page2"}}
            return self._history(posted)
        adapter._app.client.conversations_replies = AsyncMock(side_effect=replies)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert result.success
        assert pages == [None, "page2"]

    @pytest.mark.asyncio
    async def test_timeout_check_keeps_a_match_when_a_later_page_fails(self, adapter):
        """Every part found on page 1: a failing page 2 does not turn it into "not posted"."""
        adapter._app.client.chat_postMessage, posted = self._recording_post([TimeoutError()])
        calls = []

        async def replies(**kw):
            calls.append(kw.get("cursor"))
            if kw.get("cursor") is None:
                page = self._history(posted)
                page["response_metadata"] = {"next_cursor": "page2"}
                return page
            raise RuntimeError("ratelimited")
        adapter._app.client.conversations_replies = AsyncMock(side_effect=replies)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert result.success
        assert calls == [None]

    @pytest.mark.asyncio
    async def test_timeout_check_gives_up_after_its_budget(self, adapter):
        """A history call that never returns is cut off by the lookup budget: not found, so the
        reply stays redeliverable and the send is not held for the SDK's per-call timeouts."""
        adapter._TIMEOUT_LOOKUP_BUDGET = 0.05
        adapter._app.client.chat_postMessage, _ = self._recording_post([TimeoutError()])

        async def hangs(**kw):
            await asyncio.Event().wait()
        adapter._app.client.conversations_replies = AsyncMock(side_effect=hangs)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await asyncio.wait_for(
                adapter._send_with_retry("C123", "final answer", reply_to="parent_ts"), timeout=5)

        assert not result.success
        assert result.raw_response == {"delivery_uncertain": True}
        assert adapter._app.client.chat_postMessage.await_count == 1
        assert adapter._app.client.conversations_replies.await_count == 1

    @pytest.mark.asyncio
    async def test_timeout_check_ignores_another_bot_post_in_the_thread(self, adapter):
        """Another post by this bot (same text, no or other metadata) is not this reply."""
        adapter._app.client.chat_postMessage, posted = self._recording_post([TimeoutError()])

        def other_posts(**kw):
            history = self._history(posted)
            history["messages"][1]["metadata"] = None
            history["messages"].append(dict(history["messages"][1], ts="9999999999.000001",
                metadata={"event_type": "hermes_reply_part",
                          "event_payload": {"delivery_id": "another-send", "part": 0, "parts": 1}}))
            return history
        adapter._app.client.conversations_replies = AsyncMock(side_effect=other_posts)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert not result.success
        assert "timed out" in result.error

    @pytest.mark.asyncio
    async def test_timeout_check_ignores_posts_by_other_users(self, adapter):
        """A message carrying the metadata but posted by someone else does not count."""
        adapter._app.client.chat_postMessage, posted = self._recording_post([TimeoutError()])
        adapter._app.client.conversations_replies = AsyncMock(
            side_effect=lambda **kw: self._history(posted, user="U_OTHER"))

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await adapter._send_with_retry("C123", "final answer", reply_to="parent_ts")

        assert not result.success

    @pytest.mark.asyncio
    async def test_timeout_check_needs_every_part_of_a_split_reply(self, adapter):
        """A split reply counts as delivered only when every part (by its own metadata) is there,
        even when the parts start with the same text."""
        adapter.MAX_MESSAGE_LENGTH = 40
        content = "same opening line here. " * 6
        chunks = adapter.truncate_message(adapter.format_message(content), adapter.MAX_MESSAGE_LENGTH)
        assert len(chunks) > 1

        ok = {"ok": True, "ts": "1.0"}
        adapter._app.client.chat_postMessage, posted = self._recording_post(
            [ok] * (len(chunks) - 1) + [TimeoutError()])
        adapter._app.client.conversations_replies = AsyncMock(
            side_effect=lambda **kw: self._history(posted[:-1]))
        with patch("asyncio.sleep", new_callable=AsyncMock):
            partial = await adapter.send("C123", content, metadata={"thread_id": "parent_ts"})
        assert not partial.success

        adapter._app.client.chat_postMessage, posted = self._recording_post(
            [ok] * (len(chunks) - 1) + [TimeoutError()])
        adapter._app.client.conversations_replies = AsyncMock(
            side_effect=lambda **kw: self._history(posted))
        with patch("asyncio.sleep", new_callable=AsyncMock):
            whole = await adapter.send("C123", content, metadata={"thread_id": "parent_ts"})
        assert whole.success
        payloads = [kw["metadata"]["event_payload"] for kw in posted]
        assert [p["part"] for p in payloads] == list(range(len(chunks)))
        assert len({p["delivery_id"] for p in payloads}) == 1
