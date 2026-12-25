"""Reply-context recovery tests for the Matrix adapter.

Replies to Hermes's own messages survive clients that send ``m.in_reply_to``
without the inline quote fallback (notably in E2EE rooms).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter


def _make_adapter():
    """Create a MatrixAdapter with mocked config."""
    config = PlatformConfig(
        enabled=True,
        token="syt_test_token",
        extra={
            "homeserver": "https://matrix.example.org",
            "user_id": "@bot:example.org",
        },
    )
    return MatrixAdapter(config)


class TestMatrixReplyContext:
    """Replies to our own messages survive clients that omit the inline quote fallback."""

    def setup_method(self):
        self.adapter = _make_adapter()
        self.adapter._is_dm_room = AsyncMock(return_value=True)
        self.adapter._get_display_name = AsyncMock(return_value="Hermes")
        self.adapter._background_read_receipt = MagicMock()
        self.adapter._text_batch_delay_seconds = 0

    async def _dispatch(self, body: str, relates_to: dict):
        captured_event = None
        self.adapter._require_mention = True
        self.adapter._free_rooms = set()

        async def capture(msg_event):
            nonlocal captured_event
            captured_event = msg_event

        self.adapter.handle_message = capture
        await self.adapter._handle_text_message(
            room_id="!room:example.org",
            sender="@alice:example.org",
            event_id="$matrix-reply-test",
            event_ts=0.0,
            source_content={"msgtype": "m.text", "body": body},
            relates_to=relates_to,
        )
        return captured_event

    @pytest.mark.asyncio
    async def test_reply_without_fallback_recovers_own_message(self):
        with patch(
            "gateway.rich_sent_store.lookup", return_value="Earlier bot message"
        ) as lookup:
            captured = await self._dispatch(
                "my reply", {"m.in_reply_to": {"event_id": "$parent"}}
            )

        assert captured is not None
        assert captured.text == "my reply"
        assert captured.reply_to_message_id == "$parent"
        assert captured.reply_to_text == "Earlier bot message"
        assert captured.reply_to_author_id == "@bot:example.org"
        lookup.assert_called_once_with("!room:example.org", "$parent")

    @pytest.mark.asyncio
    async def test_reply_without_fallback_and_unknown_parent_has_no_text(self):
        with patch("gateway.rich_sent_store.lookup", return_value=None):
            captured = await self._dispatch(
                "my reply", {"m.in_reply_to": {"event_id": "$missing"}}
            )

        assert captured is not None
        assert captured.reply_to_message_id == "$missing"
        assert captured.reply_to_text is None

    @pytest.mark.asyncio
    async def test_send_records_outgoing_text_for_reply_lookup(self):
        self.adapter._client = MagicMock()
        self.adapter._send_room_message = AsyncMock(return_value="$sent")
        with patch(
            "gateway.rich_sent_store.record_async",
            new=AsyncMock(return_value=True),
        ) as record:
            result = await self.adapter.send("!room:example.org", "hello")

        assert result.success
        assert result.message_id == "$sent"
        record.assert_awaited_once_with("!room:example.org", "$sent", "hello")

    @pytest.mark.asyncio
    async def test_finalize_edit_reindexes_final_text(self):
        from gateway.platforms.base import SendResult

        self.adapter._send_content_event = AsyncMock(
            return_value=SendResult(success=True, message_id="$edit")
        )
        with patch(
            "gateway.rich_sent_store.record_async",
            new=AsyncMock(return_value=True),
        ) as record:
            result = await self.adapter.edit_message(
                "!room:example.org", "$streamed", "final text", finalize=True
            )

        assert result.success
        record.assert_awaited_once_with("!room:example.org", "$streamed", "final text")

    @pytest.mark.asyncio
    async def test_non_finalize_edit_does_not_reindex(self):
        from gateway.platforms.base import SendResult

        self.adapter._send_content_event = AsyncMock(
            return_value=SendResult(success=True, message_id="$edit")
        )
        with patch(
            "gateway.rich_sent_store.record_async",
            new=AsyncMock(return_value=True),
        ) as record:
            result = await self.adapter.edit_message(
                "!room:example.org", "$streamed", "partial text", finalize=False
            )

        assert result.success
        record.assert_not_awaited()


