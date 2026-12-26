"""Tests for the pre_gateway_text_send plugin hook (Issue #22603).

Covers:
  - Hook registration in VALID_HOOKS
  - The async gateway.run_outbound_hooks.apply_text_send_hooks() helper:
    has_hook short-circuit / allow / rewrite / block / error / cancellation
  - Non-streaming path integration (BasePlatformAdapter._send_final_text)
  - Streaming path integration (GatewayStreamConsumer got_done block,
    rewrite, session_id forwarding, preview retraction, native close, logging)
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 1. Hook registration
# ---------------------------------------------------------------------------

def test_hook_registered_in_valid_hooks():
    """pre_gateway_text_send must be a recognised hook name."""
    from hermes_cli.plugins import VALID_HOOKS
    assert "pre_gateway_text_send" in VALID_HOOKS


# ---------------------------------------------------------------------------
# 2. apply_text_send_hooks() async helper
# ---------------------------------------------------------------------------

class TestApplyTextSendHooks:
    """Unit tests for gateway.run_outbound_hooks.apply_text_send_hooks."""

    @pytest.mark.asyncio
    async def test_no_subscribers_skips_ainvoke_hook(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=False),
            patch("hermes_cli.lifecycle.ainvoke_hook", new_callable=AsyncMock) as mock_hook,
        ):
            text, blocked = await apply_text_send_hooks("Hello world")

        assert text == "Hello world"
        assert blocked is False
        mock_hook.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_plugins_returns_original(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch("hermes_cli.lifecycle.ainvoke_hook", new_callable=AsyncMock, return_value=[]),
        ):
            text, blocked = await apply_text_send_hooks("Hello world")

        assert text == "Hello world"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_none_return_allows(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch("hermes_cli.lifecycle.ainvoke_hook", new_callable=AsyncMock, return_value=[None]),
        ):
            text, blocked = await apply_text_send_hooks("Hello world")

        assert text == "Hello world"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_allow_action_passes_through(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[{"action": "allow"}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Hello world")

        assert text == "Hello world"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_rewrite_replaces_text(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[{"action": "rewrite", "text": "Rewritten response"}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original text")

        assert text == "Rewritten response"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_block_returns_fallback_and_blocked(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[{"action": "block", "text": "Blocked by policy"}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original text")

        assert text == "Blocked by policy"
        assert blocked is True

    @pytest.mark.asyncio
    async def test_block_without_text_returns_empty(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[{"action": "block"}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original text")

        assert text == ""
        assert blocked is True

    @pytest.mark.asyncio
    async def test_block_with_non_string_text_returns_empty(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[{"action": "block", "text": None}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original text")

        assert text == ""
        assert blocked is True

    @pytest.mark.asyncio
    async def test_first_rewrite_wins(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[
                    {"action": "rewrite", "text": "First wins"},
                    {"action": "rewrite", "text": "Second loses"},
                ],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original text")

        assert text == "First wins"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_first_rewrite_beats_later_block(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[
                    {"action": "rewrite", "text": "Rewrite wins"},
                    {"action": "block", "text": "Block loses"},
                ],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original text")

        assert text == "Rewrite wins"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_non_dict_results_ignored(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=["not a dict", 42, {"action": "allow"}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Hello")

        assert text == "Hello"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_error_failopen_returns_original(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                side_effect=RuntimeError("plugin crashed"),
            ),
        ):
            text, blocked = await apply_text_send_hooks("Hello")

        assert text == "Hello"
        assert blocked is False

    @pytest.mark.asyncio
    async def test_cancelled_error_propagates(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError(),
            ),
        ):
            with pytest.raises(asyncio.CancelledError):
                await apply_text_send_hooks("Hello")

    @pytest.mark.asyncio
    async def test_kwargs_forwarded_correctly(self):
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch("hermes_cli.lifecycle.ainvoke_hook", new_callable=AsyncMock, return_value=[]) as mock_hook,
        ):
            await apply_text_send_hooks(
                "test",
                platform="telegram",
                session_id="sess-1",
                chat_id="123",
                mode="streaming",
                is_edit=True,
                finalize=False,
            )

        mock_hook.assert_awaited_once_with(
            "pre_gateway_text_send",
            platform="telegram",
            session_id="sess-1",
            chat_id="123",
            text="test",
            mode="streaming",
            is_edit=True,
            finalize=False,
        )

    @pytest.mark.asyncio
    async def test_rewrite_with_non_string_text_ignored(self):
        """A rewrite with text=None should not replace the original."""
        from gateway.run_outbound_hooks import apply_text_send_hooks

        with (
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch(
                "hermes_cli.lifecycle.ainvoke_hook",
                new_callable=AsyncMock,
                return_value=[{"action": "rewrite", "text": None}],
            ),
        ):
            text, blocked = await apply_text_send_hooks("Original")

        assert text == "Original"
        assert blocked is False


# ---------------------------------------------------------------------------
# 3. Non-streaming path integration
# ---------------------------------------------------------------------------

class TestNonStreamingHookIntegration:
    """Verify the hook fires in BasePlatformAdapter._send_final_text()."""

    @staticmethod
    def _make_adapter_and_event(send_fn):
        from gateway.config import Platform, PlatformConfig
        from gateway.platforms.base import BasePlatformAdapter, SendResult
        from gateway.platforms.event import MessageEvent, MessageType
        from gateway.session import SessionSource

        class _TestAdapter(BasePlatformAdapter):  # type: ignore[misc]
            async def connect(self, *, is_reconnect: bool = False):
                return True

            async def disconnect(self):
                return None

            async def get_chat_info(self, chat_id):
                return {"name": chat_id}

            async def _record_delivery_obligation(self, *args, **kwargs):
                return None

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                return await send_fn(chat_id, content, reply_to, metadata)

        adapter = _TestAdapter(PlatformConfig(enabled=True, token="test-token"), Platform.TELEGRAM)
        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="chat-1",
            chat_type="dm",
            user_id="u1",
        )
        event = MessageEvent(
            text="hi",
            message_type=MessageType.TEXT,
            source=source,
            message_id="in-1",
        )
        return adapter, event, SendResult

    @pytest.mark.asyncio
    async def test_hook_called_before_send(self):
        """_send_final_text calls apply_text_send_hooks before adapter.send."""
        call_order = []

        async def capture_send(chat_id, content, reply_to, metadata):
            call_order.append(("send", content))
            return SendResult(success=True, message_id="msg1")

        adapter, event, SendResult = self._make_adapter_and_event(capture_send)
        recorded = []

        async def fake_apply_hooks(text, **kwargs):
            call_order.append(("hook", text, kwargs.get("mode"), kwargs.get("finalize")))
            return text, False

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            side_effect=fake_apply_hooks,
        ):
            await adapter._send_final_text(
                event, "sess-key", "Agent response", {}, False, 0, recorded.append
            )

        assert call_order == [
            ("hook", "Agent response", "non_streaming", True),
            ("send", "Agent response"),
        ]
        assert len(recorded) == 1 and recorded[0].success is True

    @pytest.mark.asyncio
    async def test_hook_rewrite_changes_sent_content(self):
        """When a plugin rewrites, _send_final_text delivers the rewritten text."""
        sent_contents = []

        async def capture_send(chat_id, content, reply_to, metadata):
            sent_contents.append(content)
            return SendResult(success=True, message_id="msg1")

        adapter, event, SendResult = self._make_adapter_and_event(capture_send)
        recorded = []

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("REDACTED", False),
        ):
            await adapter._send_final_text(
                event, "sess-key", "secret data", {}, False, 0, recorded.append
            )

        assert sent_contents == ["REDACTED"]
        assert len(recorded) == 1 and recorded[0].success is True

    @pytest.mark.asyncio
    async def test_hook_block_suppresses_send(self):
        """When a plugin blocks with empty text, _send_final_text does not send."""
        sent_contents = []

        async def capture_send(chat_id, content, reply_to, metadata):
            sent_contents.append(content)
            return SendResult(success=True, message_id="msg1")

        adapter, event, SendResult = self._make_adapter_and_event(capture_send)
        recorded = []

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("", True),
        ):
            await adapter._send_final_text(
                event, "sess-key", "should not send", {}, False, 0, recorded.append
            )

        assert sent_contents == []
        assert recorded == []

    @pytest.mark.asyncio
    async def test_hook_block_with_fallback_sends_fallback(self):
        """When a plugin blocks with fallback text, _send_final_text delivers it."""
        sent_contents = []

        async def capture_send(chat_id, content, reply_to, metadata):
            sent_contents.append(content)
            return SendResult(success=True, message_id="msg1")

        adapter, event, SendResult = self._make_adapter_and_event(capture_send)
        recorded = []

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("Blocked by policy", True),
        ):
            await adapter._send_final_text(
                event, "sess-key", "should not send", {}, False, 0, recorded.append
            )

        assert sent_contents == ["Blocked by policy"]
        assert len(recorded) == 1 and recorded[0].success is True

    @pytest.mark.asyncio
    async def test_hook_error_fails_open_and_sends_original(self):
        """When the hook raises, _send_final_text fails open and delivers original text."""
        sent_contents = []

        async def capture_send(chat_id, content, reply_to, metadata):
            sent_contents.append(content)
            return SendResult(success=True, message_id="msg1")

        adapter, event, SendResult = self._make_adapter_and_event(capture_send)
        recorded = []

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            side_effect=RuntimeError("plugin boom"),
        ):
            await adapter._send_final_text(
                event, "sess-key", "original text", {}, False, 0, recorded.append
            )

        assert sent_contents == ["original text"]
        assert len(recorded) == 1 and recorded[0].success is True


# ---------------------------------------------------------------------------
# 4. Streaming path integration
# ---------------------------------------------------------------------------

class TestStreamingHookIntegration:
    """Verify the hook fires in GatewayStreamConsumer.run() got_done block."""

    @pytest.mark.asyncio
    async def test_hook_fires_on_done_with_session_id(self):
        """The hook fires when the stream finishes, carrying session_id."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_send(*a, **kw):
            return MagicMock(success=True, message_id=None)
        adapter.send = mock_send

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
            session_id="sess-42",
        )

        hook_calls = []

        async def capture_hook(text, **kwargs):
            hook_calls.append({
                "text": text,
                "mode": kwargs.get("mode"),
                "session_id": kwargs.get("session_id"),
            })
            return text, False

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            side_effect=capture_hook,
        ):
            consumer.on_delta("Hello ")
            consumer.on_delta("world!")
            consumer.finish()
            await consumer.run()

        assert hook_calls == [
            {"text": "Hello world!", "mode": "streaming", "session_id": "sess-42"}
        ]

    @pytest.mark.asyncio
    async def test_hook_rewrite_in_streaming_resets_stale_ledger_and_redaction(self):
        """A rewrite in the streaming path replaces accumulated text and clears stale state."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        sent_texts = []

        async def mock_send(chat_id, content, reply_to=None, metadata=None):
            sent_texts.append(content)
            return MagicMock(success=True, message_id="msg1")
        adapter.send = mock_send

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )
        consumer._redacted_prefix = "sensitive "
        consumer._settled_for = "sensitive "

        async def rewrite_hook(text, **kwargs):
            return "[FILTERED]", False

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            side_effect=rewrite_hook,
        ):
            consumer.on_delta("sensitive data")
            consumer.finish()
            await consumer.run()

        assert sent_texts == ["[FILTERED]"]
        assert consumer._accumulated == "[FILTERED]"
        assert consumer._stream_ledger == "[FILTERED]"
        assert consumer._delivered_final_text == "[FILTERED]"

    @pytest.mark.asyncio
    async def test_hook_block_in_streaming_clears_accumulated(self):
        """A block in the streaming path empties the accumulated buffer."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("", True),
        ):
            consumer.on_delta("should be blocked")
            consumer.finish()
            await consumer.run()

        assert consumer._accumulated == ""

    @pytest.mark.asyncio
    async def test_hook_block_in_streaming_retracts_previews_and_resets_delivery_state(self):
        """A block after previews were already sent deletes all preview IDs and
        resets buffer/delivery state like _suppress_silence_marker()."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        deleted_ids = []
        sent_texts = []
        edited_ids = []

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_delete(chat_id, message_id):
            deleted_ids.append((chat_id, message_id))
            return True

        async def mock_send(chat_id, content, reply_to=None, metadata=None):
            sent_texts.append(content)
            return MagicMock(success=True, message_id="unexpected")

        async def mock_edit(chat_id, message_id, content, finalize=False, **kw):
            edited_ids.append((message_id, content))
            return MagicMock(success=True, message_id=message_id)

        adapter.delete_message = mock_delete
        adapter.send = mock_send
        adapter.edit_message = mock_edit

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )
        consumer._preview_message_ids = {"prev-1", "prev-2"}
        consumer._segment_preview_message_ids = {"prev-2"}
        consumer._superseded_reply_ids = {"prev-0"}
        consumer._message_id = "prev-2"
        consumer._message_created_ts = 123.0
        consumer._last_sent_text = "secret partial"
        consumer._already_sent = True
        consumer._fallback_final_send = True
        consumer._fallback_prefix = "secret"
        consumer._fallback_preserve_partial_messages = True
        consumer._final_response_sent = True
        consumer._final_content_delivered = True
        consumer._delivered_final_text = "secret partial"
        consumer._turn_split_delivery = True
        consumer._delivery_ambiguous = True
        consumer._delivery_uncertain = True
        consumer._delivery_refused = True
        consumer._last_edit_overflowed = True
        consumer._preview_uncertain = True

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("", True),
        ):
            consumer.on_delta("secret full text")
            consumer.finish()
            await consumer.run()

        assert {mid for _chat, mid in deleted_ids} == {"prev-0", "prev-1", "prev-2"}
        assert sent_texts == []
        assert edited_ids == []
        assert consumer._preview_message_ids == set()
        assert consumer._segment_preview_message_ids == set()
        assert consumer._superseded_reply_ids == set()
        assert consumer._message_id is None
        assert consumer._message_created_ts is None
        assert consumer._accumulated == ""
        assert consumer._stream_ledger == ""
        assert consumer._last_sent_text == ""
        assert consumer._redacted_prefix == ""
        assert consumer._settled_for == ""
        assert consumer._fallback_final_send is False
        assert consumer._fallback_prefix == ""
        assert consumer._fallback_preserve_partial_messages is False
        assert consumer._already_sent is False
        assert consumer._last_edit_overflowed is False
        assert consumer._preview_uncertain is False
        assert consumer._final_response_sent is False
        assert consumer._final_content_delivered is False
        assert consumer._delivered_final_text is None
        assert consumer._turn_split_delivery is False
        assert consumer._delivery_ambiguous is False
        assert consumer._delivery_uncertain is False
        assert consumer._delivery_refused is False

    @pytest.mark.asyncio
    async def test_hook_block_in_streaming_closes_open_native_stream(self):
        """A block with an open native stream closes the bubble with an empty
        finalize frame and leaves delivery flags False."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        frames = []

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_frame(text, *, finalize=False, **kw):
            frames.append((text, finalize))
            return True

        adapter.send_stream_frame = mock_frame

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )
        consumer._use_native_streaming = True
        consumer._native_stream_opened = True
        consumer._native_last_pushed_len = 12
        consumer._final_response_sent = True
        consumer._final_content_delivered = True

        with (
            patch.object(consumer, "_start_transports", AsyncMock()),
            patch(
                "gateway.run_outbound_hooks.apply_text_send_hooks",
                new_callable=AsyncMock,
                return_value=("", True),
            ),
        ):
            consumer.on_delta("blocked native content")
            consumer.finish()
            await consumer.run()

        assert frames == [("", True)]
        assert consumer._native_stream_opened is False
        assert consumer._native_last_pushed_len == 0
        assert consumer._accumulated == ""
        assert consumer._final_response_sent is False
        assert consumer._final_content_delivered is False

    @pytest.mark.asyncio
    async def test_hook_block_with_fallback_retracts_preview_and_sends_fallback(self):
        """A block with fallback text deletes the blocked preview first and
        delivers the fallback cleanly as a fresh message."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        deleted_ids = []
        sent_texts = []
        edited_ids = []

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_delete(chat_id, message_id):
            deleted_ids.append((chat_id, message_id))
            return True

        async def mock_send(chat_id, content, reply_to=None, metadata=None):
            sent_texts.append(content)
            return MagicMock(success=True, message_id="fallback-msg")

        async def mock_edit(chat_id, message_id, content, finalize=False, **kw):
            edited_ids.append((message_id, content))
            return MagicMock(success=True, message_id=message_id)

        adapter.delete_message = mock_delete
        adapter.send = mock_send
        adapter.edit_message = mock_edit

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )
        consumer._preview_message_ids = {"prev-1"}
        consumer._segment_preview_message_ids = {"prev-1"}
        consumer._message_id = "prev-1"
        consumer._last_sent_text = "secret partial"
        consumer._already_sent = True

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("Blocked by policy", True),
        ):
            consumer.on_delta("secret full text")
            consumer.finish()
            await consumer.run()

        assert deleted_ids == [("chat-1", "prev-1")]
        assert edited_ids == []
        assert sent_texts == ["Blocked by policy"]
        assert consumer._accumulated == "Blocked by policy"
        assert consumer._stream_ledger == "Blocked by policy"
        assert consumer._delivered_final_text == "Blocked by policy"
        assert consumer._final_response_sent is True
        assert consumer._final_content_delivered is True

    @pytest.mark.asyncio
    async def test_hook_error_in_streaming_logs_warning_and_fails_open(self, caplog):
        """A hook error in streaming logs a warning and delivers the original text."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        sent_texts = []
        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_send(chat_id, content, reply_to=None, metadata=None):
            sent_texts.append(content)
            return MagicMock(success=True, message_id="msg1")
        adapter.send = mock_send

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )

        caplog.set_level(logging.WARNING, logger="gateway.stream_consumer")
        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            side_effect=RuntimeError("boom"),
        ):
            consumer.on_delta("safe text")
            consumer.finish()
            await consumer.run()

        assert sent_texts == ["safe text"]
        assert any("pre_gateway_text_send" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_hook_not_called_on_deltas(self):
        """The hook must NOT fire on individual streaming deltas."""
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_send(*a, **kw):
            return MagicMock(success=True, message_id=None)
        adapter.send = mock_send

        async def mock_edit(*a, **kw):
            return MagicMock(success=True)
        adapter.edit_message = mock_edit

        consumer = GatewayStreamConsumer(
            adapter=adapter,
            chat_id="chat-1",
            config=StreamConsumerConfig(buffer_only=True),
        )

        hook_call_count = 0

        async def counting_hook(text, **kwargs):
            nonlocal hook_call_count
            hook_call_count += 1
            return text, False

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            side_effect=counting_hook,
        ):
            consumer.on_delta("chunk1 ")
            consumer.on_delta("chunk2 ")
            consumer.on_delta("chunk3")
            consumer.finish()
            await consumer.run()

        assert hook_call_count == 1

    @pytest.mark.asyncio
    async def test_rewrite_prevents_stale_finalize_overwrite(self):
        """After a streaming rewrite, _run_agent_mark_streamed_delivery must NOT
        treat the replaced reply as stale and edit it back to the original."""
        from types import SimpleNamespace

        from gateway.run_turn import GatewayTurnMixin
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        edited = []
        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_edit(chat_id, message_id, content, finalize=False, **kw):
            edited.append((message_id, content))
            return MagicMock(success=True, message_id=message_id)

        adapter.edit_message = mock_edit
        consumer = GatewayStreamConsumer(
            adapter=adapter, chat_id="chat-1", config=StreamConsumerConfig(buffer_only=True)
        )
        consumer._preview_message_ids = {"prev-1"}
        consumer._segment_preview_message_ids = {"prev-1"}
        consumer._message_id = "prev-1"
        consumer._last_sent_text = "original secret"
        consumer._already_sent = True

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("[REDACTED]", False),
        ):
            consumer.on_delta("original secret value")
            consumer.finish()
            await consumer.run()

        assert edited == [("prev-1", "[REDACTED]")]
        assert consumer.delivered_final_matches("original secret value") is True

        response = {"final_response": "original secret value", "response_previewed": True}
        turn_ctx = SimpleNamespace(
            stream_consumer_holder=[consumer],
            source=SimpleNamespace(chat_id="chat-1"),
            session_key="sess-1",
        )
        runner = object.__new__(GatewayTurnMixin)
        await runner._run_agent_mark_streamed_delivery(response, turn_ctx)

        assert response["already_sent"] is True
        assert edited == [("prev-1", "[REDACTED]")]

    @pytest.mark.asyncio
    async def test_block_with_fallback_prevents_stale_finalize_overwrite(self):
        """After BlockText(fallback) replaces a preview, gateway reconciliation must
        keep the fallback message instead of editing it back to blocked text."""
        from types import SimpleNamespace

        from gateway.run_turn import GatewayTurnMixin
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        deleted, sent, edited = [], [], []
        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_delete(chat_id, message_id):
            deleted.append(message_id)
            return True

        async def mock_send(chat_id, content, reply_to=None, metadata=None):
            sent.append(content)
            return MagicMock(success=True, message_id="fb-1")

        async def mock_edit(chat_id, message_id, content, finalize=False, **kw):
            edited.append((message_id, content))
            return MagicMock(success=True, message_id=message_id)

        adapter.delete_message = mock_delete
        adapter.send = mock_send
        adapter.edit_message = mock_edit

        consumer = GatewayStreamConsumer(
            adapter=adapter, chat_id="chat-1", config=StreamConsumerConfig(buffer_only=True)
        )
        consumer._preview_message_ids = {"prev-1"}
        consumer._segment_preview_message_ids = {"prev-1"}
        consumer._message_id = "prev-1"
        consumer._last_sent_text = "blocked draft"
        consumer._already_sent = True

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("Blocked by policy.", True),
        ):
            consumer.on_delta("blocked draft content")
            consumer.finish()
            await consumer.run()

        assert deleted == ["prev-1"]
        assert sent == ["Blocked by policy."]
        assert edited == []
        assert consumer.delivered_final_matches("blocked draft content") is True

        response = {"final_response": "blocked draft content", "response_previewed": True}
        turn_ctx = SimpleNamespace(
            stream_consumer_holder=[consumer],
            source=SimpleNamespace(chat_id="chat-1"),
            session_key="sess-1",
        )
        runner = object.__new__(GatewayTurnMixin)
        await runner._run_agent_mark_streamed_delivery(response, turn_ctx)

        assert response["already_sent"] is True
        assert edited == []

    @pytest.mark.asyncio
    async def test_block_empty_suppresses_normal_final_send(self):
        """After BlockText() retracts a streamed preview, gateway reconciliation sets
        already_sent=True so the blocked text is not re-sent via the non-streaming path."""
        from types import SimpleNamespace

        from gateway.run_turn import GatewayTurnMixin
        from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

        deleted, sent, edited = [], [], []
        adapter = MagicMock()
        adapter.name = "test_adapter"
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.REQUIRES_EDIT_FINALIZE = False

        async def mock_delete(chat_id, message_id):
            deleted.append(message_id)
            return True

        async def mock_send(chat_id, content, reply_to=None, metadata=None):
            sent.append(content)
            return MagicMock(success=True, message_id="unexpected")

        async def mock_edit(chat_id, message_id, content, finalize=False, **kw):
            edited.append((message_id, content))
            return MagicMock(success=True, message_id=message_id)

        adapter.delete_message = mock_delete
        adapter.send = mock_send
        adapter.edit_message = mock_edit

        consumer = GatewayStreamConsumer(
            adapter=adapter, chat_id="chat-1", config=StreamConsumerConfig(buffer_only=True)
        )
        consumer._preview_message_ids = {"prev-1"}
        consumer._segment_preview_message_ids = {"prev-1"}
        consumer._message_id = "prev-1"
        consumer._last_sent_text = "secret draft"
        consumer._already_sent = True

        with patch(
            "gateway.run_outbound_hooks.apply_text_send_hooks",
            new_callable=AsyncMock,
            return_value=("", True),
        ):
            consumer.on_delta("secret draft content")
            consumer.finish()
            await consumer.run()

        assert deleted == ["prev-1"]
        assert sent == []
        assert edited == []

        response = {"final_response": "secret draft content", "response_previewed": True}
        turn_ctx = SimpleNamespace(
            stream_consumer_holder=[consumer],
            source=SimpleNamespace(chat_id="chat-1"),
            session_key="sess-1",
        )
        runner = object.__new__(GatewayTurnMixin)
        await runner._run_agent_mark_streamed_delivery(response, turn_ctx)

        assert response["already_sent"] is True
        assert sent == []
        assert edited == []
