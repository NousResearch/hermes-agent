"""The gateway stamp that makes a group busy-ack a whisper: ``ephemeral_for``.

Only a Telegram group TEXT busy-ack is scoped to its sender; DMs, other platforms and
non-text events keep the ordinary ack path (no metadata key).
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.platforms.base import SessionSource
from gateway.platforms.event import MessageEvent, MessageType


def _event(*, platform=Platform.TELEGRAM, chat_type="group", chat_id="-100123",
           user_id="42", message_type=MessageType.TEXT):
    source = SessionSource(platform=platform, chat_id=chat_id, chat_type=chat_type, user_id=user_id)
    return MessageEvent(text="hello", message_type=message_type, source=source, message_id="m1")


def _runner():
    runner = object.__new__(GatewayRunner)
    runner.config = MagicMock()
    runner.config.group_sessions_per_user = True
    runner.config.thread_sessions_per_user = False
    runner._thread_metadata_for_source = lambda source, reply_to=None: {"thread_id": "9"}
    return runner


def _adapter():
    adapter = MagicMock()
    adapter._send_with_retry = AsyncMock()
    return adapter


class TestBusyAckEphemeral:
    @pytest.mark.asyncio
    async def test_group_text_ack_asks_for_a_whisper(self):
        runner, adapter = _runner(), _adapter()
        await GatewayRunner._send_busy_ack_reply(runner, _event(), adapter, "⏳ Working")

        metadata = adapter._send_with_retry.call_args.kwargs["metadata"]
        assert metadata["ephemeral_for"] == "42"
        assert metadata["thread_id"] == "9"  # routing metadata survives the merge

    @pytest.mark.asyncio
    async def test_direct_message_ack_is_not_scoped(self):
        runner, adapter = _runner(), _adapter()
        await GatewayRunner._send_busy_ack_reply(
            runner, _event(chat_type="dm", chat_id="860026573"), adapter, "⏳ Working")

        assert "ephemeral_for" not in adapter._send_with_retry.call_args.kwargs["metadata"]

    @pytest.mark.asyncio
    async def test_other_platforms_are_not_scoped(self):
        runner, adapter = _runner(), _adapter()
        await GatewayRunner._send_busy_ack_reply(
            runner, _event(platform=Platform.DISCORD), adapter, "⏳ Working")

        assert "ephemeral_for" not in adapter._send_with_retry.call_args.kwargs["metadata"]

    @pytest.mark.asyncio
    async def test_non_text_ack_is_not_scoped(self):
        runner, adapter = _runner(), _adapter()
        await GatewayRunner._send_busy_ack_reply(
            runner, _event(message_type=MessageType.VOICE), adapter, "⏳ Working")

        assert "ephemeral_for" not in adapter._send_with_retry.call_args.kwargs["metadata"]

    @pytest.mark.asyncio
    async def test_missing_user_id_is_not_scoped(self):
        runner, adapter = _runner(), _adapter()
        await GatewayRunner._send_busy_ack_reply(
            runner, _event(user_id=None), adapter, "⏳ Working")

        assert "ephemeral_for" not in adapter._send_with_retry.call_args.kwargs["metadata"]
