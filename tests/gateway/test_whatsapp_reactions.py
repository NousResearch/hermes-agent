"""Tests for WhatsApp message reactions and automatic processing (👀/✅/❌) hooks."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.session import SessionSource
from tests.gateway.test_whatsapp_formatting import _AsyncCM, _make_adapter


def _make_event(
    *,
    chat_id: str = "15551234567@s.whatsapp.net",
    message_id: str = "MSG_123",
    text: str = "/status",
    from_me: bool = False,
    participant: str = "15551234567@s.whatsapp.net",
) -> MessageEvent:
    source = SessionSource(
        platform=Platform.WHATSAPP,
        chat_id=chat_id,
        chat_type="group" if chat_id.endswith("@g.us") else "dm",
        user_id=participant,
    )
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=source,
        message_id=message_id,
        raw_message={
            "messageId": message_id,
            "chatId": chat_id,
            "readReceiptKey": {
                "remoteJid": chat_id,
                "id": message_id,
                "participant": participant,
                "fromMe": from_me,
            },
        },
    )


@pytest.mark.asyncio
async def test_send_reaction_posts_to_bridge_react_endpoint():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "MSG_123", "emoji": "👍"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    result = await adapter.send_reaction("15551234567", "MSG_123", "👍")

    assert result.success
    assert result.message_id == "MSG_123"
    call = adapter._http_session.post.call_args
    assert call.args[0] == "http://127.0.0.1:3000/react"
    assert call.kwargs["json"] == {
        "chatId": "15551234567@s.whatsapp.net",
        "messageId": "MSG_123",
        "emoji": "👍",
    }


@pytest.mark.asyncio
async def test_on_processing_start_leaves_eyes_reaction_for_command():
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "MSG_CMD", "emoji": "👀"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    event = _make_event(message_id="MSG_CMD", text="/help")
    await adapter.on_processing_start(event)

    call = adapter._http_session.post.call_args
    assert call.args[0] == "http://127.0.0.1:3000/react"
    assert call.kwargs["json"]["emoji"] == "👀"
    assert call.kwargs["json"]["messageId"] == "MSG_CMD"
    assert call.kwargs["json"]["key"]["id"] == "MSG_CMD"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected_emoji"),
    [
        (ProcessingOutcome.SUCCESS, "✅"),
        (ProcessingOutcome.FAILURE, "❌"),
        (ProcessingOutcome.CANCELLED, ""),
    ],
)
async def test_on_processing_complete_swaps_or_clears_reaction(outcome, expected_emoji):
    adapter = _make_adapter()
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "MSG_123", "emoji": expected_emoji})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    event = _make_event(message_id="MSG_123")
    await adapter.on_processing_complete(event, outcome)

    call = adapter._http_session.post.call_args
    assert call.args[0] == "http://127.0.0.1:3000/react"
    assert call.kwargs["json"]["emoji"] == expected_emoji


@pytest.mark.asyncio
async def test_processing_reactions_disabled_via_config_extra():
    adapter = _make_adapter()
    adapter.config.extra = {"reactions": False}
    adapter._http_session.post = MagicMock()

    event = _make_event()
    await adapter.on_processing_start(event)
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)

    adapter._http_session.post.assert_not_called()


@pytest.mark.asyncio
async def test_add_and_remove_reaction_default_to_latest_inbound_message():
    adapter = _make_adapter()
    adapter.config.extra = {"reactions": False}  # deliberate reactions stay allowed
    adapter._last_inbound_by_chat = {
        "15551234567@s.whatsapp.net": (
            "MSG_LATEST",
            {"remoteJid": "15551234567@s.whatsapp.net", "id": "MSG_LATEST", "fromMe": False},
        )
    }
    resp = MagicMock(status=200)
    resp.json = AsyncMock(return_value={"success": True, "messageId": "MSG_LATEST", "emoji": "🔥"})
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    add_res = await adapter.add_reaction("15551234567", "🔥")
    assert add_res == {"success": True, "message_id": "MSG_LATEST"}
    assert adapter._http_session.post.call_args.kwargs["json"]["emoji"] == "🔥"
    assert adapter._http_session.post.call_args.kwargs["json"]["messageId"] == "MSG_LATEST"

    rm_res = await adapter.remove_reaction("15551234567")
    assert rm_res == {"success": True, "message_id": "MSG_LATEST"}
    assert adapter._http_session.post.call_args.kwargs["json"]["emoji"] == ""


@pytest.mark.asyncio
async def test_add_reaction_without_known_message_returns_error():
    adapter = _make_adapter()
    result = await adapter.add_reaction("15551234567", "👍")
    assert result["success"] is False
    assert "message_id" in result["error"]


@pytest.mark.asyncio
async def test_on_processing_start_soft_fails_on_bridge_error():
    adapter = _make_adapter()
    resp = MagicMock(status=503)
    resp.text = AsyncMock(return_value="Not connected to WhatsApp")
    adapter._http_session.post = MagicMock(return_value=_AsyncCM(resp))

    # Must not raise even if the bridge returns 503.
    await adapter.on_processing_start(_make_event())
