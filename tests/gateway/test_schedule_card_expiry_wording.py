"""A schedule card that expired before it was tapped says so in job terms on WhatsApp Cloud, Matrix and
the relay: the tap runs outside the send's kind binding, so each adapter keeps the card's kind, and its
expiry never claims a command was not run (GottZ r2 2.7)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.base_exec_approval import with_approval_kind
from tests.gateway import test_approval_card_request_binding as _binding

SESSION = _binding.SESSION
newer_request_pending = _binding.newer_request_pending  # the fixture: req-old settled, req-new still waiting

PLAN = 'Schedule "check-in" (tomorrow at 09:00): remind me to check in'


async def _whatsapp(kind):
    from plugins.platforms.whatsapp_cloud.adapter import WhatsAppCloudAdapter
    adapter = WhatsAppCloudAdapter(PlatformConfig(enabled=True, extra={"phone_number_id": "1", "access_token": "t"}))
    send = AsyncMock()
    with patch.object(adapter, "_post_message_result", new=AsyncMock(return_value=SendResult(success=True, message_id="w1"))), \
            patch.object(adapter, "send", new=send):
        await with_approval_kind(kind, adapter.send_exec_approval(
            chat_id="15551234567", command=PLAN, session_key=SESSION, description=PLAN, request_id="req-old"))
        await adapter._handle_approval_tap("15551234567", {}, ["appr", next(iter(adapter._exec_approval_state)), "approve"])
    return " ".join(str(arg) for call in send.await_args_list for arg in call.args)


async def _matrix(kind):
    from plugins.platforms.matrix.adapter import MatrixAdapter
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="tok", extra={"homeserver": "https://matrix.example.org"}))
    adapter._user_id, adapter._client = "@bot:example.org", MagicMock()
    adapter.set_authorization_check(lambda *_a, **_k: True)
    send = AsyncMock(return_value=SendResult(success=True, message_id="$card"))
    with patch.object(adapter, "send", new=send), patch.object(adapter, "_send_reaction", new=AsyncMock(return_value=None)):
        await with_approval_kind(kind, adapter.send_exec_approval(
            chat_id="!room:x", command=PLAN, session_key=SESSION, description=PLAN, request_id="req-old"))
        await adapter._on_reaction(SimpleNamespace(
            sender="@alice:x", event_id="$react", room_id="!room:x",
            content={"m.relates_to": {"event_id": "$card", "key": "\u2705"}}))
    return str(send.await_args_list[-1].args[1])


async def _relay(kind):
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor
    from gateway.session import SessionSource
    from tests.gateway.relay.stub_connector import StubConnector
    desc = CapabilityDescriptor(
        contract_version=CONTRACT_VERSION, platform="telegram", label="Telegram", max_message_length=4096,
        supports_draft_streaming=False, supports_edit=True, supports_threads=True, markdown_dialect="markdown_v2",
        len_unit="utf16", supported_ops=("send", "edit", "typing", "get_chat_info", "send_media", "prompt", "react"))
    stub = StubConnector(desc)
    adapter = RelayAdapter(PlatformConfig(), desc, transport=stub)
    acks = []
    with patch.object(adapter, "_send_lifecycle_ack", side_effect=lambda _chat, label, _meta: acks.append(label)):
        await with_approval_kind(kind, adapter.send_exec_approval("c1", PLAN, SESSION, description=PLAN, request_id="req-old"))
        await adapter._consume_prompt_response(MessageEvent(
            text="/once", message_type=MessageType.COMMAND,
            source=SessionSource(platform="telegram", chat_id="c1", chat_type="dm", user_id="u1"),
            prompt_response={"prompt_id": stub.sent[-1]["prompt_id"], "option_id": "once"}))
    return " ".join(acks)


@pytest.mark.asyncio
@pytest.mark.parametrize("press", [_whatsapp, _matrix, _relay])
async def test_an_expired_schedule_card_speaks_of_the_job_not_a_command(newer_request_pending, press):
    schedule, command = await press("schedule"), await press("command")
    assert schedule and "command" not in schedule.lower(), schedule
    assert "command" in command.lower(), command  # a command card keeps its own wording
