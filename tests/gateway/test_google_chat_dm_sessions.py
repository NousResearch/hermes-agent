"""Native Google Chat DM sessions use the thread from the first turn."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from tests.gateway import test_google_chat as _google_chat
from tests.gateway.test_google_chat import _FakeHttpError, _make_chat_envelope

adapter = _google_chat.adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("native_event", [True, False], ids=["chat-api", "workspace-add-on"])
async def test_native_dm_sessions_isolate_first_messages_and_keep_followups(adapter, native_event):
    from gateway.session import build_session_key

    adapter.handle_message = AsyncMock()
    a = "spaces/S/threads/A"
    b = "spaces/S/threads/B"
    for message_id, thread in enumerate((a, b, a)):
        msg = _make_chat_envelope(
            msg_name=f"spaces/S/messages/{message_id}", thread_name=thread,
        )["chat"]["messagePayload"]["message"]
        # Chat reports session state in the event's space; the nested message
        # need not repeat it.
        space = dict(msg["space"], sessionState="THREAD")
        envelope = {"type": "MESSAGE", "space": space, "message": msg}
        if not native_event:
            envelope = {"chat": {"messagePayload": {"space": space, "message": msg}}}
        await adapter.dispatch_http_event(envelope)

    sources = [call.args[0].source for call in adapter.handle_message.await_args_list]
    assert [source.thread_id for source in sources] == [a, b, a]
    first, other, followup = map(build_session_key, sources)
    assert first != other
    assert first == followup

@pytest.mark.asyncio
async def test_native_dm_without_session_thread_does_not_use_shared_context(adapter):
    payload = _make_chat_envelope()["chat"]["messagePayload"]
    payload["space"]["sessionState"] = "THREAD"
    payload["message"].pop("thread")
    adapter.handle_message = AsyncMock()

    await adapter.dispatch_http_event({"type": "MESSAGE", **payload})

    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_each_dm_session_finalizes_only_its_own_working_marker(adapter):
    from gateway.platforms.base import SendResult

    chat_id = "spaces/S"
    a, b = (f"{chat_id}/threads/{suffix}" for suffix in ("A", "B"))

    async def create(chat, body):
        thread = body["thread"]["name"]
        return SendResult(success=True, message_id=f"{chat}/messages/{thread.rsplit('/', 1)[-1]}")

    adapter._create_message = AsyncMock(side_effect=create)
    adapter._patch_message = AsyncMock(return_value=SendResult(success=True))

    # Two different sessions in the same DM can have running turns.
    await asyncio.gather(*(adapter.send_typing(chat_id, {"thread_id": thread}) for thread in (a, b)))
    await asyncio.gather(*(adapter.send(chat_id, answer, metadata={"thread_id": thread})
                           for thread, answer in ((a, "alpha"), (b, "bravo"))))

    assert adapter._create_message.await_count == 2
    assert {call.args[1]["thread"]["name"] for call in adapter._create_message.await_args_list} == {a, b}
    assert {call.args[0]: call.args[1]["text"] for call in adapter._patch_message.await_args_list} == {
        f"{chat_id}/messages/A": "alpha",
        f"{chat_id}/messages/B": "bravo",
    }

@pytest.mark.asyncio
async def test_missing_working_marker_recreates_reply_in_original_thread(adapter):
    from gateway.platforms.base import SendResult

    chat_id = "spaces/S"
    thread = f"{chat_id}/threads/A"
    adapter._typing_messages[thread] = f"{chat_id}/messages/marker"
    adapter._patch_message = AsyncMock(side_effect=_FakeHttpError(404))
    adapter._create_message = AsyncMock(return_value=SendResult(success=True))

    result = await adapter.send(chat_id, "answer", metadata={"thread_id": thread})

    assert result.success
    adapter._create_message.assert_awaited_once_with(chat_id, {"text": "answer", "thread": {"name": thread}})
