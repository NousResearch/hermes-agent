"""Native Google Chat DM sessions use the thread from the first turn."""

import asyncio
import dataclasses
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from cron.scheduler_delivery import _THREAD_REPLY_CHAT_TYPE, _live_route_metadata
from gateway.config import Platform, PlatformConfig
from gateway.session import SessionSource, build_session_key
from plugins.platforms.google_chat.threads import SessionSpaces
from tests.cron.test_cron_relay_dm_origin_user_id import _target
from tests.gateway import test_google_chat as _google_chat
from tests.gateway.test_google_chat import _FakeHttpError, _make_chat_envelope
from tests.gateway.test_handoff_thread_session_key import _handoff_destination

adapter = _google_chat.adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("native_event", [True, False], ids=["chat-api", "workspace-add-on"])
async def test_native_dm_sessions_isolate_first_messages_and_keep_followups(adapter, native_event):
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
    adapter._typing_messages[_google_chat._gc_mod._card_key(chat_id, thread)] = f"{chat_id}/messages/marker"
    adapter._patch_message = AsyncMock(side_effect=_FakeHttpError(404))
    adapter._create_message = AsyncMock(return_value=SendResult(success=True))

    result = await adapter.send(chat_id, "answer", metadata={"thread_id": thread})

    assert result.success
    adapter._create_message.assert_awaited_once_with(chat_id, {"text": "answer", "thread": {"name": thread}})


async def _thread_ids(adapter, *threads):
    """The session thread each message of a DM is filed under, from events that do not state ``sessionState``."""
    for thread in threads:
        payload = _make_chat_envelope(msg_name=f"spaces/S/messages/{thread[-1]}{len(adapter.handle_message.await_args_list)}",
                                      thread_name=thread)["chat"]["messagePayload"]
        await adapter.dispatch_http_event({"type": "MESSAGE", **payload})
    return [call.args[0].source.thread_id for call in adapter.handle_message.await_args_list]


@pytest.mark.asyncio
async def test_unstated_session_state_is_looked_up_once_and_again_after_it_expires(adapter):
    a, b, c = (f"spaces/S/threads/{x}" for x in "ABC")
    adapter._get_space = AsyncMock(return_value={"name": "spaces/S", "sessionState": "NOT_SUPPORTED"})
    adapter._session_spaces = SessionSpaces(adapter._get_space)
    assert await _thread_ids(adapter, a, b) == [None, None]
    assert adapter._get_space.await_count == 1

    # Agentic features are switched on in the console while the gateway runs.
    adapter._get_space.return_value = {"name": "spaces/S", "sessionState": "THREAD"}
    adapter._session_spaces._known["spaces/S"] = (False, 0.0)
    assert await _thread_ids(adapter, c) == [None, None, c]


@pytest.fixture
def opened(adapter):
    """The thread each posted message lands in, in a DM where a message without one opens its own."""
    adapter._get_space = AsyncMock(return_value={"name": "spaces/S", "sessionState": "THREAD"})
    adapter._session_spaces = SessionSpaces(adapter._get_space)
    threads = []

    async def post(sync_fn, **_kwargs):
        sync_fn()
        body = adapter._chat_api.spaces().messages().create.call_args.kwargs["body"]
        threads.append((body.get("thread") or {"name": f"spaces/S/threads/{len(threads) + 1}"})["name"])
        return {"name": f"spaces/S/messages/{len(threads)}", "thread": {"name": threads[-1]}}

    adapter._call_with_retry = post
    return threads


@pytest.mark.asyncio
async def test_a_long_delivery_without_a_thread_is_one_session(adapter, opened):
    await adapter.send("spaces/S", "row\n" * 2000, metadata={"job_id": "j"})
    assert opened == ["spaces/S/threads/1"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", ["report", "handoff", "user message"])
async def test_an_unrelated_file_does_not_land_in_an_earlier_session(adapter, opened, earlier):
    if earlier == "report":
        await adapter.send("spaces/S", "briefing", metadata={"job_id": "j"})
    elif earlier == "handoff":
        await adapter.create_handoff_thread("spaces/S", "Hermes — report")
    else:
        await _thread_ids(adapter, "spaces/S/threads/A")
    target = _target({"platform": "google_chat", "chat_id": "spaces/S"}, adapters={Platform("google_chat"): adapter})
    _thread, _route_metadata, media_metadata = _live_route_metadata(target)
    await adapter.send_image("spaces/S", "https://example.com/chart.png", metadata=media_metadata)
    assert opened[-1] == f"spaces/S/threads/{len(opened)}"


@pytest.mark.asyncio
async def test_a_handoff_opens_a_session_that_its_reply_continues(adapter):
    """The cron seed and the reply in the opened thread share one session key; no thread without sessions."""
    adapter._get_space = AsyncMock(return_value={"name": "spaces/S", "sessionState": "THREAD"})
    adapter._session_spaces = SessionSpaces(adapter._get_space)
    opened = "spaces/S/threads/OPENED"
    adapter._call_with_retry = AsyncMock(return_value={"name": "spaces/S/messages/1", "thread": {"name": opened}})
    assert await adapter.create_handoff_thread("spaces/S", "Hermes — report") == opened

    assert await _thread_ids(adapter, opened) == [opened]
    reply = adapter.handle_message.await_args.args[0].source
    seed = dataclasses.replace(reply, chat_type=_THREAD_REPLY_CHAT_TYPE["google_chat"], user_id="system:cron", user_id_alt=None)
    assert build_session_key(seed) == build_session_key(reply)

    adapter._session_spaces._known["spaces/S"] = (False, float("inf"))
    assert await adapter.create_handoff_thread("spaces/S", "Hermes — report") is None


@pytest.mark.asyncio
async def test_a_send_without_the_gateway_stays_in_its_thread(monkeypatch):
    """Chat drops ``thread.name`` unless the request also says it is a reply."""
    thread = "spaces/S/threads/A"
    credentials = MagicMock(token="t")
    monkeypatch.setattr(_google_chat._gc_mod, "_load_sa_credentials_from", lambda _value: credentials)
    _google_chat._install_fake_google_auth_transport(monkeypatch)
    session = _google_chat._FakeAiohttpSession([_google_chat._FakeAiohttpResponse(200, {"name": "spaces/S/messages/M"})])
    _google_chat._install_fake_aiohttp(monkeypatch, session)

    result = await _google_chat._gc_mod._standalone_send(PlatformConfig(enabled=True), "spaces/S", "report", thread_id=thread)

    assert result["success"]
    url, request = session.calls[0]
    assert url.endswith("?messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD")
    assert request["json"]["thread"] == {"name": thread}


def test_a_cli_handoff_binds_the_session_its_reply_resolves_to():
    opened = "spaces/S/threads/OPENED"
    adapter = SimpleNamespace(create_handoff_thread=AsyncMock(return_value=opened), get_chat_info=AsyncMock(return_value={"type": "dm"}))
    _dest, handoff_key = _handoff_destination(Platform("google_chat"), "spaces/S", opened, None, adapter)
    assert handoff_key == build_session_key(SessionSource(
        platform=Platform("google_chat"), chat_id="spaces/S", chat_type="dm", user_id="ana@example.com", thread_id=opened))
