"""Google Chat streamed replies through the real stream consumer, against a stand-in that keeps Chat's stream rules."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.platforms.base import SendResult
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from plugins.platforms.google_chat import native_stream
from tests.gateway import test_google_chat as _google_chat
from tests.gateway.test_google_chat import _FakeHttpError, _make_chat_envelope
from tests.waiting import async_wait_until

adapter = _google_chat.adapter

SPACE, THREAD, ASK = "spaces/S", "spaces/S/threads/T", "spaces/S/messages/ASK"
ANA = {"name": "users/12345", "email": "ana@example.com", "displayName": "Ana", "type": "HUMAN"}
EVE = {"name": "users/2", "email": "eve@example.com", "displayName": "Eve", "type": "HUMAN"}


class Chat:
    """What the user sees: ``messages`` by name, and ``open`` streams by name."""

    def __init__(self):
        self.messages, self.open, self.fail, self.n, self.frames = {}, {}, {}, 0, []

    def shows(self, text):
        letters = "".join(filter(str.isalnum, "".join([*self.messages.values(), *(shown for shown, _token in self.open.values())])))
        return "".join(filter(str.isalnum, text))[-24:] in letters

    def _next(self, prefix):
        self.n += 1
        return f"{prefix}{self.n}"

    async def stream(self, method, path, body=None, **query):
        op = {"DELETE": "delete", "PATCH": "patch"}.get(method) or path.rpartition(":")[2] if ":" in path or method != "POST" else "create"
        fault = self.fail.pop(op, None)
        if isinstance(fault, int):
            raise _FakeHttpError(fault)
        result = self._apply(op, path.partition(":")[0], body or {}, query)
        if fault == "answer lost":
            raise TimeoutError
        return result

    def _apply(self, op, name, body, query):
        if op == "create":
            assert body["referencedMessage"] == ASK and body["progressText"]
            name, text = self._next(f"{SPACE}/streamMessages/"), ""
        else:
            if name not in self.open:
                raise _FakeHttpError(404 if op == "delete" else 400)
            text, token = self.open[name]
            if op == "delete":
                return self.open.pop(name) and {}
            if token != body["nextChunkToken" if op == "patch" else "chunkToken"]:
                raise _FakeHttpError(400)
            chunks = "".join(chunk["text"] for chunk in body.get("streamContentChunks") or [])
            text = chunks if op == "patch" and query["updateMask"] == "streamContentChunks" else text + chunks
        if op == "commit":
            assert text.strip()
            del self.open[name]
            return {"message": self._message(text)}
        self.open[name] = (text, self._next("token"))
        self.frames.append(text)
        return {"name": name, "nextChunkToken": self.open[name][1]}

    def _message(self, text):
        name = self._next(f"{SPACE}/messages/")
        self.messages[name] = text
        return {"name": name, "text": text}

    async def create(self, _chat_id, body):
        assert body["thread"]["name"] == THREAD
        return SendResult(success=True, message_id=self._message(body["text"])["name"])

    async def edit(self, name, body):
        self.messages[name] = body["text"]
        return SendResult(success=True, message_id=name)


@pytest.fixture
def chat(adapter):
    chat = Chat()
    adapter._streams._request, adapter._create_message, adapter._patch_message = chat.stream, chat.create, chat.edit
    return chat


async def _reply(adapter, chat, *deltas, transport="auto", final=None):
    consumer = GatewayStreamConsumer(
        adapter, SPACE, StreamConsumerConfig(transport=transport, edit_interval=0.01, buffer_threshold=1, cursor="", chat_type="dm"),
        metadata={"thread_id": THREAD, "reply_to_message_id": ASK}, initial_reply_to_id=ASK)
    run = asyncio.create_task(consumer.run())
    for delta in deltas:
        consumer.on_delta(delta)
        await async_wait_until(lambda: chat.shows(delta), timeout=5)
    if final is None:
        return consumer, run
    consumer.finish(final)
    await run
    return consumer, run


@pytest.fixture(autouse=True)
def _no_pacing(monkeypatch):
    monkeypatch.setattr(native_stream, "_UPDATE_GAP_S", 0.0)
    monkeypatch.setattr(native_stream, "_SPACE_GAP_S", 0.0)


@pytest.mark.asyncio
async def test_a_long_reply_is_streamed_into_plain_consecutive_messages(adapter, chat):
    lines = [f"Line {i:04d} of the answer.\n" for i in range(400)]
    await _reply(adapter, chat, "Here is **bo", "ld**.\n", "".join(lines), final="Here is **bold**.\n" + "".join(lines))
    assert chat.open == {}
    assert "Here is *bold*." in "".join(chat.frames)
    assert "".join("".join(chat.messages.values()).split()) == "".join(("Here is *bold*.\n" + "".join(lines)).split())


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["create", "appendStreamMessageContent", "commit"])
@pytest.mark.parametrize("fault", [403, 500, "answer lost"])
async def test_a_refused_or_lost_call_still_delivers_the_reply_once(adapter, chat, op, fault):
    chat.fail[op] = fault
    await _reply(adapter, chat, "one ", "two ", "three", final="one two three")
    assert list(chat.messages.values()) == ["one two three"]
    # Only a stream whose name never arrived stays open; it shows no text and expires.
    assert [text for text, _token in chat.open.values()] == ([""] if (op, fault) == ("create", "answer lost") else [])


@pytest.mark.asyncio
async def test_a_part_whose_commit_answer_is_lost_is_not_posted_again(adapter, chat):
    chat.fail["commit"] = "answer lost"
    lines = [f"Line {i:04d} of the answer.\n" for i in range(250)]
    await _reply(adapter, chat, *("".join(lines[i:i + 50]) for i in range(0, 250, 50)), final="".join(lines))
    assert len(chat.messages) == 2
    assert "".join("".join(chat.messages.values()).split()) == "".join("".join(lines).split())


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["addon", "native"])
async def test_stop_click_is_a_typed_stop_from_whoever_clicked(adapter, chat, fmt):
    adapter.handle_message = AsyncMock()
    envelope = _make_chat_envelope(msg_name=ASK, thread_name=THREAD, sender_email=ANA["email"])
    await adapter.dispatch_http_event(envelope)
    asked = adapter.handle_message.await_args.args[0]
    adapter._streams.note_asker(asked)
    _consumer, run = await _reply(adapter, chat, "partial ", "text")
    [stream] = chat.open

    for user in (EVE, ANA, ANA):
        payload = {"systemCommandMetadata": {"cancelStream": {"streamMessage": stream}}, "space": {"name": SPACE}}
        await adapter.dispatch_http_event({"chat": {"user": user, "systemCommandPayload": payload}} if fmt == "addon"
                                          else {"type": "SYSTEM_COMMAND", "user": user, **payload})
    clicks = [call.args[0] for call in adapter.handle_message.await_args_list[1:]]
    assert [(e.text, e.source.user_id) for e in clicks] == [("/stop", "eve@example.com"), ("/stop", "ana@example.com")]
    assert {e.source.thread_id for e in clicks} == {asked.source.thread_id}

    run.cancel()  # what the gateway does to a stopped turn
    await asyncio.gather(run, return_exceptions=True)
    assert (list(chat.messages.values()), chat.open) == (["partial text"], {})


@pytest.mark.asyncio
async def test_a_shutdown_finishes_the_open_stream(adapter, chat):
    _consumer, run = await _reply(adapter, chat, "half an ", "answer")
    await adapter.disconnect()
    assert (list(chat.messages.values()), chat.open) == (["half an answer"], {})
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_stop_click_during_the_commit_keeps_the_reply(adapter, chat):
    stream = chat.stream

    async def clicked_meanwhile(method, path, body=None, **query):
        if path.endswith(":commit"):
            await adapter._on_stop_click(path.removesuffix(":commit"), ANA)
        return await stream(method, path, body, **query)
    adapter._streams._request = clicked_meanwhile
    await _reply(adapter, chat, "the ", "answer", final="the answer")
    assert (list(chat.messages.values()), chat.open) == (["the answer"], {})


@pytest.mark.asyncio
async def test_stop_keeps_text_the_consumer_has_not_booked_yet(adapter, chat):
    _consumer, run = await _reply(adapter, chat, "partial ", "text")
    await adapter.abandon_open_draft(SPACE, "partial", {"thread_id": THREAD, "reply_to_message_id": ASK})
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    assert (list(chat.messages.values()), chat.open) == (["partial text"], {})


@pytest.mark.asyncio
async def test_a_stream_chat_already_closed_still_gets_its_missing_end(adapter, chat):
    consumer, run = await _reply(adapter, chat, "partial ", "text")
    [(name, (shown, _token))] = chat.open.items()
    del chat.open[name]
    chat._message(shown)  # Chat finalized it early; nothing told Hermes
    consumer.finish("partial text and the end")
    await run
    assert "".join("".join(chat.messages.values()).split()) == "partialtextandtheend"
