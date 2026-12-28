"""Tests for Matrix MessageEvent metadata (sender, reply context).

The matrix adapter builds MessageEvent from inbound room events. Other adapters
(Signal, Slack, Telegram, Discord, Mattermost, IRC) populate the sender /
reply_to_* fields on MessageEvent so the gateway can:
  - prepend "[Name] message" to user prompt text in shared-multi-user sessions
  - render "[Replying to: ...]" with the replied-to author's name
  - render "[Replying to your previous message: ...]" when the reply target
    is the bot itself

Matrix historically dropped these fields, leaving the LLM unable to tell
who said what in a shared room. Agents saw only bare text strings, so a
self-emitted phantom interruption (e.g. "[This response was interrupted by
a user correction.]") looked identical to a real user message and triggered
endless reply loops.

These tests assert the invariant: every inbound Matrix text/media message
that the adapter dispatches via handle_message() must carry the sender's
MXID and display name on the MessageEvent (not buried in `source`), and
reply-targeted messages must carry the replied-to message's text and author.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import time

import pytest

from tests.waiting import async_wait_until


def _make_adapter(require_mention=False, auto_thread=False, monkeypatch=None):
    """Create a MatrixAdapter with mocked config and bypassed display-name lookup."""
    # MATRIX_REQUIRE_MENTION and MATRIX_AUTO_THREAD are read once at __init__,
    # so they must be set in the environment before constructing the adapter.
    if monkeypatch is not None:
        monkeypatch.setenv("MATRIX_REQUIRE_MENTION", "true" if require_mention else "false")
        monkeypatch.setenv("MATRIX_AUTO_THREAD", "true" if auto_thread else "false")
    else:
        import os
        os.environ["MATRIX_REQUIRE_MENTION"] = "true" if require_mention else "false"
        os.environ["MATRIX_AUTO_THREAD"] = "true" if auto_thread else "false"

    from plugins.platforms.matrix.adapter import MatrixAdapter

    from gateway.config import PlatformConfig

    config = PlatformConfig(
        enabled=True,
        token="syt_test_token",
        extra={
            "homeserver": "https://matrix.example.org",
            "user_id": "@hermes:example.org",
        },
    )
    adapter = MatrixAdapter(config)
    adapter._text_batch_delay_seconds = 0
    adapter.handle_message = AsyncMock()
    # Bypass mautrix state_store lookup — fall back to localpart.
    adapter._client = None
    # Stub the DM/identity lookup chain so we don't need a real mautrix
    # client. _is_allowed_matrix_room_event -> _is_dm_room ->
    # _resolve_room_identity, and _resolve_message_context ->
    # _resolve_room_identity (used to fetch chat_type).
    identity = SimpleNamespace(
        display_name="Test Room",
        room_topic=None,
        server_name="example.org",
        chat_type="dm",  # DM shortcut so we bypass MATRIX_ALLOWED_ROOMS
    )
    adapter._resolve_room_identity = AsyncMock(return_value=identity)
    return adapter


def _make_event(
    body,
    sender="@alice:example.org",
    event_id="$evt1",
    room_id="!room1:example.org",
    thread_id=None,
    in_reply_to_event_id=None,
):
    """Build a fake Matrix room message event with optional reply context."""
    content = {"body": body, "msgtype": "m.text"}

    relates_to = {}
    if thread_id:
        relates_to["rel_type"] = "m.thread"
        relates_to["event_id"] = thread_id
    if in_reply_to_event_id:
        relates_to["m.in_reply_to"] = {"event_id": in_reply_to_event_id}
    if relates_to:
        content["m.relates_to"] = relates_to

    return SimpleNamespace(
        sender=sender,
        event_id=event_id,
        room_id=room_id,
        # Use *recent* timestamp so we don't fall into the startup-grace
        # filter (which drops events older than `_startup_ts - 5s`). The
        # production adapter ignores real events that pre-date gateway
        # start; tests must use "now-ish" timestamps.
        timestamp=int(time.time() * 1000),
        content=content,
    )


# ---------------------------------------------------------------------------
# Sender metadata on MessageEvent
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_text_message_carries_sender_mxid(monkeypatch):
    """The MXID of the message author must reach MessageEvent, not just source.

    Without this, downstream consumers cannot tell who said what.
    """
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    event = _make_event("hello world", sender="@alice:example.org")
    await adapter._on_room_message(event)

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.user_id == "@alice:example.org"
    # Display name fallback to localpart when no state_store is available.
    assert msg.user_name == "alice"


# ---------------------------------------------------------------------------
# Reply context on MessageEvent
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_carries_target_text_and_author(monkeypatch):
    """Reply messages must carry the replied-to message's text + author MXID/name.

    Other adapters (Signal, Slack, Telegram) already populate these fields.
    Matrix historically did not, so "[Replying to: ...]" rendered only the
    quoted text without any indicator of *who* the user was replying to.
    """
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    # Reply body in Matrix is: "> <@user:server> quoted body\n\nactual reply"
    reply_body = "> <@carol:example.org> original question\n\nbecause reasons"
    event = _make_event(
        reply_body,
        sender="@dave:example.org",
        in_reply_to_event_id="$target1",
    )
    await adapter._on_room_message(event)

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]

    # The reply target pointer must reach MessageEvent.
    assert msg.reply_to_message_id == "$target1"
    # The replied-to message's body must reach MessageEvent (stripped of
    # the "> " quote prefix). Used by gateway/run.py:16015 to render
    # [Replying to: "..."] in the LLM prompt.
    assert msg.reply_to_text is not None
    assert "original question" in msg.reply_to_text
    # The replied-to author's MXID must reach MessageEvent. Used to detect
    # "Replying to your previous message" vs "Replying to another user's message".
    assert msg.reply_to_author_id == "@carol:example.org"
    assert msg.reply_to_author_name == "carol"


def _fetched_event(**source):
    """What mautrix hands back for a fetched or decrypted event: a typed object over the wire JSON."""
    return SimpleNamespace(serialize=lambda: {"type": "m.room.message", **source})


@pytest.mark.asyncio
async def test_modern_reply_fetches_target_text_and_author(monkeypatch):
    """Modern replies without a plaintext quote recover context from the related event."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10
    adapter._client = SimpleNamespace(
        get_event=AsyncMock(return_value=_fetched_event(
            sender="@carol:example.org",
            content={"body": "original question", "msgtype": "m.text"},
        )),
    )

    event = _make_event("because reasons", in_reply_to_event_id="$target1")
    await adapter._on_room_message(event)

    adapter._client.get_event.assert_awaited_once_with("!room1:example.org", "$target1")
    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "because reasons"
    assert msg.reply_to_message_id == "$target1"
    assert msg.reply_to_text == "original question"
    assert msg.reply_to_author_id == "@carol:example.org"
    assert msg.reply_to_author_name == "carol"


@pytest.mark.asyncio
async def test_modern_reply_fetch_failure_keeps_current_message(monkeypatch):
    """A failed related-event lookup must fail open without dropping the reply text."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10
    adapter._client = SimpleNamespace(get_event=AsyncMock(side_effect=RuntimeError("homeserver unavailable")))

    event = _make_event("because reasons", in_reply_to_event_id="$target1")
    await adapter._on_room_message(event)

    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "because reasons"
    assert msg.reply_to_message_id == "$target1"
    assert msg.reply_to_text is None
    assert msg.reply_to_author_id is None
    assert msg.reply_to_author_name is None


@pytest.mark.asyncio
async def test_non_reply_message_has_no_reply_context(monkeypatch):
    """A non-reply message must not spuriously set reply_to_* fields."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    event = _make_event("plain message, no reply")
    await adapter._on_room_message(event)

    msg = adapter.handle_message.await_args.args[0]
    assert msg.reply_to_message_id is None
    assert msg.reply_to_text is None
    assert msg.reply_to_author_id is None
    assert msg.reply_to_author_name is None


# ---------------------------------------------------------------------------
# Media message sender + reply context (sibling gap fix)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_media_message_carries_sender_and_reply_context(monkeypatch):
    """Media messages must carry sender + reply context, same as text messages.

    A user replying to a photo in Matrix produces a media event with the
    same inline ``> <@user:server> ...`` reply fallback. The media handler
    must parse it and populate reply_to_* fields, not just the text handler.
    """
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    # Simulate a reply to a media message — the body carries the reply
    # fallback prefix. We don't need a real mxc:// URL since the adapter
    # validates URL format and rejects non-MXC; use a valid mxc:// URL.
    reply_body = "> <@erin:example.org> nice photo\n\n"
    event = SimpleNamespace(
        sender="@frank:example.org",
        event_id="$media_evt1",
        room_id="!room1:example.org",
        timestamp=int(time.time() * 1000),
        content={
            "body": reply_body,
            "msgtype": "m.image",
            "url": "mxc://example.org/abc123",
            "info": {"mimetype": "image/png", "size": 1024},
            "m.relates_to": {"m.in_reply_to": {"event_id": "$target_media1"}},
        },
    )
    await adapter._on_room_message(event)

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]

    # Sender metadata must be present on media messages too.
    assert msg.user_id == "@frank:example.org"
    assert msg.user_name == "frank"
    # Reply context must be parsed from the fallback.
    assert msg.reply_to_message_id == "$target_media1"
    assert msg.reply_to_text is not None
    assert "nice photo" in msg.reply_to_text
    assert msg.reply_to_author_id == "@erin:example.org"
    assert msg.reply_to_author_name == "erin"


# ---------------------------------------------------------------------------
# Reply fallback vs. the mention strip (#111233): under the default
# MATRIX_REQUIRE_MENTION=true a reply to the bot is a mention *because of* the
# ``> <@bot:srv> ...`` pill, so the strip runs on exactly the messages that carry
# a pill — and must not rewrite it before _extract_reply_context parses it.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reply_to_bot_under_require_mention_keeps_reply_author(monkeypatch):
    """The pill is the only mention: the strip used to turn ``> <@bot>`` into ``> <>``
    before the fallback parse, losing reply_to_author_id and mangling reply_to_text."""
    adapter = _make_adapter(require_mention=True, monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    body = "> <@hermes:example.org> did you check the logs?\n\nhello there"
    event = _make_event(body, in_reply_to_event_id="$bot_msg", event_id="$evt_reply_bot")
    await adapter._on_room_message(event)

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.reply_to_message_id == "$bot_msg"
    assert msg.reply_to_author_id == "@hermes:example.org"
    assert msg.reply_to_author_name == "hermes"
    assert msg.reply_to_text == "did you check the logs?"
    assert msg.text == "hello there"


@pytest.mark.asyncio
async def test_reply_with_explicit_mention_still_strips_it_from_reply_text(monkeypatch):
    """Only the quote block is exempt: a typed @bot in the reply text is still stripped."""
    adapter = _make_adapter(require_mention=True, monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    body = "> <@carol:example.org> original question\n\n@hermes:example.org because reasons"
    event = _make_event(body, in_reply_to_event_id="$carol_msg", event_id="$evt_reply_carol")
    await adapter._on_room_message(event)

    msg = adapter.handle_message.await_args.args[0]
    assert msg.reply_to_author_id == "@carol:example.org"
    assert msg.reply_to_text == "original question"
    assert msg.text == "because reasons"


@pytest.mark.asyncio
async def test_plain_blockquote_without_reply_is_stripped_whole(monkeypatch):
    """The quote exemption keys on m.in_reply_to, not on a leading ``> ``: a hand-typed
    blockquote mentioning the bot in a non-reply message must not reach the agent raw."""
    adapter = _make_adapter(require_mention=True, monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10

    event = _make_event("> @hermes:example.org please summarise\n\nthanks", event_id="$evt_quote")
    await adapter._on_room_message(event)

    msg = adapter.handle_message.await_args.args[0]
    assert msg.reply_to_message_id is None
    assert "@hermes:example.org" not in msg.text
    assert "thanks" in msg.text


@pytest.mark.asyncio
@pytest.mark.parametrize("msgtype", ["m.text", "m.image"])
async def test_encrypted_reply_target_uses_client_crypto(monkeypatch, msgtype):
    adapter = _make_adapter(monkeypatch=monkeypatch)
    encrypted = _fetched_event(
        type="m.room.encrypted", sender="@untrusted:example.org",
        content={"body": "not plaintext", "ciphertext": "encrypted"},
    )
    plaintext = _fetched_event(
        sender="@carol:example.org", content={"body": "decrypted question", "msgtype": "m.text"})
    decrypt = AsyncMock(return_value=plaintext)
    adapter._client = SimpleNamespace(
        get_event=AsyncMock(return_value=encrypted),
        crypto=SimpleNamespace(decrypt_megolm_event=decrypt),
    )
    event = _make_event("because reasons", in_reply_to_event_id="$encrypted")
    event.content["msgtype"] = msgtype
    await adapter._on_room_message(event)

    decrypt.assert_awaited_once_with(encrypted)
    adapter._client.get_event.assert_awaited_once_with("!room1:example.org", "$encrypted")
    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "because reasons"
    assert msg.reply_to_message_id == "$encrypted"
    assert msg.reply_to_text == "decrypted question"
    assert msg.reply_to_author_id == "@carol:example.org"
    assert msg.reply_to_author_name == "carol"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no_crypto", "missing_keys", "decrypt_error"])
async def test_encrypted_reply_failure_preserves_delivery(monkeypatch, failure):
    adapter = _make_adapter(monkeypatch=monkeypatch)
    encrypted = _fetched_event(
        type="m.room.encrypted", sender="@carol:example.org",
        content={"body": "must not use encrypted envelope body"},
    )
    decrypt = AsyncMock(side_effect=(
        KeyError("missing session keys") if failure == "missing_keys" else RuntimeError("decryption failed")))
    adapter._client = SimpleNamespace(
        get_event=AsyncMock(return_value=encrypted),
        crypto=None if failure == "no_crypto" else SimpleNamespace(decrypt_megolm_event=decrypt),
    )
    await adapter._on_room_message(_make_event("keep this reply", in_reply_to_event_id="$encrypted"))

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "keep this reply"
    assert msg.reply_to_message_id == "$encrypted"
    assert (msg.reply_to_text, msg.reply_to_author_id, msg.reply_to_author_name) == (None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["fetch", "decrypt"])
@pytest.mark.parametrize("msgtype", ["m.text", "m.image"])
async def test_reply_lookup_timeout_preserves_delivery(monkeypatch, stage, msgtype):
    adapter = _make_adapter(monkeypatch=monkeypatch)
    cancelled = asyncio.Event()

    async def stall(*args):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    encrypted = _fetched_event(type="m.room.encrypted", content={})
    adapter._client = SimpleNamespace(
        get_event=AsyncMock(side_effect=stall) if stage == "fetch" else AsyncMock(return_value=encrypted),
        crypto=SimpleNamespace(decrypt_megolm_event=AsyncMock(side_effect=stall)),
    )
    real_timeout = asyncio.timeout
    budgets = []

    def expire_budget(seconds):
        budgets.append(seconds)
        return real_timeout(0)

    monkeypatch.setattr("plugins.platforms.matrix.adapter.asyncio.timeout", expire_budget)
    event = _make_event("keep this reply", in_reply_to_event_id="$slow")
    event.content["msgtype"] = msgtype
    await adapter._on_room_message(event)

    assert budgets == [3]
    assert cancelled.is_set()
    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "keep this reply"
    assert msg.reply_to_message_id == "$slow"
    assert (msg.reply_to_text, msg.reply_to_author_id, msg.reply_to_author_name) == (None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("falling_back", [True, False, None])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("msgtype", ["m.text", "m.image"])
async def test_thread_fallback_is_not_reply_context(monkeypatch, falling_back, legacy, msgtype):
    adapter = _make_adapter(require_mention=legacy, monkeypatch=monkeypatch)
    adapter._client = SimpleNamespace(get_event=AsyncMock(return_value=_fetched_event(
        sender="@carol:example.org", content={"body": "original question"})))
    body = "> <@hermes:example.org> original question\n\nbecause reasons" if legacy else "because reasons"
    event = _make_event(body, thread_id="$thread", in_reply_to_event_id="$target")
    event.content["msgtype"] = msgtype
    if falling_back is not None:
        event.content["m.relates_to"]["is_falling_back"] = falling_back
    await adapter._on_room_message(event)

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.source.thread_id == "$thread"
    assert msg.text == "because reasons"
    if falling_back is True:
        assert (msg.reply_to_message_id, msg.reply_to_text,
                msg.reply_to_author_id, msg.reply_to_author_name) == (None, None, None, None)
        adapter._client.get_event.assert_not_awaited()
    else:
        assert msg.reply_to_message_id == "$target"
        assert msg.reply_to_text == "original question"
        assert msg.reply_to_author_id == ("@hermes:example.org" if legacy else "@carol:example.org")
        assert msg.reply_to_author_name == ("hermes" if legacy else "carol")


@pytest.mark.asyncio
@pytest.mark.parametrize("require_mention", [False, True])
async def test_thread_fallback_quote_preserves_bang_command(monkeypatch, require_mention):
    from gateway.platforms.base import MessageType

    adapter = _make_adapter(require_mention=require_mention, monkeypatch=monkeypatch)
    adapter._client = SimpleNamespace(get_event=AsyncMock())
    event = _make_event(
        "> <@hermes:example.org> original question\n\n!model",
        thread_id="$thread", in_reply_to_event_id="$target",
    )
    event.content["m.relates_to"]["is_falling_back"] = True

    await adapter._on_room_message(event)

    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "/model"
    assert msg.message_type == MessageType.COMMAND
    assert msg.source.thread_id == "$thread"
    assert (msg.reply_to_message_id, msg.reply_to_text,
            msg.reply_to_author_id, msg.reply_to_author_name) == (None, None, None, None)
    adapter._client.get_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_inline_quote_keeps_every_paragraph(monkeypatch):
    """Clients write a blank line inside the quoted message as a bare ``>``."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._client = SimpleNamespace(get_event=AsyncMock())
    await adapter._on_room_message(_make_event(
        "> <@carol:example.org> first paragraph\n>\n> second paragraph\n\nbecause reasons", in_reply_to_event_id="$t"))

    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == "because reasons"
    assert msg.reply_to_text == "first paragraph\n\nsecond paragraph"
    adapter._client.get_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_fetched_quote_is_the_text_people_see(monkeypatch):
    """A streamed answer is quoted at full length (its latest edit), and a quoted reply without the
    message it was itself answering."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    streamed = _fetched_event(
        sender="@hermes:example.org", content={"body": "The ans", "msgtype": "m.text"},
        unsigned={"m.relations": {"m.replace": {
            "type": "m.room.message", "sender": "@hermes:example.org",
            "content": {"body": "* The answer is 42", "m.new_content": {"body": "The answer is 42"}}}}})
    old_reply = _fetched_event(sender="@carol:example.org", content={
        "body": "> <@bob:example.org> older\n\nmy real point", "m.relates_to": {"m.in_reply_to": {"event_id": "$o"}}})
    adapter._client = SimpleNamespace(get_event=AsyncMock(side_effect=[streamed, old_reply]))
    for event_id in ("$a", "$b"):
        await adapter._on_room_message(_make_event("why?", event_id=event_id, in_reply_to_event_id="$t"))

    quotes = [call.args[0].reply_to_text for call in adapter.handle_message.await_args_list]
    assert quotes == ["The answer is 42", "my real point"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_msgtype", ["m.text", "m.image"])
async def test_messages_of_one_sync_keep_their_order_and_quotes(monkeypatch, first_msgtype):
    """The handlers of one sync run concurrently: a lookup must not let the room's next message pass."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._text_batch_delay_seconds = 0.1

    async def slow_get_event(room_id, event_id):
        for _ in range(20):  # every other handler of the sync gets its turn meanwhile
            await asyncio.sleep(0)
        return _fetched_event(sender="@carol:example.org", content={"body": f"text of {event_id}"})

    adapter._client = SimpleNamespace(get_event=slow_get_event)
    events = [
        _make_event("one", event_id="$1", in_reply_to_event_id="$a"),
        _make_event("two", event_id="$2"),
        _make_event("three", event_id="$3", in_reply_to_event_id="$b"),
        _make_event("elsewhere", event_id="$4"),
    ]
    events[0].content["msgtype"] = first_msgtype
    events[3].room_id = "!other:example.org"
    await asyncio.gather(*(adapter._on_room_message(event) for event in events))
    expected = 3 if first_msgtype == "m.text" else 4
    await async_wait_until(lambda: adapter.handle_message.await_count >= expected, timeout=5)

    sent = [call.args[0] for call in adapter.handle_message.await_args_list]
    room = [(m.text, m.reply_to_text) for m in sent if m.source.chat_id != "!other:example.org"]
    head = [("one\ntwo", "text of $a")] if first_msgtype == "m.text" else [("one", "text of $a"), ("two", None)]
    assert room == [*head, ("three", "text of $b")]
    assert len(sent) == len(room) + 1
    assert not adapter._quote_lookups


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", [None, "$thread"])
async def test_own_leading_blockquote_stays_in_the_message(monkeypatch, thread_id):
    """Only ``> <@sender>`` marks a reply fallback; a pasted excerpt is what the user wrote."""
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._client = SimpleNamespace(get_event=AsyncMock(return_value=_fetched_event(
        sender="@carol:example.org", content={"body": "> cited line\n\nmy answer", "m.relates_to": {
            "m.in_reply_to": {"event_id": "$older"}}})))
    body = "> deployment failed\n\nis this right?"
    event = _make_event(body, thread_id=thread_id, in_reply_to_event_id="$target")
    if thread_id:
        event.content["m.relates_to"]["is_falling_back"] = True
    await adapter._on_room_message(event)

    msg = adapter.handle_message.await_args.args[0]
    assert msg.text == body
    assert msg.reply_to_text == (None if thread_id else "> cited line\n\nmy answer")
