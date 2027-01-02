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

from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncio
import time

import pytest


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


def _gallery(monkeypatch, items, allowed=True):
    adapter = _make_adapter(monkeypatch=monkeypatch)
    adapter._startup_ts = time.time() - 10
    adapter.set_authorization_check(lambda *args, **kwargs: allowed)
    adapter.send = AsyncMock()
    event = _make_event("Compare", thread_id="$root", in_reply_to_event_id="$selected")
    event.content.update(msgtype="dm.filament.gallery", itemtypes=items)
    download = AsyncMock(return_value=b"data")
    monkeypatch.setattr("plugins.platforms.matrix.adapter.download_mxc_capped", download)
    monkeypatch.setattr("gateway.platforms.base.cache_image_from_bytes_async",
                        AsyncMock(side_effect=lambda data, ext: data.decode() + ext))
    return adapter, event, download


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk", [False, True])
async def test_gallery_one_ordered_turn(monkeypatch, sdk):
    items = [{"itemtype": "m.image", "url": f"mxc://example.org/{i}", "body": f"{i}.png",
              "info": {"mimetype": "image/png"}} for i in range(6)]
    items[2].update(body="A landscape", info={"mimetype": "image/jpeg"})
    adapter, event, download = _gallery(monkeypatch, items)
    if sdk:
        types = pytest.importorskip("mautrix.types")
        event.content = types.MessageEvent.deserialize_content(event.content)
    download.side_effect = [str(i).encode() for i in range(6)]
    await adapter._on_room_message(event)
    adapter.handle_message.assert_awaited_once()
    msg = adapter.handle_message.await_args.args[0]
    assert msg.message_type.value == "photo"
    assert msg.source.thread_id == "$root"
    assert msg.reply_to_message_id == "$selected"
    assert msg.message_id == event.event_id
    assert msg.media_urls == ["0.png", "1.png", "2.jpg", "3.png", "4.png", "5.png"]
    assert msg.media_types == [item["info"]["mimetype"] for item in items]
    assert msg.text == "Compare\nImage 3: A landscape"
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["sender", "route", "owner", "mention"])
async def test_rejected_gallery_has_no_media_side_effects(monkeypatch, denial):
    items = [{"itemtype": "m.image", "url": "mxc://example.org/image"}]
    adapter, event, download = _gallery(monkeypatch, items, allowed=denial != "sender")
    if denial == "route":
        def reject(source):
            source.profile_route_rejected = True

        adapter._canonicalize = reject
    if denial == "owner":
        adapter._canonicalize = lambda source: SimpleNamespace(adapter=object)
    if denial == "mention":
        adapter._resolve_message_context = AsyncMock(return_value=None)
    await adapter._on_room_message(event)
    download.assert_not_awaited()
    adapter.send.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_parked_gallery_refuses_before_download(monkeypatch):
    from gateway.parked_route_refusal import PARKED_ROUTE_NOTICE

    adapter, event, download = _gallery(monkeypatch, [{"itemtype": "m.image", "url": "mxc://example.org/a"}])
    adapter.gateway_runner = SimpleNamespace(
        session_runtime_descriptor={"parked_profiles": {"away": {}}},
        _profile_name_for_source=lambda *args, **kwargs: "away",
        _thread_metadata_for_source=lambda source: {"thread_id": source.thread_id},
    )

    def reject(source):
        source.profile_route_rejected = True
        source._rejected_route_profile = "away"

    adapter._canonicalize = reject
    await adapter._on_room_message(event)
    await asyncio.gather(*adapter._background_tasks)
    adapter.send.assert_awaited_once()
    assert adapter.send.await_args.args == (event.room_id, PARKED_ROUTE_NOTICE)
    download.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_encrypted_gallery_charges_bad_hash_without_plaintext_fallback(monkeypatch):
    from plugins.platforms.matrix import crypto_backend

    crypto_backend.select_backend()
    crypto = pytest.importorskip("mautrix.crypto.attachments")
    encrypted, descriptor = crypto.encrypt_attachment(b"good")
    file = dict(descriptor.serialize(), url="mxc://example.org/original")
    item = {"itemtype": "m.image", "file": file, "url": "mxc://example.org/plain",
            "info": {"thumbnail_url": "mxc://example.org/thumb", "mimetype": "image/png"}}
    items = [dict(item, file=None), item, dict(item, body="Caption"), item]
    adapter, event, download = _gallery(monkeypatch, items)
    adapter._max_media_bytes = 8
    download.side_effect = [b"oops", encrypted]
    await adapter._on_room_message(event)
    assert [call.args[1:] for call in download.await_args_list] == [(file["url"], 8), (file["url"], 4)]
    msg = adapter.handle_message.await_args.args[0]
    assert msg.media_urls == ["good.png"]
    assert "Image 1: Caption" in msg.text
    assert "1/4" in adapter.send.await_args.args[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("items", [None, [], [None, {"itemtype": "m.video"}]])
async def test_unusable_gallery_gives_one_notice_without_turn(monkeypatch, items):
    adapter, event, download = _gallery(monkeypatch, items)
    await adapter._on_room_message(event)
    adapter.send.assert_awaited_once()
    assert "resend" in adapter.send.await_args.args[1]
    download.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_gallery_count_limit(monkeypatch):
    item = {"itemtype": "m.image", "url": "mxc://example.org/image", "info": {"size": 0}}
    adapter, event, download = _gallery(monkeypatch, [item] * 11)
    await adapter._on_room_message(event)
    assert download.await_count == 10
    assert "10/11" in adapter.send.await_args.args[1]
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_gallery_failed_read_stops_fetching(monkeypatch):
    item = {"itemtype": "m.image", "url": "mxc://example.org/image"}
    adapter, event, download = _gallery(monkeypatch, [item] * 3)
    download.side_effect = [b"ok", OSError("private URL")]
    await adapter._on_room_message(event)
    assert download.await_count == 2
    assert "1/3" in adapter.send.await_args.args[1]
    assert "private URL" not in adapter.send.await_args.args[1]
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [True, False])
async def test_gallery_timeout_and_cancellation(monkeypatch, timeout):
    adapter, event, download = _gallery(monkeypatch, [{"itemtype": "m.image", "url": "mxc://example.org/a"}])
    adapter._canonicalize = lambda source: SimpleNamespace(adapter=lambda: adapter)
    if timeout:
        monkeypatch.setattr("plugins.platforms.matrix.adapter._GALLERY_TIMEOUT_SECONDS", 0)

        async def stalled(*args):
            await asyncio.Event().wait()

        download.side_effect = stalled
        await asyncio.wait_for(adapter._on_room_message(event), 2)
        adapter.send.assert_awaited_once()
    else:
        download.side_effect = asyncio.CancelledError
        with pytest.raises(asyncio.CancelledError):
            await adapter._on_room_message(event)
        adapter.send.assert_not_awaited()
    adapter.handle_message.assert_not_awaited()
