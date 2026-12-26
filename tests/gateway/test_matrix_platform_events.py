"""Matrix reactions and edits fire the ``gateway_platform_event`` observer hook.

Envelope shape follows the documented v1 contracts (``platform``, ``event_type``,
``payload``); the adapter passes a build_source() session source so the gateway can run
its normal authorization before plugins are invoked.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

from gateway.config import PlatformConfig
from plugins.platforms.matrix.adapter import MatrixAdapter


def _adapter() -> MatrixAdapter:
    a = MatrixAdapter(PlatformConfig(
        enabled=True, token="syt_test_token",
        extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))
    a._resolve_room_identity = AsyncMock(return_value=SimpleNamespace(
        display_name="Test Room", room_topic=None, server_name="example.org",
        joined_member_count=2))
    a._is_dm_room = AsyncMock(return_value=False)
    a._get_display_name = AsyncMock(return_value="Alice")
    a._startup_ts = 0.0
    return a


def _subscribed(monkeypatch, subscribed: bool = True):
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook",
                        lambda name: subscribed and name == "gateway_platform_event")


def _capture():
    seen = []

    async def handler(event, source):
        seen.append((event, source))

    return seen, handler


def test_emit_builds_envelope_and_source(monkeypatch):
    _subscribed(monkeypatch)
    seen, handler = _capture()
    adapter = _adapter()
    adapter._platform_event_handler = handler
    payload = {"emojis": ["\U0001f44d"], "custom_emoji_ids": [], "chat_id": "!r:example.org",
               "message_id": "$m1", "thread_id": None}
    asyncio.run(adapter._emit_matrix_platform_event(
        "reaction", payload, room_id="!r:example.org", sender="@alice:example.org", message_id="$m1"))

    assert len(seen) == 1
    event, source = seen[0]
    assert event == {"platform": "matrix", "event_type": "reaction", "payload": payload}
    assert source.chat_id == "!r:example.org"
    assert source.user_id == "@alice:example.org"
    assert getattr(source.platform, "value", source.platform) == "matrix"


def test_unsubscribed_hook_does_not_fire(monkeypatch):
    _subscribed(monkeypatch, subscribed=False)
    seen, handler = _capture()
    adapter = _adapter()
    adapter._platform_event_handler = handler
    asyncio.run(adapter._emit_matrix_platform_event(
        "reaction", {"emojis": ["x"], "chat_id": "!r:example.org", "message_id": "$m1", "thread_id": None},
        room_id="!r:example.org", sender="@alice:example.org", message_id="$m1"))
    assert seen == []


def test_missing_handler_or_source_failure_is_silent(monkeypatch):
    _subscribed(monkeypatch)
    adapter = _adapter()
    asyncio.run(adapter._emit_matrix_platform_event(
        "reaction", {"emojis": ["x"], "chat_id": "!r:example.org", "message_id": "$m1", "thread_id": None},
        room_id="!r:example.org", sender="@alice:example.org", message_id="$m1"))  # no handler -> no raise

    seen, handler = _capture()
    adapter._platform_event_handler = handler
    adapter._resolve_room_identity = AsyncMock(side_effect=RuntimeError("room gone"))
    asyncio.run(adapter._emit_matrix_platform_event(
        "reaction", {"emojis": ["x"], "chat_id": "!r:example.org", "message_id": "$m1", "thread_id": None},
        room_id="!r:example.org", sender="@alice:example.org", message_id="$m1"))
    assert seen == []


def test_on_reaction_fires_reaction_event(monkeypatch):
    _subscribed(monkeypatch)
    seen, handler = _capture()
    adapter = _adapter()
    adapter._platform_event_handler = handler
    event = SimpleNamespace(
        sender="@alice:example.org", event_id="$r1", room_id="!r:example.org",
        content={"m.relates_to": {"rel_type": "m.annotation", "event_id": "$m1", "key": "\U0001f44d"}})
    asyncio.run(adapter._on_reaction(event))

    assert len(seen) == 1
    ev, _ = seen[0]
    assert ev["event_type"] == "reaction"
    assert ev["payload"] == {"emojis": ["\U0001f44d"], "custom_emoji_ids": [], "chat_id": "!r:example.org",
                             "message_id": "$m1", "thread_id": None}


def test_message_edited_envelope_uses_new_content(monkeypatch):
    _subscribed(monkeypatch)
    seen, handler = _capture()
    adapter = _adapter()
    adapter._platform_event_handler = handler
    ts = 1766600000.0
    asyncio.run(adapter._emit_message_edited(
        "!r:example.org", "@alice:example.org", ts,
        {"msgtype": "m.text", "body": "* hi there",
         "m.new_content": {"msgtype": "m.text", "body": "hi there"},
         "m.relates_to": {"rel_type": "m.replace", "event_id": "$orig"}},
        {"rel_type": "m.replace", "event_id": "$orig"}))

    assert len(seen) == 1
    ev, source = seen[0]
    assert ev["event_type"] == "message_edited"
    assert ev["payload"]["chat_id"] == "!r:example.org"
    assert ev["payload"]["message_id"] == "$orig"
    assert ev["payload"]["thread_id"] is None
    assert ev["payload"]["text"] == "hi there"
    assert ev["payload"]["edited_at"].startswith("2025-12-24T") or ev["payload"]["edited_at"].startswith("2025-12-25T")
    assert source.user_id == "@alice:example.org"


def test_message_edited_falls_back_to_source_body(monkeypatch):
    _subscribed(monkeypatch)
    seen, handler = _capture()
    adapter = _adapter()
    adapter._platform_event_handler = handler
    asyncio.run(adapter._emit_message_edited(
        "!r:example.org", "@alice:example.org", 1766600000.0,
        {"msgtype": "m.text", "body": "fallback body",
         "m.new_content": {"msgtype": "m.text"},
         "m.relates_to": {"rel_type": "m.replace", "event_id": "$orig"}},
        {"rel_type": "m.replace", "event_id": "$orig"}))

    assert len(seen) == 1
    assert seen[0][0]["payload"]["text"] == "fallback body"


def test_on_room_message_routes_replace_without_starting_a_turn(monkeypatch):
    _subscribed(monkeypatch)
    seen, handler = _capture()
    adapter = _adapter()
    adapter._platform_event_handler = handler
    adapter._is_allowed_matrix_room_event = AsyncMock(return_value=True)
    turns = []
    adapter.set_message_handler(lambda event: turns.append(event) or asyncio.sleep(0))
    event = SimpleNamespace(
        room_id="!r:example.org", sender="@alice:example.org", event_id="$e1",
        timestamp=int(time.time() * 1000),
        content={"msgtype": "m.text", "body": "* hi there",
                 "m.new_content": {"msgtype": "m.text", "body": "hi there"},
                 "m.relates_to": {"rel_type": "m.replace", "event_id": "$orig"}})
    asyncio.run(adapter._on_room_message(event))

    assert len(seen) == 1
    assert seen[0][0]["event_type"] == "message_edited"
    assert seen[0][0]["payload"]["message_id"] == "$orig"
    assert turns == []
