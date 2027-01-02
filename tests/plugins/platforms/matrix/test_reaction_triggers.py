"""Unclaimed Matrix reactions route to the agent behind ``matrix.reaction_triggers``.

A reaction becomes a ``reaction:added:<emoji>`` turn in the reacted-to message's session, with the
reacted-to message (text excerpt or media name) as reply context. Prompt reactions keep priority;
the bot's own, unauthorized, duplicate and replayed reactions never start a turn; off by default.
"""

import os
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import ProcessingOutcome
from gateway.session import build_session_key
from plugins.platforms.matrix.reaction_triggers import parse_reaction_triggers

ROOM = "!room:example.org"
BOT = "@bot:example.org"
OWNER = "@owner:example.org"
STRANGER = "@stranger:example.org"


class _FakeClient:
    """send_message_event hands out ids; get_event serves (optionally encrypted) stored events."""

    def __init__(self):
        self.sent = 0
        self.events = {}
        self.crypto = None

    async def send_message_event(self, room_id, event_type, content):
        self.sent += 1
        return f"$sent{self.sent}"

    async def get_event(self, room_id, event_id):
        if event_id not in self.events:
            raise RuntimeError("M_NOT_FOUND")
        return self.events[event_id]


def _make_adapter(captured, triggers="true"):
    from plugins.platforms.matrix.adapter import MatrixAdapter

    extra = {"homeserver": "https://matrix.example.org", "user_id": BOT, "allowed_users": [OWNER]}
    if triggers is not None:
        extra["reaction_triggers"] = triggers
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra=extra))
    identity = types.SimpleNamespace(
        display_name="Room", room_topic=None, server_name="example.org", joined_member_count=2)

    async def _resolve_room_identity(room_id, *, force_refresh=False):
        return identity

    async def _is_dm_room(room_id):
        return True

    async def _get_display_name(room_id, user_id):
        return "Owner"

    async def handle_message(event):
        captured.append(event)

    adapter._resolve_room_identity = _resolve_room_identity
    adapter._is_dm_room = _is_dm_room
    adapter._get_display_name = _get_display_name
    adapter._background_read_receipt = lambda room_id, event_id: None
    adapter.handle_message = handle_message
    adapter._client = _FakeClient()
    return adapter


def _reaction(target, key="👍", sender=OWNER, event_id="$react1"):
    return SimpleNamespace(
        sender=sender, event_id=event_id, room_id=ROOM, timestamp=0,
        content={"m.relates_to": {"rel_type": "m.annotation", "event_id": target, "key": key}})


async def _bot_sends(adapter, content):
    result = await adapter._send_content_event(ROOM, content)
    assert result.success
    return result.message_id


def _thread(root):
    return {"m.relates_to": {"rel_type": "m.thread", "event_id": root, "is_falling_back": True}}


@pytest.mark.asyncio
async def test_reaction_on_threaded_bot_message_lands_in_that_threads_session(monkeypatch):
    monkeypatch.setenv("HERMES_MATRIX_TEXT_BATCH_DELAY_SECONDS", "0")
    captured = []
    adapter = _make_adapter(captured)
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "Proposal: make the header blue", **_thread("$root")})

    await adapter._on_reaction(_reaction(target))

    [event] = captured
    assert event.text == "reaction:added:👍"
    assert event.source.thread_id == "$root"
    assert event.user_id == OWNER
    assert event.reply_to_message_id == target
    assert event.reply_to_text == "Proposal: make the header blue"
    assert event.reply_to_is_own_message is True
    assert event.reply_anchor_override == target
    # A typed reply in the same thread resolves to the very same session.
    await adapter._handle_text_message(ROOM, OWNER, "$typed", 0.0, {"msgtype": "m.text", "body": "ok"},
                                       _thread("$root")["m.relates_to"])
    assert build_session_key(captured[1].source) == build_session_key(event.source)


@pytest.mark.asyncio
async def test_reaction_on_bot_image_names_the_file():
    captured = []
    adapter = _make_adapter(captured)
    target = await _bot_sends(adapter, {"msgtype": "m.image", "body": "after.png", "url": "mxc://x/y"})

    await adapter._on_reaction(_reaction(target, key="✅"))

    [event] = captured
    assert event.text == "reaction:added:✅"
    assert event.reply_to_text == "[image: after.png]"
    assert event.source.thread_id is None


@pytest.mark.asyncio
async def test_reaction_on_message_sent_before_restart_is_fetched_and_decrypted():
    captured = []
    adapter = _make_adapter(captured)
    encrypted = SimpleNamespace(type="m.room.encrypted", sender=BOT, content={})
    decrypted = SimpleNamespace(type="m.room.message", sender=BOT,
                                content={"msgtype": "m.file", "body": "before.pdf", **_thread("$root")})
    adapter._client.events["$old"] = encrypted
    adapter._client.crypto = SimpleNamespace(decrypt_megolm_event=AsyncMock(return_value=decrypted))

    await adapter._on_reaction(_reaction("$old", key="👎"))

    [event] = captured
    assert event.reply_to_text == "[file: before.pdf]"
    assert event.source.thread_id == "$root"
    adapter._client.crypto.decrypt_megolm_event.assert_awaited_once_with(encrypted)


@pytest.mark.asyncio
async def test_prompt_reaction_is_claimed_and_not_routed():
    from plugins.platforms.matrix.adapter import _MatrixPickerPrompt

    captured = []
    adapter = _make_adapter(captured)
    adapter.send = AsyncMock()
    on_selected = AsyncMock(return_value=None)
    adapter._choice_picker_prompts_by_event["$picker"] = _MatrixPickerPrompt(
        chat_id=ROOM, message_id="$picker", session_key="s", choices={"👍": "yes"}, on_selected=on_selected)

    await adapter._on_reaction(_reaction("$picker"))

    on_selected.assert_awaited_once_with(ROOM, "yes")
    assert captured == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sender", [BOT, STRANGER, "@_telegram_1:example.org"])
async def test_own_unauthorized_and_bridge_reactions_are_dropped(sender):
    captured = []
    adapter = _make_adapter(captured)
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "hi"})

    await adapter._on_reaction(_reaction(target, sender=sender))

    assert captured == []


@pytest.mark.asyncio
async def test_duplicate_and_startup_replayed_reactions_are_dropped():
    captured = []
    adapter = _make_adapter(captured)
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "hi"})

    await adapter._on_reaction(_reaction(target))
    await adapter._on_reaction(_reaction(target))
    adapter._startup_ts = 2_000_000_000.0
    old = _reaction(target, event_id="$replayed")
    old.timestamp = 1_000_000_000_000  # ms, long before startup
    await adapter._on_reaction(old)

    assert len(captured) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("triggers", [None, "false"])
async def test_switch_off_delivers_nothing(triggers):
    captured = []
    adapter = _make_adapter(captured, triggers=triggers)
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "hi"})

    await adapter._on_reaction(_reaction(target))

    assert captured == []


@pytest.mark.asyncio
async def test_all_mode_ignores_reactions_on_other_users_messages():
    captured = []
    adapter = _make_adapter(captured, triggers="true")
    adapter._client.events["$human"] = SimpleNamespace(
        type="m.room.message", sender=OWNER, content={"msgtype": "m.text", "body": "mine"})

    await adapter._on_reaction(_reaction("$human"))

    assert captured == []


@pytest.mark.asyncio
async def test_allowlist_filters_emoji_and_admits_any_message():
    captured = []
    adapter = _make_adapter(captured, triggers=["✅"])
    adapter._client.events["$human"] = SimpleNamespace(
        type="m.room.message", sender=OWNER, content={"msgtype": "m.text", "body": "ship it?"})

    await adapter._on_reaction(_reaction("$human", key="👍", event_id="$r1"))
    await adapter._on_reaction(_reaction("$human", key="✅\ufe0f", event_id="$r2"))

    [event] = captured
    assert event.text == "reaction:added:✅\ufe0f"
    assert event.reply_to_is_own_message is False


@pytest.mark.asyncio
async def test_reaction_turn_gets_no_lifecycle_reactions():
    captured = []
    adapter = _make_adapter(captured)
    adapter._send_reaction = AsyncMock(return_value="$eyes")
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "hi"})
    await adapter._on_reaction(_reaction(target))

    await adapter.on_processing_start(captured[0])
    await adapter.on_processing_complete(captured[0], ProcessingOutcome.SUCCESS)
    await adapter.on_processing_complete(captured[0], ProcessingOutcome.FAILURE)
    adapter.on_processing_abandoned(captured[0])

    adapter._send_reaction.assert_not_awaited()
    assert adapter._pending_reactions == {}


@pytest.mark.asyncio
async def test_reaction_after_an_edit_quotes_the_edited_text_in_the_same_thread():
    captured = []
    adapter = _make_adapter(captured)
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "Draft: blue", **_thread("$root")})
    for text in ("Draft: green", "Final: red"):
        assert (await adapter.edit_message(ROOM, target, text)).success

    await adapter._on_reaction(_reaction(target))

    [event] = captured
    assert event.reply_to_text == "Final: red"
    assert event.reply_to_message_id == target
    assert event.source.thread_id == "$root"


@pytest.mark.asyncio
async def test_edit_of_an_uncached_message_keeps_the_fetched_thread_root():
    captured = []
    adapter = _make_adapter(captured)
    adapter._client.events["$old"] = SimpleNamespace(
        type="m.room.message", sender=BOT, content={"msgtype": "m.text", "body": "Draft", **_thread("$root")})
    assert (await adapter.edit_message(ROOM, "$old", "Final")).success

    await adapter._on_reaction(_reaction("$old"))

    assert captured[0].source.thread_id == "$root"


@pytest.mark.asyncio
@pytest.mark.parametrize("triggers, routed", [("true", 0), (["👍"], 1)])
async def test_unloadable_target_is_dropped_in_all_mode_and_routes_bare_under_an_allowlist(triggers, routed):
    captured = []
    adapter = _make_adapter(captured, triggers=triggers)

    await adapter._on_reaction(_reaction("$gone"))

    assert len(captured) == routed
    for event in captured:
        assert event.reply_to_text is None
        assert event.reply_to_is_own_message is False


@pytest.mark.asyncio
async def test_authorization_policy_is_prepared_before_the_reactor_is_judged():
    captured, loaded = [], []
    adapter = _make_adapter(captured)
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "hi"})

    async def prepare():
        loaded.append(True)

    adapter._authorization_check = SimpleNamespace(prepare=prepare)
    adapter._is_authorized_user = lambda user_id, room_id=None: bool(loaded)

    await adapter._on_reaction(_reaction(target))

    assert len(captured) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("members, shared, assumed", [(2, False, False), (3, True, False), (None, True, True)])
async def test_dm_membership_is_classified_like_a_typed_message(monkeypatch, members, shared, assumed):
    monkeypatch.setenv("HERMES_MATRIX_TEXT_BATCH_DELAY_SECONDS", "0")
    captured = []
    adapter = _make_adapter(captured)
    (await adapter._resolve_room_identity(ROOM)).joined_member_count = members
    target = await _bot_sends(adapter, {"msgtype": "m.text", "body": "hi"})

    await adapter._on_reaction(_reaction(target))
    await adapter._handle_text_message(ROOM, OWNER, "$typed", 0.0, {"msgtype": "m.text", "body": "ok"}, {})

    assert [(e.source.shared_session, e.source.shared_session_assumed) for e in captured] == [(shared, assumed)] * 2


@pytest.mark.parametrize("value", [True, ["👍"], []])
def test_yaml_key_reaches_the_adapter_without_an_env_var(monkeypatch, value):
    from plugins.platforms.matrix.adapter import _apply_yaml_config

    monkeypatch.delenv("MATRIX_REACTION_TRIGGERS", raising=False)
    assert _apply_yaml_config({}, {"reaction_triggers": value}) == {"reaction_triggers": value}
    assert "MATRIX_REACTION_TRIGGERS" not in os.environ


@pytest.mark.parametrize("raw, expected", [
    (None, None), (False, None), ("off", None), ("", None),
    ([], None), (["", " ", "\ufe0f"], None), (" , ", None),
    (True, frozenset()), ("all", frozenset()), ("true", frozenset()),
    ("👍, ✅\ufe0f", frozenset({"👍", "✅"})), (["👎"], frozenset({"👎"})),
])
def test_parse_reaction_triggers(raw, expected):
    assert parse_reaction_triggers(raw) == expected
