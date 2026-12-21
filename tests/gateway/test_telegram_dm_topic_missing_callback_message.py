"""Telegram DM Topics deliver button taps without ``callback_query.message`` (#162919, #163068).

The adapter restores the tapped card from what it sent to the tapper's own private chat; a
message-less tap from anyone else, or into a group, must keep failing closed.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from approval import clarify_gateway as cm
from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter

USER = 12345


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", f"{USER},55555")
    # Real keyboard shapes (the gateway telegram mock's markup has no inline_keyboard rows).
    monkeypatch.setattr("plugins.platforms.telegram.adapter.InlineKeyboardButton",
                        lambda text, callback_data: SimpleNamespace(text=text, callback_data=callback_data))
    monkeypatch.setattr("plugins.platforms.telegram.adapter.InlineKeyboardMarkup",
                        lambda rows: SimpleNamespace(inline_keyboard=rows))
    a = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    ids = iter(range(500, 600))

    def card(chat_id, message_id, text="Prompt"):
        return SimpleNamespace(chat_id=chat_id, message_id=message_id, message_thread_id=486133, text=text,
                               text_html=text, chat=SimpleNamespace(id=chat_id, type="private" if chat_id > 0 else "supergroup"))

    a._bot = AsyncMock()
    a._bot.send_message = AsyncMock(side_effect=lambda **kw: card(int(kw["chat_id"]), next(ids), kw.get("text", "")))
    a._bot.edit_message_text = AsyncMock(side_effect=lambda **kw: card(int(kw["chat_id"]), int(kw["message_id"])))
    a._bot.edit_message_reply_markup = AsyncMock(side_effect=lambda **kw: card(int(kw["chat_id"]), int(kw["message_id"])))
    a._app = MagicMock()
    return a


def _tap(data, user=USER, inline_message_id=None):
    """A real-shaped message-less tap: answer() works, the query itself cannot edit anything."""
    query = AsyncMock(data=data, message=None, inline_message_id=inline_message_id,
                      from_user=SimpleNamespace(id=user, first_name="Ana"))
    query.edit_message_text.side_effect = TypeError("no message to edit")
    query.edit_message_reply_markup.side_effect = TypeError("no message to edit")
    return SimpleNamespace(callback_query=query)


@pytest.mark.asyncio
async def test_message_less_taps_drive_the_dm_card_through_every_step(adapter):
    """Model picker (provider → model, keyboard replaced between taps) and clarify both complete."""
    selected = AsyncMock(return_value="Switched")
    await adapter.send_model_picker(str(USER), [{"slug": "demo", "name": "Demo", "models": ["demo/one"], "total_models": 1}],
                                    "old", "other", "sk-m", selected, metadata={"thread_id": "486133"})
    card_id = adapter._model_picker_state[str(USER)]["msg_id"]
    for data in ("mp:demo", "mm:0"):  # mm:0 exists only on the re-rendered card
        tap = _tap(data)
        await adapter._handle_callback_query(tap, MagicMock())
        tap.callback_query.answer.assert_awaited()
    selected.assert_awaited_once_with(str(USER), "demo/one", "demo")
    assert {(c.kwargs["chat_id"], c.kwargs["message_id"]) for c in adapter._bot.edit_message_text.await_args_list} == {(USER, card_id)}

    cm.clear_session("sk-c")
    entry = cm.register("cid-dm", "sk-c", "Pick?", ["red", "green"])
    await adapter.send_clarify(str(USER), "Pick?", ["red", "green"], "cid-dm", "sk-c", metadata={"thread_id": "486133"})
    await adapter._handle_callback_query(_tap("cl:cid-dm:1"), MagicMock())
    assert entry.response == "green"
    assert adapter._bot.edit_message_text.await_args.kwargs["reply_markup"] is None


@pytest.mark.asyncio
async def test_message_less_taps_from_another_user_or_a_group_fail_closed(adapter):
    cm.clear_session("sk-g")
    group = cm.register("cid-g", "sk-g", "Group?", ["a", "b"])
    await adapter.send_clarify("-100777", "Group?", ["a", "b"], "cid-g", "sk-g")
    await adapter.send_exec_approval("-100777", "rm -rf x", "sk-eg")
    dm = cm.register("cid-u", "sk-g", "Mine?", ["a", "b"])
    await adapter.send_clarify(str(USER), "Mine?", ["a", "b"], "cid-u", "sk-g")
    await adapter.send_exec_approval(str(USER), "rm -rf y", "sk-eu")
    group_ea, dm_ea = list(adapter._approval_state)

    taps = [_tap("cl:cid-g:0"), _tap(f"ea:once:{group_ea}"), _tap("cl:cid-u:0", user=55555), _tap(f"ea:once:{dm_ea}", user=55555)]
    for tap in taps:
        await adapter._handle_callback_query(tap, MagicMock())
        tap.callback_query.answer.assert_awaited()  # refused with a toast, never left spinning

    assert group.response is None and dm.response is None
    assert set(adapter._approval_state) == {group_ea, dm_ea}
    adapter._bot.edit_message_text.assert_not_awaited()
    cm.clear_session("sk-g")


def _native_tap(data, chat_id, message_id):
    """A tap that carries its card: the query edits the card itself."""
    message = SimpleNamespace(chat_id=chat_id, message_id=message_id, message_thread_id=486133, text="Prompt",
                              text_html="Prompt", chat=SimpleNamespace(id=chat_id, type="private"))
    query = AsyncMock(data=data, message=message, inline_message_id=None,
                      from_user=SimpleNamespace(id=USER, first_name="Ana"))
    return SimpleNamespace(callback_query=query)


@pytest.mark.asyncio
async def test_two_dm_cards_sharing_callback_data_never_guess_on_a_message_less_tap(adapter):
    """Two /reasoning cards (other topic, same ``cp:0``): a message-less tap is refused while both are
    live, and once the newest card is resolved by a tap carrying its message, a message-less tap on the
    older card is bound to the OLDER card (expired), never to the newest prompt."""
    chosen = AsyncMock(return_value="Set")
    for thread in ("111", "222"):
        await adapter.send_choice_picker(str(USER), "Reasoning", [{"value": "high", "label": "High"}], "sk-r", chosen,
                                         metadata={"thread_id": thread})
    newest = adapter._choice_picker_state[str(USER)]["msg_id"]

    ambiguous = _tap("cp:0")
    await adapter._handle_callback_query(ambiguous, MagicMock())
    ambiguous.callback_query.answer.assert_awaited()
    chosen.assert_not_awaited()

    await adapter._handle_callback_query(_native_tap("cp:0", USER, newest), MagicMock())
    chosen.assert_awaited_once()

    stale = _tap("cp:0")  # only the older card still carries cp:0
    await adapter._handle_callback_query(stale, MagicMock())
    stale.callback_query.answer.assert_awaited()
    chosen.assert_awaited_once()
    assert {c.kwargs["message_id"] for c in adapter._bot.edit_message_text.await_args_list} <= {newest - 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_carries_message", [True, False])
async def test_model_picker_steps_mix_message_bearing_and_message_less_taps(adapter, first_carries_message):
    """The keyboard re-rendered by a tap that carried its message is indexed too (and vice versa)."""
    selected = AsyncMock(return_value="Switched")
    await adapter.send_model_picker(str(USER), [{"slug": "demo", "name": "Demo", "models": ["demo/one"], "total_models": 1}],
                                    "old", "other", "sk-m", selected, metadata={"thread_id": "486133"})
    card_id = adapter._model_picker_state[str(USER)]["msg_id"]
    for data, native in (("mp:demo", first_carries_message), ("mm:0", not first_carries_message)):
        tap = _native_tap(data, USER, card_id) if native else _tap(data)
        await adapter._handle_callback_query(tap, MagicMock())
        tap.callback_query.answer.assert_awaited()
    selected.assert_awaited_once_with(str(USER), "demo/one", "demo")


@pytest.mark.asyncio
async def test_dm_topic_taps_with_inline_message_id_restore_and_resolve(adapter):
    """Regression for #173829: DM-Topic taps arriving with ``message=None`` AND ``inline_message_id``
    set must still restore from the tapper's own DM prompt index."""
    selected = AsyncMock(return_value="Switched")
    await adapter.send_model_picker(str(USER), [{"slug": "demo", "name": "Demo", "models": ["demo/one"], "total_models": 1}],
                                    "old", "other", "sk-m2", selected, metadata={"thread_id": "486133"})
    card_id = adapter._model_picker_state[str(USER)]["msg_id"]
    for data in ("mp:demo", "mm:0"):
        tap = _tap(data, inline_message_id="BAAAg-dm-topic-picker")
        await adapter._handle_callback_query(tap, MagicMock())
        tap.callback_query.answer.assert_awaited()
    selected.assert_awaited_once_with(str(USER), "demo/one", "demo")
    assert {(c.kwargs["chat_id"], c.kwargs["message_id"]) for c in adapter._bot.edit_message_text.await_args_list} == {(USER, card_id)}

    cm.clear_session("sk-c2")
    entry = cm.register("cid-inline", "sk-c2", "Pick?", ["yes", "no"])
    await adapter.send_clarify(str(USER), "Pick?", ["yes", "no"], "cid-inline", "sk-c2", metadata={"thread_id": "486133"})
    await adapter._handle_callback_query(_tap("cl:cid-inline:0", inline_message_id="BAAAg-dm-topic-cl"), MagicMock())
    assert entry.response == "yes"
    assert adapter._bot.edit_message_text.await_args.kwargs["reply_markup"] is None
    cm.clear_session("sk-c2")


@pytest.mark.asyncio
async def test_inline_message_id_taps_from_other_user_group_or_ambiguous_fail_closed(adapter, caplog):
    """Security invariant (#173829): removing the inline_message_id passthrough must keep failing
    closed for another user, a group card, or ambiguous duplicate DM cards, and log refusal."""
    cm.clear_session("sk-g2")
    group = cm.register("cid-g2", "sk-g2", "Group?", ["a", "b"])
    await adapter.send_clarify("-100777", "Group?", ["a", "b"], "cid-g2", "sk-g2")
    dm = cm.register("cid-u2", "sk-g2", "Mine?", ["a", "b"])
    await adapter.send_clarify(str(USER), "Mine?", ["a", "b"], "cid-u2", "sk-g2")

    with caplog.at_level("WARNING", logger="plugins.platforms.telegram.adapter"):
        for tap in (
            _tap("cl:cid-g2:0", inline_message_id="BAAAg-group"),
            _tap("cl:cid-u2:0", user=55555, inline_message_id="BAAAg-other-user"),
        ):
            await adapter._handle_callback_query(tap, MagicMock())
            tap.callback_query.answer.assert_awaited()

    assert group.response is None and dm.response is None
    adapter._bot.edit_message_text.assert_not_awaited()
    assert any("no card" in r.getMessage() for r in caplog.records)
    cm.clear_session("sk-g2")

    chosen = AsyncMock(return_value="Set")
    for thread in ("111", "222"):
        await adapter.send_choice_picker(str(USER), "Reasoning", [{"value": "high", "label": "High"}], "sk-r2", chosen,
                                         metadata={"thread_id": thread})
    ambiguous = _tap("cp:0", inline_message_id="BAAAg-ambiguous")
    await adapter._handle_callback_query(ambiguous, MagicMock())
    ambiguous.callback_query.answer.assert_awaited()
    chosen.assert_not_awaited()
