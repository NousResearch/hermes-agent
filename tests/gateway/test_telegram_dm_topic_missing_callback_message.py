"""Regression tests for Telegram DM Topics omitting callback_query.message (#162919, #163068)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _sent_dm_msg(chat_id: int, message_id: int, thread_id: int = 486133, text: str = "Prompt"):
    return SimpleNamespace(
        chat_id=chat_id,
        message_id=message_id,
        message_thread_id=thread_id,
        chat=SimpleNamespace(id=chat_id, type="private"),
        text=text,
        text_html=f"<b>{text}</b>",
    )


def _adapter(start_msg_id: int = 100) -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    counter = [start_msg_id]

    async def fake_send(**kwargs):
        counter[0] += 1
        return _sent_dm_msg(int(kwargs["chat_id"]), counter[0])

    adapter._bot = AsyncMock()
    adapter._bot.send_message = AsyncMock(side_effect=fake_send)
    adapter._bot.edit_message_text = AsyncMock(
        side_effect=lambda **kw: _sent_dm_msg(int(kw["chat_id"]), int(kw["message_id"]))
    )
    adapter._bot.edit_message_reply_markup = AsyncMock()
    adapter._app = MagicMock()
    return adapter


def _tap_without_message(data: str, user_id: int = 12345):
    query = AsyncMock(data=data)
    query.message = None
    query.inline_message_id = None
    query.from_user = SimpleNamespace(id=user_id, first_name="Ana")
    query.edit_message_text = AsyncMock(side_effect=RuntimeError("No message on CallbackQuery"))
    return SimpleNamespace(callback_query=query)


@pytest.mark.asyncio
async def test_model_picker_works_when_dm_topic_omits_callback_message(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "12345")
    adapter = _adapter(200)
    selected = AsyncMock(return_value="Switched to demo/one")
    res = await adapter.send_model_picker(
        chat_id="12345",
        providers=[{"slug": "demo", "name": "Demo", "models": ["demo/one"], "total_models": 1}],
        current_model="old",
        current_provider="other",
        session_key="agent:main:telegram:dm:12345:486133",
        on_model_selected=selected,
        metadata={"thread_id": "486133"},
    )
    assert res.success

    tap_provider = _tap_without_message("mp:demo")
    await adapter._handle_callback_query(tap_provider, MagicMock())
    tap_provider.callback_query.answer.assert_awaited()
    assert adapter._bot.edit_message_text.await_count == 1
    assert ("12345", "mm:0") in adapter._dm_prompt_messages

    tap_model = _tap_without_message("mm:0")
    await adapter._handle_callback_query(tap_model, MagicMock())
    selected.assert_awaited_once_with("12345", "demo/one", "demo")
    assert adapter._bot.edit_message_text.await_count == 2
    assert "12345" not in adapter._model_picker_state


@pytest.mark.asyncio
async def test_choice_picker_and_expired_tap_work_without_callback_message(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "12345")
    adapter = _adapter(300)
    selected = AsyncMock(return_value="Reasoning set to high")
    res = await adapter.send_choice_picker(
        chat_id="12345",
        title="Reasoning",
        choices=[{"value": "high", "label": "High"}],
        session_key="agent:main:telegram:dm:12345:486133",
        on_choice_selected=selected,
        metadata={"thread_id": "486133"},
    )
    assert res.success

    tap = _tap_without_message("cp:0")
    await adapter._handle_callback_query(tap, MagicMock())
    selected.assert_awaited_once_with("12345", "high")
    assert adapter._bot.edit_message_text.await_count == 1
    assert "12345" not in adapter._choice_picker_state

    expired = _tap_without_message("mp:nonexistent")
    await adapter._handle_callback_query(expired, MagicMock())
    expired.callback_query.answer.assert_awaited()


@pytest.mark.asyncio
async def test_dm_callback_hydration_never_indexes_group_chats():
    adapter = _adapter(400)
    kb = InlineKeyboardMarkup([[InlineKeyboardButton("Once", callback_data="ea:once:77")]])
    adapter._remember_dm_prompt_buttons("-100999", kb, _sent_dm_msg(-100999, 10))
    assert not getattr(adapter, "_dm_prompt_messages", {})

    tap = _tap_without_message("ea:once:77", user_id=12345)
    hydrated = adapter._hydrate_dm_callback_query(tap.callback_query)
    assert hydrated.message is None
