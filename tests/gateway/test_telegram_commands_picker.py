"""Tests for the Telegram /help commands-picker card callbacks (``cmdp:*``).

The picker shows a paginated ``/{command}`` keyboard; a tap opens the command's description
with a Run / Close row, Run re-dispatches the command through its callback, Close drops the
card. These exercise the adapter callback path (auth gate, stale-card binding, description,
run, pagination, close, expired state) with a real TelegramAdapter.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


@pytest.fixture
def plain_keyboards(monkeypatch):
    """Inspectable stand-ins for PTB's keyboard types (the module mock records nothing)."""
    import plugins.platforms.telegram.adapter as tg

    monkeypatch.setattr(tg, "InlineKeyboardButton",
                        lambda text, callback_data=None, **_: SimpleNamespace(text=text, callback_data=callback_data))
    monkeypatch.setattr(tg, "InlineKeyboardMarkup", lambda rows: SimpleNamespace(inline_keyboard=rows))


def _adapter(message_id: int = 41) -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={}))
    adapter._bot = AsyncMock()
    adapter._bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=message_id))
    adapter._app = MagicMock()
    # Capture outbound edits / re-renders at their method boundary (the card render itself is real).
    adapter._edit_result_text = AsyncMock()
    adapter._picker_edit = AsyncMock()
    return adapter


def _tap(message_id: int, data: str):
    query = AsyncMock(data=data)
    query.message = SimpleNamespace(
        chat_id=12345, message_id=message_id, message_thread_id=None,
        chat=SimpleNamespace(type="private"),
    )
    query.from_user = SimpleNamespace(id=12345, first_name="Ana")
    return SimpleNamespace(callback_query=query)


async def _send_picker(adapter, commands, on_selected):
    result = await adapter.send_commands_picker(
        chat_id="12345", commands=commands, on_command_selected=on_selected)
    assert result.success
    return adapter._commands_picker_state["12345"]


def _many(n):
    return [{"command": f"cmd{i}", "description": f"Do {i}"} for i in range(n)]


@pytest.mark.asyncio
async def test_commands_picker_tap_shows_description_with_run_row(monkeypatch, plain_keyboards):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    on_selected = AsyncMock(return_value="done")
    await _send_picker(adapter, [{"command": "status", "description": "Show status"}], on_selected)

    tap = _tap(41, "cmdp:d:0")
    await adapter._handle_callback_query(tap, MagicMock())

    text = adapter._picker_edit.call_args.args[1]
    assert "`/status`" in text
    assert "Show status" in text
    keyboard = adapter._picker_edit.call_args.args[2]
    rows = keyboard.inline_keyboard
    # A Run / Close row whose run callback carries the tapped index
    assert rows[-1][0].callback_data == "cmdp:u:0"
    assert rows[-1][1].callback_data == "cmdp:x"
    on_selected.assert_not_awaited()


@pytest.mark.asyncio
async def test_commands_picker_run_redispatches_and_edits_result(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    on_selected = AsyncMock(return_value="status reply")
    await _send_picker(adapter, [{"command": "status", "description": "Show status"}], on_selected)

    await adapter._handle_callback_query(_tap(41, "cmdp:u:0"), MagicMock())

    on_selected.assert_awaited_once_with("12345", "status")
    assert "status reply" in adapter._edit_result_text.call_args.args[1]
    assert "12345" not in adapter._commands_picker_state  # card consumed


@pytest.mark.asyncio
async def test_commands_picker_run_callback_error_shows_apply_error(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    on_selected = AsyncMock(side_effect=RuntimeError("boom"))
    await _send_picker(adapter, [{"command": "status", "description": "Show status"}], on_selected)

    await adapter._handle_callback_query(_tap(41, "cmdp:u:0"), MagicMock())

    on_selected.assert_awaited_once()
    assert "boom" in adapter._edit_result_text.call_args.args[1]
    assert "12345" not in adapter._commands_picker_state


@pytest.mark.asyncio
async def test_commands_picker_close_drops_state(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    on_selected = AsyncMock()
    await _send_picker(adapter, [{"command": "status", "description": "Show status"}], on_selected)

    await adapter._handle_callback_query(_tap(41, "cmdp:x"), MagicMock())

    assert "12345" not in adapter._commands_picker_state
    on_selected.assert_not_awaited()


@pytest.mark.asyncio
async def test_commands_picker_pagination_renders_next_page(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    on_selected = AsyncMock()
    await _send_picker(adapter, _many(adapter._COMMANDS_PAGE_SIZE + 3), on_selected)

    await adapter._handle_callback_query(_tap(41, "cmdp:pg:1"), MagicMock())

    text = adapter._picker_edit.call_args.args[1]
    assert "9–11 of 11" in text  # the second page's range indicator


@pytest.mark.asyncio
async def test_commands_picker_stale_card_cannot_answer_new_card(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    old = _adapter(41)
    new = _adapter(42)
    on_selected = AsyncMock(return_value="done")
    await _send_picker(old, [{"command": "status", "description": "s"}], on_selected)
    await _send_picker(new, [{"command": "status", "description": "s"}], on_selected)

    await new._handle_callback_query(_tap(41, "cmdp:u:0"), MagicMock())

    on_selected.assert_not_awaited()
    assert "12345" in new._commands_picker_state


@pytest.mark.asyncio
async def test_commands_picker_run_without_callback_shows_expired(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    await _send_picker(adapter, [{"command": "status", "description": "s"}], None)

    tap = _tap(41, "cmdp:u:0")
    await adapter._handle_callback_query(tap, MagicMock())

    # No run callback: the picker answers (expiry toast) rather than running anything
    assert tap.callback_query.answer.await_count >= 1


@pytest.mark.asyncio
async def test_commands_picker_invalid_index_shows_invalid_selection(monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "*")
    adapter = _adapter()
    on_selected = AsyncMock()
    await _send_picker(adapter, [{"command": "status", "description": "s"}], on_selected)

    tap = _tap(41, "cmdp:d:99")
    await adapter._handle_callback_query(tap, MagicMock())

    on_selected.assert_not_awaited()
    assert tap.callback_query.answer.await_count >= 1  # an invalid-selection toast, nothing run
