"""Regression coverage for Argus Kanban Telegram callbacks."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter


def _adapter() -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test-token", extra={}))
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    return adapter


def _query(data: str):
    query = MagicMock()
    query.data = data
    query.message = SimpleNamespace(
        chat_id=8783461241,
        chat=SimpleNamespace(type="private"),
        message_thread_id=None,
        text="Argus — David approval request",
    )
    query.from_user = SimpleNamespace(id=8783461241, first_name="David")
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    return query


@pytest.mark.asyncio
async def test_argus_approve_routes_applies_and_resolves_card(monkeypatch):
    adapter = _adapter()
    query = _query("argus:approve:t_blocked")
    update = SimpleNamespace(callback_query=query)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "8783461241")

    with patch(
        "tools.kanban_callback.apply_argus_decision",
        return_value={
            "task_id": "t_blocked",
            "decision": "approve",
            "commented": True,
            "unblocked": True,
            "reason": None,
        },
    ) as apply:
        await adapter._handle_callback_query(update, MagicMock())

    apply.assert_called_once_with("t_blocked", "approve", actor="David")
    query.answer.assert_awaited_once()
    assert "Approved" in query.answer.await_args.kwargs["text"]
    query.edit_message_text.assert_awaited_once()
    edit = query.edit_message_text.await_args.kwargs
    assert "Approved by David" in edit["text"]
    assert edit["reply_markup"] is None


@pytest.mark.asyncio
async def test_argus_reject_resolves_card_without_claiming_unblock(monkeypatch):
    adapter = _adapter()
    query = _query("argus:reject:t_blocked")
    update = SimpleNamespace(callback_query=query)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "8783461241")

    with patch(
        "tools.kanban_callback.apply_argus_decision",
        return_value={
            "task_id": "t_blocked",
            "decision": "reject",
            "commented": True,
            "unblocked": False,
            "reason": "declined; task remains blocked",
        },
    ) as apply:
        await adapter._handle_callback_query(update, MagicMock())

    apply.assert_called_once_with("t_blocked", "reject", actor="David")
    query.answer.assert_awaited_once()
    assert "Declined" in query.answer.await_args.kwargs["text"]
    assert "remains blocked" in query.edit_message_text.await_args.kwargs["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    ["argus:", "argus:review:t_blocked", "argus:approve:", "argus:approve:t_x:extra"],
)
async def test_malformed_argus_callback_always_answers_to_clear_spinner(monkeypatch, data):
    adapter = _adapter()
    query = _query(data)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "8783461241")

    await adapter._handle_callback_query(SimpleNamespace(callback_query=query), MagicMock())

    query.answer.assert_awaited_once()
    assert "Invalid" in query.answer.await_args.kwargs["text"]
    query.edit_message_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_argus_callback_rejects_unauthorized_caller(monkeypatch):
    adapter = _adapter()
    query = _query("argus:approve:t_blocked")
    query.from_user = SimpleNamespace(id=123, first_name="Mallory")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "8783461241")

    with patch("tools.kanban_callback.apply_argus_decision") as apply:
        await adapter._handle_callback_query(SimpleNamespace(callback_query=query), MagicMock())

    apply.assert_not_called()
    query.answer.assert_awaited_once()
    query.edit_message_text.assert_not_awaited()
