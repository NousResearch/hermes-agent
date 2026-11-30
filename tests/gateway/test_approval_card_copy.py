"""A non-command approval card (a vault login fill) carries its own header, button labels and resolved
label; the choice vocabulary and the resolution path stay those of a command card."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.i18n import t
from gateway.platforms.base_exec_approval import ApprovalCopy
from tests.gateway.test_telegram_approval_buttons import _make_adapter

COPY = ApprovalCopy(header="🔐 Allow a saved login?", reason_label="Details",
                    action_labels={"once": "✅ Once", "always": "✅ 30 days"},
                    resolved_labels={"always": "✅ Allowed for 30 days"})


def test_malformed_cards_are_rejected():
    assert ApprovalCopy.from_payload(None) is None
    with pytest.raises(ValueError):
        ApprovalCopy.from_payload({"header": "h", "reason_label": "r", "actions": {"forever": "x"}})
    with pytest.raises(ValueError):
        ApprovalCopy.from_payload({"header": "", "reason_label": "r"})


@pytest.mark.asyncio
async def test_telegram_card_uses_the_copy_and_resolves_with_its_label(monkeypatch):
    adapter = _make_adapter()
    labels = []
    monkeypatch.setattr("plugins.platforms.telegram.adapter.InlineKeyboardButton",
                        lambda text, callback_data: labels.append(text) or text)
    monkeypatch.setattr("plugins.platforms.telegram.adapter.InlineKeyboardMarkup", lambda rows: rows)
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=42))
    session = "agent:main:telegram:dm:12345"

    await adapter.send_exec_approval(chat_id="12345", command="Sign in to wg.example as me@mail.example",
                                     session_key=session, description="typed only into this site",
                                     request_id="req-1", copy=COPY)

    kwargs = adapter._bot.send_message.call_args.kwargs
    assert kwargs["text"].startswith("<b>🔐 Allow a saved login?</b>")
    assert t("gateway.exec_approval.header") not in kwargs["text"] and "Details: " in kwargs["text"]
    assert labels[0] == "✅ Once" and "✅ 30 days" in labels
    approval_id = next(iter(adapter._approval_state))

    query = AsyncMock(data=f"ea:always:{approval_id}", message=MagicMock(chat_id=12345, text_html="x"),
                      from_user=MagicMock(first_name="Flo", id="12345"))
    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
         patch("tools.approval.resolve_gateway_approval_card", return_value=1):
        await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())
    assert query.answer.await_args.kwargs["text"] == "✅ Allowed for 30 days"
    assert approval_id not in adapter._approval_resolved_labels


@pytest.mark.asyncio
async def test_command_cards_are_unchanged_without_copy():
    adapter = _make_adapter()
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=7))
    await adapter.send_exec_approval(chat_id="12345", command="ls", session_key="s", description="d")
    assert t("gateway.exec_approval.header") in adapter._bot.send_message.call_args.kwargs["text"]
