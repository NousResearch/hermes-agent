"""A vault login's approval card says what it asks for, and never calls its time-limited "always" permanent."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.i18n import t
from gateway.platforms.base_exec_approval import approval_kind_of, ea_t, with_approval_kind
from tests.gateway.test_telegram_approval_buttons import _make_adapter


@pytest.mark.asyncio
async def test_telegram_card_names_the_login_and_resolves_as_a_grant(monkeypatch):
    adapter = _make_adapter()
    labels = []
    monkeypatch.setattr("plugins.platforms.telegram.adapter.InlineKeyboardButton",
                        lambda text, callback_data: labels.append(text) or text)
    monkeypatch.setattr("plugins.platforms.telegram.adapter.InlineKeyboardMarkup", lambda rows: rows)
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=42))
    kind = approval_kind_of({"pattern_key": "vault_login"})

    await with_approval_kind(kind, adapter.send_exec_approval(
        chat_id="12345", command="Sign in to wg.example as me@mail.example",
        session_key="agent:main:telegram:dm:12345", description="typed only into this site", request_id="req-1"))

    text = adapter._bot.send_message.call_args.kwargs["text"]
    assert t("gateway.exec_approval.vault_login_header") in text and "me@mail.example" in text
    assert t("gateway.exec_approval.header") not in text and t("gateway.exec_approval.reason_label") not in text
    assert t("gateway.exec_approval.vault_login_action_always") in labels
    approval_id = next(iter(adapter._approval_state))

    query = AsyncMock(data=f"ea:always:{approval_id}", message=MagicMock(chat_id=12345, text_html="x"),
                      from_user=MagicMock(first_name="Flo", id="12345"))
    with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}, clear=False), \
         patch("approval.gate.resolve_gateway_approval_card", return_value=1):
        await adapter._handle_callback_query(MagicMock(callback_query=query), MagicMock())
    assert query.answer.await_args.kwargs["text"] == t("gateway.exec_approval.vault_login_resolved_always")


@pytest.mark.parametrize("key", [f"platform.{p}.approval.resolved_always" for p in ("telegram", "discord", "slack", "teams")]
                         + ["gateway.exec_approval.action_always", "gateway.exec_approval.text_choice_always",
                            "platform.matrix.approval.typed_hint_always", "platform.feishu.approval.action_always"])
def test_no_surface_words_the_grant_as_permanent(key):
    values = {"user": "Flo", "prefix": "/"}
    assert ea_t(key, "vault_login", **values) != t(key, **values)
    assert "grant expires" in ea_t(key, "vault_login", **values)
