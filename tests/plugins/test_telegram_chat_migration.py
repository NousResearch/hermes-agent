"""Which updates from an upgraded group are read under its old id (telegram_chat_migration)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("telegram.ext", reason="python-telegram-bot required")

from telegram import Update

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_chat_migration import apply_chat_migration
from plugins.platforms.telegram.telegram_clarify_binding import ClarifyPrompt, tap_matches_prompt

OLD, NEW = -4012345678, -1002012345678


def _update(chat_id, *, tap=False, **fields):
    message = {"message_id": 7, "date": 1800000000, "chat": {"id": chat_id, "type": "supergroup"}, **fields}
    body = {"callback_query": {"id": "q", "from": {"id": 5, "is_bot": False, "first_name": "H"},
                               "chat_instance": "c", "data": "cl:x:0", "message": message}} if tap else {"message": message}
    return Update.de_json({"update_id": 1, **body}, None)


def _adapter(tmp_path, **extra):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:t", extra=extra))
    adapter._update_receipt_dir = tmp_path
    apply_chat_migration(adapter, _update(OLD, migrate_to_chat_id=NEW))
    return adapter


@pytest.mark.parametrize("allowed, seen_as", [([str(OLD)], OLD), ([str(OLD), str(NEW)], NEW)])
def test_new_id_is_read_as_the_old_one_unless_the_user_configured_it(tmp_path, allowed, seen_as):
    update = _update(NEW, text="hi")
    apply_chat_migration(_adapter(tmp_path, allowed_chats=allowed), update)
    assert update.effective_chat.id == update.message.chat_id == seen_as


@pytest.mark.asyncio
async def test_a_tap_on_a_prompt_sent_through_the_old_id_is_accepted(tmp_path):
    sent = SimpleNamespace(chat_id=NEW, message_id=7)  # Telegram answers with the chat's real id
    prompt = ClarifyPrompt.from_sent("session", sent, str(OLD))
    tap = _update(NEW, tap=True)
    apply_chat_migration(_adapter(tmp_path), tap)
    assert await tap_matches_prompt(tap.callback_query, "x", prompt, "denied")
