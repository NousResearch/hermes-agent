"""The ids one Telegram group is known by.

A basic group that becomes a supergroup gets a new chat id. Settings may name it by either one (the
old id from before, or the new id Telegram shows afterwards), so every per-chat lookup asks here.
Pairs come only from Telegram's own statement about the OLD chat, see
``plugins.platforms.telegram.telegram_chat_migration``. Chat ids are global to Telegram, so the
profiles of one install share the file: a routed profile's settings must see what the shared bot learned.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Optional

from hermes_constants import get_default_hermes_root
from utils import atomic_json_write, read_json_or_empty

logger = logging.getLogger(__name__)


def _path() -> Path:
    return get_default_hermes_root() / "telegram_chat_migrations.json"


def migrated_chats() -> dict[str, int]:
    """``{old id: new id}``."""
    return read_json_or_empty(_path())


def remember_migration(old: Any, new: int) -> None:
    known = migrated_chats()
    if known.get(str(old)) == new:
        return
    logger.warning("[Telegram] Group %s became supergroup %s; settings under either id apply to it", old, new)
    try:
        atomic_json_write(_path(), {**known, str(old): new})
    except OSError:  # the running call still goes through; the next refusal teaches it again
        logger.warning("[Telegram] Could not save the new chat id to %s", _path(), exc_info=True)


def known_chat_ids(platform: Any, chat_id: Optional[str]) -> tuple:
    """Every id of this chat, current one first, so a setting written after the upgrade wins."""
    if getattr(platform, "value", platform) != "telegram" or not str(chat_id or "").startswith("-"):
        return (chat_id,)
    moved = migrated_chats()
    current = str(moved.get(str(chat_id), chat_id))
    return (current, *(old for old, new in moved.items() if str(new) == current))


def with_known_chat_ids(entries: Iterable[str]) -> set[str]:
    """A Telegram allowlist (``chat`` or ``chat:topic`` entries) naming its chats by all their ids."""
    split = [entry.partition(":") for entry in entries]
    return {f"{known}{sep}{topic}" for chat, sep, topic in split for known in known_chat_ids("telegram", chat)}
