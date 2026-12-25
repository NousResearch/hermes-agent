"""The ids one Telegram group is known by.

A basic group that becomes a supergroup gets a new chat id. Settings may name it by either one (the
old id from before, or the new id Telegram shows afterwards), so every per-chat lookup asks here.
Pairs come only from Telegram's own statement about the OLD chat, see
``plugins.platforms.telegram.telegram_chat_migration``. Chat ids are global to Telegram, so the
profiles of one install share the file: a routed profile's settings must see what the shared bot learned.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Container, Iterable, Optional

from hermes_constants import get_default_hermes_root
from pm.filesystem import lock_path
from utils import atomic_json_write, read_json_or_empty

logger = logging.getLogger(__name__)


def _path() -> Path:
    return get_default_hermes_root() / "telegram_chat_migrations.json"


def migrated_chats() -> dict[str, int]:
    """``{old id: new id}``."""
    return read_json_or_empty(_path())


def remember_migration(old: Any, new: int) -> None:
    if migrated_chats().get(str(old)) == new:
        return
    logger.warning("[Telegram] Group %s became supergroup %s; settings under either id apply to it", old, new)
    path = _path()
    try:
        # Another process (a second gateway, ``hermes send``) may be saving its own pair.
        fd = lock_path(path.with_suffix(".lock"), timeout=5, create_dir=True)
        if fd is None:
            raise TimeoutError(f"{path} is locked")
        try:
            known = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
            atomic_json_write(path, {**known, str(old): new})
        finally:
            os.close(fd)
    except (OSError, ValueError, TypeError):  # the running call still goes through; the next refusal teaches it again
        logger.warning("[Telegram] Could not save the new chat id to %s", path, exc_info=True)


def known_chat_ids(platform: Any, chat_id: Optional[str]) -> tuple:
    """Every id of this chat, current one first, so a setting written after the upgrade wins."""
    if getattr(platform, "value", platform) != "telegram" or not str(chat_id or "").startswith("-"):
        return (chat_id,)
    moved = migrated_chats()
    current = str(moved.get(str(chat_id), chat_id))
    return (current, *(old for old, new in moved.items() if str(new) == current))


def _awaits_answer(session_key: str) -> bool:
    """Whether a question, approval or confirmation of this conversation can still be answered by text."""
    from approval import clarify_gateway, gate, slash_confirm
    return bool(clarify_gateway.get_pending_for_session(session_key, include_choice_prompts=True)
                or gate.has_blocking_approval(session_key) or slash_confirm.get_pending(session_key))


def conversation_key(source: Any, routes: Container, build: Callable[[Any], str]) -> str:
    """Session key of *source*. A group that became a supergroup goes on in the conversation it had under
    the old id, unless this very conversation already runs under the new one (*routes*) and the old one
    is not waiting for an answer. Only the key follows the old id: *source* keeps the chat its message
    ids belong to."""
    key = build(source)
    current, *old = known_chat_ids(source.platform, source.chat_id)
    if not old or source.chat_id != current:
        return key
    from gateway.session_identity import replace_source
    old_key = build(replace_source(source, chat_id=old[0]))
    return key if key in routes and not _awaits_answer(old_key) else old_key


class MovedMessageId(str):
    """Id of a message in a supergroup that used to be a group, with the chat it is in. The two chats
    number their messages separately and a caller may still name the old one, so the id alone could
    mean another message. ``str()`` keeps the chat; an id that lost it is never followed to the new chat."""

    chat_id: str

    def __new__(cls, value: Any, chat_id: Any) -> MovedMessageId:
        self = super().__new__(cls, value)
        self.chat_id = str(chat_id)
        return self

    def __str__(self) -> str:
        return self

    def __getnewargs__(self) -> tuple:
        return (self[:], self.chat_id)


def message_chat(chat_id: Any, message_id: Any) -> Any:
    """The chat *message_id* is in, for a caller that knows it under *chat_id*."""
    return message_id.chat_id if isinstance(message_id, MovedMessageId) else chat_id


def with_known_chat_ids(entries: Iterable[str]) -> set[str]:
    """A Telegram allowlist (``chat`` or ``chat:topic`` entries) naming its chats by all their ids."""
    split = [entry.partition(":") for entry in entries]
    return {f"{known}{sep}{topic}" for chat, sep, topic in split for known in known_chat_ids("telegram", chat)}
