"""Per-thread debounce and per-chat budget gate for Telegram typing keep-alives.

Telegram displays a typing indicator per ``(chat_id, message_thread_id)``, so collapsing all
topics of a forum supergroup or DM behind a single ``chat_id`` 2 s debounce phase-locks newly
started topics behind an already-active topic's 2 s ``_keep_typing`` loop (starving them for
multiple ticks). Debouncing per ``(chat_id, message_thread_id)`` keeps every active topic visible
while ``claim_ai_action`` enforces Telegram's shared per-chat draft+typing rate budget, and
flood/outbound-slot checks still keep typing quiet whenever sends or edits need the chat.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from plugins.platforms.telegram.telegram_draft_budget import claim_ai_action

# One typing call per (chat_id, message_thread_id) per this many seconds (Telegram shows
# the indicator for ~5 s; ``_keep_typing`` ticks every 2 s per session).
TYPING_CHAT_MIN_INTERVAL_SECS = 2.0


def _typing_in_cooldown(adapter: Any, chat_id: Any) -> bool:
    """A transient typing failure (``_record_typing_cooldown``) pauses this chat's typing calls."""
    until_by_chat: dict[str, float] = adapter.__dict__.setdefault("_telegram_typing_cooldown_until", {})
    until = until_by_chat.get(str(chat_id))
    if until is None:
        return False
    if asyncio.get_running_loop().time() < until:
        return True
    until_by_chat.pop(str(chat_id), None)
    return False


def typing_may_fire(
    adapter: Any, chat_id: Any, *, message_thread_id: Optional[int] = None,
) -> bool:
    """True when a typing call for ``(chat_id, message_thread_id)`` may go out now."""
    if _typing_in_cooldown(adapter, chat_id) or adapter._send_flood_cooldown_remaining(chat_id) is not None:
        return False
    if adapter._chat_outbound_slot_remaining(chat_id) > 0:
        return False  # a send/edit holds the chat's slot: typing never delays the reply itself
    from plugins.platforms.telegram.telegram_ids import normalize_telegram_chat_id

    last: dict[tuple[str, Optional[int]], float] = adapter.__dict__.setdefault("_telegram_typing_last_sent", {})
    key = (str(normalize_telegram_chat_id(chat_id)), message_thread_id)
    now = asyncio.get_running_loop().time()
    if now - last.get(key, float("-inf")) < TYPING_CHAT_MIN_INTERVAL_SECS:
        return False
    if claim_ai_action(adapter, chat_id):
        return False  # drafts and typing share one per-chat budget; the draft frame shows activity
    for stale in [k for k, t in last.items() if now - t >= TYPING_CHAT_MIN_INTERVAL_SECS]:
        del last[stale]  # bounded dict
    last[key] = now
    return True
