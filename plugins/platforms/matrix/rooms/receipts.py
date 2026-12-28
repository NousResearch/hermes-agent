"""Read receipts for inbound Matrix events, sent in the background."""
from __future__ import annotations

import asyncio
from typing import Any

from gateway.platforms.helpers import authorization_ready

_pending: set[asyncio.Task] = set()  # the loop keeps only weak references to its tasks


def schedule_read_receipt(adapter: Any, source: Any, event_id: str) -> None:
    """Mark *event_id* read, only for a sender the runner admits: the adapter sees an event before the
    gateway authorizes it, and a receipt tells a stranger that the bot is running and reads the room."""

    async def _send() -> None:
        async with adapter._receipt_order:  # a first check may wait for the profile's policy; a later one must not pass it
            admitted = await authorization_ready(adapter) and adapter._is_sender_authorized(
                source.user_id, source.chat_type, source.chat_id, is_bot=source.is_bot,
                thread_id=source.thread_id) is True
        if admitted:
            await adapter.send_read_receipt(source.chat_id, event_id)
    task = asyncio.create_task(_send())
    _pending.add(task)
    task.add_done_callback(_pending.discard)
