"""Read receipts for inbound Matrix events, sent in the background."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

_pending: set[asyncio.Task] = set()  # the loop keeps only weak references to its tasks


async def _admitted(adapter: Any, source: Any) -> bool:
    """The gateway's own verdict on *source*, resolved to the same bot and profile its message is. False
    when there is none: no runner, or a route to a profile that is not served."""
    try:
        return (adapter._canonicalize(source) is not None
                and await adapter.gateway_runner._authorize_source_prepared(source) is True)
    except (Exception, SystemExit):  # health: allow BLE001 -- SystemExit: ConfigBackendUnavailable must not end the gateway
        logger.warning("Matrix: cannot check access for a read receipt; not sending it", exc_info=True)
        return False


def schedule_read_receipt(adapter: Any, source: Any, event_id: str) -> None:
    """Mark *event_id* read, only for a sender the runner admits: the adapter sees an event before the
    gateway authorizes it, and a receipt tells a stranger that the bot is running and reads the room."""

    async def _send() -> None:
        async with adapter._receipt_order:  # a first check may wait for the profile's policy; a later one must not pass it
            admitted = await _admitted(adapter, source)
        if admitted:
            await adapter.send_read_receipt(source.chat_id, event_id)
    task = asyncio.create_task(_send())
    _pending.add(task)
    task.add_done_callback(_pending.discard)
