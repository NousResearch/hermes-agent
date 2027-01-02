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

    order = adapter._receipt_order.setdefault(source.chat_id, asyncio.Lock())

    async def _send() -> None:
        async with order:  # a slow check or request must not be passed by a later one
            if not await _admitted(adapter, source):  # no time limit: giving up would leave its worker thread behind
                return
            try:
                async with asyncio.timeout(45):
                    await adapter.send_read_receipt(source.chat_id, event_id)
            except TimeoutError:  # a stalled request must not hold the room's later receipts
                logger.debug("Matrix: read receipt for %s in %s timed out", event_id, source.chat_id)
    task = asyncio.create_task(_send())
    _pending.add(task)
    task.add_done_callback(_pending.discard)
