"""Delayed Matrix reaction redaction, always scheduled on the adapter's event loop."""

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


def schedule_reaction_redaction(adapter: Any, room_id: str, reaction_event_id: str, reason: str = "") -> None:
    """Redact a reaction after a short delay so message delivery settles."""

    async def _redact_later() -> None:
        try:
            if adapter._reaction_redaction_delay_seconds:
                await asyncio.sleep(adapter._reaction_redaction_delay_seconds)
            if not await adapter._redact_reaction(room_id, reaction_event_id, reason):
                logger.debug("Matrix: failed to redact reaction %s", reaction_event_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Matrix: delayed reaction redaction failed for %s: %s", reaction_event_id, exc)
    task = asyncio.create_task(_redact_later())
    adapter._reaction_redaction_tasks.add(task)
    task.add_done_callback(adapter._reaction_redaction_tasks.discard)
