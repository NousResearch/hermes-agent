"""Hold a fresh turn behind a context compression that is still committing (#134239).

A compression can outlive the turn that started it, so a message arriving right after the turn
ended finds the session idle while the compression lock is still held. Started at once, that turn
loads the transcript the compression is about to replace, and its own compression later commits
that pre-commit snapshot. The running-session path already demotes for this (#56391); the
fresh-turn path waits here, up to the same turn-hold budget hygiene uses for its own compression
(``compression.hygiene_max_turn_hold_seconds``), so a compression that commits inside the budget
is the history the turn loads. Past the budget the turn proceeds as documented: the compression's
watermark-fenced commit keeps the turn's rows as concurrent tail.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# Matches the hygiene inline wait's short poll: a /stop is never stuck behind a long sleep.
_POLL_SECONDS = 0.25


async def hold_for_inflight_compression(runner: Any, session_key: str, run_generation: int) -> bool:
    """Wait while another compression holds this session's lock; False when /stop or /new
    displaced the turn during the wait (the caller drops it), True to start the turn."""
    if not await runner._session_has_compression_in_flight(session_key):
        return True
    started = time.monotonic()
    budget = await asyncio.to_thread(runner._hygiene_turn_hold_budget)
    logger.info(
        "Holding new turn for session %s up to %.1fs: a context compression is still committing",
        session_key, budget,
    )

    def _left() -> float:
        return budget - (time.monotonic() - started)

    while _left() > 0:
        await asyncio.sleep(min(_POLL_SECONDS, max(_left(), 0.0)))
        if not runner._is_session_run_current(session_key, run_generation):
            logger.info("Held turn for session %s was displaced (stop/new) during compression", session_key)
            return False
        if _left() <= 0:
            break
        try:
            # One deadline for the whole hold: a slow store read must not stretch it.
            held = await asyncio.wait_for(runner._session_has_compression_in_flight(session_key), _left())
        except TimeoutError:
            break
        if not held:
            logger.info(
                "Compression for session %s finished after %.1fs; starting the held turn",
                session_key, time.monotonic() - started,
            )
            return True
    logger.info(
        "Compression for session %s still running after the %.1fs turn-hold budget; "
        "starting the turn uncompressed", session_key, budget,
    )
    return True
