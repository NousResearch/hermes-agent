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

from gateway.platforms.helpers import hash_for_log
from gateway.turn_setup_io import DECISION_PROBE, read_hold_budget

logger = logging.getLogger(__name__)

# Matches the hygiene inline wait's short poll: a /stop is never stuck behind a long sleep.
_POLL_SECONDS = 0.25
_DECISION_TIMEOUT_SECONDS = 1.0
# ``_HygieneSettings.max_turn_hold_seconds`` default, for runners without the hygiene mixin.
DEFAULT_HOLD_SECONDS = 10.0


def _default_hold_budget(runner: Any) -> float:
    """The hold limit used until the configured budget read returns."""
    defaults = getattr(runner, "_hygiene_default_settings", None)
    if not callable(defaults):
        return DEFAULT_HOLD_SECONDS
    return defaults().max_turn_hold_seconds


async def compression_active_for_decision(runner: Any, session_key: str) -> bool:
    """Busy interrupts and hygiene have no outer deadline. Never interrupt on an unknown lock."""
    token = DECISION_PROBE.set(True)
    try:
        async with asyncio.timeout(_DECISION_TIMEOUT_SECONDS):
            return await runner._session_has_compression_in_flight(session_key)
    except TimeoutError:
        logger.warning("Compression check timed out; assuming active (session=%s)", hash_for_log(session_key))
        return True
    finally:
        DECISION_PROBE.reset(token)


async def hold_for_inflight_compression(runner: Any, session_key: str, run_generation: int) -> bool:
    """Wait while another compression holds this session's lock; False when /stop or /new
    displaced the turn during the wait (the caller drops it), True to start the turn."""
    started = time.monotonic()
    # The first check runs on every fresh turn and waits on the session-store lock, so it shares the
    # hold's deadline too; the budget read overlaps it instead of adding to each message's latency.
    budget = _default_hold_budget(runner)

    def _left() -> float:
        return budget - (time.monotonic() - started)

    def _waiting() -> bool:
        return _left() > 0 and runner._is_session_run_current(session_key, run_generation)

    async def _ready(task: asyncio.Future, *, unless_clear=None) -> bool:
        while not task.done():
            pending = {task}
            if unless_clear is not None:
                if not unless_clear.done():
                    pending.add(unless_clear)
                elif not unless_clear.result():
                    return False  # A confirmed clear lock needs no configuration read.
            await asyncio.wait(pending, timeout=min(_POLL_SECONDS, max(_left(), 0.0)),
                               return_when=asyncio.FIRST_COMPLETED)
            if not _waiting():
                break
        return task.done()

    # The configuration read has its own pool, independent of lock probes. Until it
    # returns, use the default hold limit and observe /stop during both waits.
    holding = False
    probe = asyncio.ensure_future(runner._session_has_compression_in_flight(session_key))
    settings = asyncio.create_task(read_hold_budget(runner))
    try:
        if await _ready(settings, unless_clear=probe):
            budget = settings.result()
            while await _ready(probe) and probe.result() and _waiting():
                if not holding:
                    logger.info("Holding new turn up to %.1fs for compression (session=%s)", budget, hash_for_log(session_key))
                    holding = True
                await asyncio.sleep(min(_POLL_SECONDS, max(_left(), 0.0)))
                if not _waiting():
                    break
                probe = asyncio.ensure_future(runner._session_has_compression_in_flight(session_key))
    finally:
        settings.cancel()
        probe.cancel()
        await asyncio.gather(settings, probe, return_exceptions=True)
    if not runner._is_session_run_current(session_key, run_generation):
        logger.info("Held turn was displaced (stop/new) during compression (session=%s)", hash_for_log(session_key))
        return False
    # A probe that already read "no lock" is a clear start even when the budget read ran long.
    cleared = probe.done() and not probe.cancelled() and probe.exception() is None and not probe.result()
    if not cleared and _left() <= 0:
        logger.info("Compression hold reached %.1fs; starting the turn (session=%s)", budget, hash_for_log(session_key))
    elif holding:
        logger.info("Compression finished after %.1fs (session=%s)", time.monotonic() - started, hash_for_log(session_key))
    return True
