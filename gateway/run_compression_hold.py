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
    fallback = _default_hold_budget(runner)
    held = False

    async def wait_until_clear():
        nonlocal held
        while await runner._session_has_compression_in_flight(session_key):
            if not held:
                held = True
                logger.info("Holding new turn for compression (session=%s)", hash_for_log(session_key))
            await asyncio.sleep(_POLL_SECONDS)
            if not runner._is_session_run_current(session_key, run_generation):
                return

    # Poll the lock independently: a clear result needs no settings, and a known
    # lock must not expire on a guessed deadline while settings are still loading.
    probe = asyncio.create_task(wait_until_clear())
    settings = asyncio.create_task(read_hold_budget(runner))
    timeout = min(_POLL_SECONDS, max(fallback, 0.0))
    try:
        while True:
            pending = {probe} if settings.done() else {probe, settings}
            await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            budget = settings.result() if settings.done() else None
            if not runner._is_session_run_current(session_key, run_generation):
                logger.info("Held turn displaced during compression (session=%s)", hash_for_log(session_key))
                return False
            if probe.done():
                probe.result()
                if held:
                    logger.info("Compression finished after %.1fs (session=%s)", time.monotonic() - started,
                                hash_for_log(session_key))
                break
            limit = budget if budget is not None else (None if held else fallback)
            timeout = _POLL_SECONDS
            if limit is not None:
                remaining = limit - (time.monotonic() - started)
                if remaining <= 0:
                    logger.info("Compression hold reached %.1fs (session=%s)", limit,
                                hash_for_log(session_key))
                    break
                timeout = min(timeout, remaining)
    finally:
        settings.cancel()
        probe.cancel()
        await asyncio.gather(settings, probe, return_exceptions=True)
    # A stop can also arrive while cancelled reads unwind.
    return runner._is_session_run_current(session_key, run_generation)
