"""Hold a fresh turn behind a context compression that is still committing (#134239).

A compression can outlive the turn that started it, so a message arriving right after the turn
ended finds the session idle while the compression lock is still held. Started at once, that turn
loads the transcript the compression is about to replace, and its own compression later commits
that pre-commit snapshot. The running-session path already demotes for this (#56391); the
fresh-turn path waits here, up to the same turn-hold budget hygiene uses for its own compression
(``compression.hygiene_max_turn_hold_seconds``), so a compression that commits inside the budget
is the history the turn loads. Past the budget the turn proceeds as documented: the compression's
watermark-fenced commit keeps the turn's rows as concurrent tail. Until settings arrive, a
held or unanswered lock waits for a clear reading or displacement, not a guessed deadline.

The budget is charged per compression attempt (its unique lock holder), not per turn: once one
turn has waited out the full budget behind an attempt (here or in the hygiene turn-hold), later
turns proceed at once on that same attempt instead of each waiting another full budget. Only a
hold that actually ran to the budget behind one known holder charges it; a displaced, cleared,
holder-changing or unreadable hold charges nothing. The attempt keeps running and commits behind
its watermark fence exactly as after the first expiry.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextvars import ContextVar
from typing import Any

from gateway.platforms.helpers import bounded_put, hash_for_log
from gateway.turn_setup_io import DECISION_PROBE, read_hold_budget

logger = logging.getLogger(__name__)

# Matches the hygiene inline wait's short poll: a /stop is never stuck behind a long sleep.
_POLL_SECONDS = 0.25
_DECISION_TIMEOUT_SECONDS = 1.0
_SPENT_LEDGER_MAX = 512
_SPENT = object()
# Set by the hold around each lock probe; the runner's probe stores the holder string it read, so
# the hold learns the attempt's identity from the same read that reported the lock held.
_OBSERVED_HOLDER: ContextVar[list | None] = ContextVar("observed_compression_lock_holder", default=None)


def observe_lock_holder(holder: str) -> None:
    """Record the holder the current lock probe read (no-op outside a hold)."""
    sink = _OBSERVED_HOLDER.get()
    if sink is not None:
        sink[0] = holder


def _spent_ledger(runner: Any) -> dict:
    """``session_key -> lock holder`` of the attempt a turn already waited out in full."""
    ledger = getattr(runner, "_compression_hold_spent", None)
    if not isinstance(ledger, dict):
        ledger = {}
        runner._compression_hold_spent = ledger
    return ledger


def note_turn_hold_spent(runner: Any, session_key: str, holder: Any) -> None:
    """Mark ``holder``'s attempt as having held one turn for the whole budget."""
    if not session_key or not isinstance(holder, str) or not holder:
        return
    bounded_put(_spent_ledger(runner), session_key, holder, _SPENT_LEDGER_MAX)


async def _probe_lock(runner: Any, session_key: str) -> tuple[bool, str | None]:
    """One lock read: (held, holder). Holder is None when unknown (error, stub probe)."""
    sink: list = [None]
    token = _OBSERVED_HOLDER.set(sink)
    try:
        active = await runner._session_has_compression_in_flight(session_key)
    finally:
        _OBSERVED_HOLDER.reset(token)
    return bool(active), sink[0]


async def compression_active_for_decision(runner: Any, session_key: str) -> bool | None:
    """Only False permits interruption or hygiene. None means a timeout, not a confirmed lock."""
    token = DECISION_PROBE.set(True)
    try:
        async with asyncio.timeout(_DECISION_TIMEOUT_SECONDS):
            return await runner._session_has_compression_in_flight(session_key)
    except TimeoutError:
        logger.warning("Compression check timed out; assuming active (session=%s)", hash_for_log(session_key))
        return None
    finally:
        DECISION_PROBE.reset(token)


async def hold_for_inflight_compression(runner: Any, session_key: str, run_generation: int) -> bool:
    """Wait while another compression holds this session's lock; False when /stop or /new
    displaced the turn during the wait (the caller drops it), True to start the turn."""
    started = time.monotonic()
    held = False
    holder: str | None = None  # the one attempt this hold waited on; None = unknown or mixed

    async def wait_until_clear():
        nonlocal held, holder
        while True:
            active, seen = await _probe_lock(runner, session_key)
            if not active:
                return None
            if not held:
                held = True
                holder = seen
                if seen is not None and _spent_ledger(runner).get(session_key) == seen:
                    return _SPENT  # this attempt already held a turn for the whole budget
                logger.info("Holding new turn for compression (session=%s)", hash_for_log(session_key))
            elif seen != holder:
                holder = None  # a different (or unreadable) attempt: this hold charges nobody
            await asyncio.sleep(_POLL_SECONDS)
            if not runner._is_session_run_current(session_key, run_generation):
                return None

    # Poll the lock independently: a clear result needs no settings, and a held
    # or unanswered lock must not expire on a guessed deadline while settings are still loading.
    probe = asyncio.create_task(wait_until_clear())
    settings = asyncio.create_task(read_hold_budget(runner))
    timeout = _POLL_SECONDS
    try:
        while True:
            pending = {probe} if settings.done() else {probe, settings}
            await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            limit = settings.result() if settings.done() else None
            if not runner._is_session_run_current(session_key, run_generation):
                logger.info("Held turn displaced during compression (session=%s)", hash_for_log(session_key))
                return False
            if probe.done():
                if probe.result() is _SPENT:
                    logger.info("Compression hold already spent by this attempt; proceeding (session=%s)",
                                hash_for_log(session_key))
                    break
                _spent_ledger(runner).pop(session_key, None)  # lock clear: no attempt left to charge
                if held:
                    logger.info("Compression finished after %.1fs (session=%s)", time.monotonic() - started,
                                hash_for_log(session_key))
                break
            timeout = _POLL_SECONDS
            if limit is not None:
                remaining = limit - (time.monotonic() - started)
                if remaining <= 0:
                    logger.info("Compression hold reached %.1fs (session=%s)", limit,
                                hash_for_log(session_key))
                    note_turn_hold_spent(runner, session_key, holder)
                    break
                timeout = min(timeout, remaining)
    finally:
        settings.cancel()
        probe.cancel()
        await asyncio.gather(settings, probe, return_exceptions=True)
    # A stop can also arrive while cancelled reads unwind.
    return runner._is_session_run_current(session_key, run_generation)
