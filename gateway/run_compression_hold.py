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

For an in-place attempt that attested its captured watermark in this process
(``agent.compression_lock_attestation``), the budget is charged per attempt, not per turn. Every
other holder (rotating, watermark-less, another process's, unidentified) keeps the full per-turn
wait, because a turn released early can append rows that holder's commit would lose. Credit is
charged per compression attempt (its unique lock holder) and only for
time the lock was actually observed held by that holder: the gap between two consecutive reads in one
hold that both returned it (read durations themselves are not counted, so a stalled first read can
never charge its own latency, or a predecessor's hold, to the holder it finally returns). Turns
accumulate that observed time per holder; once it reaches the current budget, later turns proceed
at once on that same attempt instead of each waiting another full budget, and a partial total
shortens the next turn's wait by exactly what was already observed. Each turn's own wall-clock wait
stays capped at the budget. Credit releases a turn only if its holder is still attested after the
hold's last await; otherwise the turn keeps waiting to its original deadline. A displaced,
cancelled or settings-less hold commits nothing; a cleared lock drops the entry; an unknown read breaks continuity (spans already proven for the same holder
stay counted, the unobserved gap does not); a different holder replaces the entry. The
attempt keeps running and commits behind its watermark fence exactly as after the first expiry.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextvars import ContextVar
from typing import Any, NamedTuple

from agent.compression_lock_attestation import is_in_place_fenced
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


class _Observed(NamedTuple):
    """Lock time a session's turns observed one holder hold while a turn waited on it.

    ``seconds`` counts only spans proven held (no instant twice: every counted span ends by
    ``until``). ``pending_to`` > ``until`` is a waited tail after the last read that saw the holder;
    it counts once a later read sees the same holder again, proving it held throughout."""

    holder: str
    seconds: float
    until: float
    pending_to: float = 0.0


def _spent_ledger(runner: Any) -> dict:
    """``session_key -> _Observed`` for the newest holder a hold observed (bounded)."""
    ledger = getattr(runner, "_compression_hold_spent", None)
    if not isinstance(ledger, dict):
        ledger = {}
        runner._compression_hold_spent = ledger
    return ledger


def _entry(runner: Any, session_key: str, holder: str) -> _Observed | None:
    entry = _spent_ledger(runner).get(session_key)
    return entry if isinstance(entry, _Observed) and entry.holder == holder else None


def _with_span(entry: _Observed | None, holder: str, start: float, end: float) -> _Observed:
    """``entry`` plus the proven-held span [start, end]; only the part after ``entry.until`` is new."""
    if entry is None:
        return _Observed(holder, max(0.0, end - start), max(start, end))
    fresh = max(0.0, end - max(start, entry.until))
    return entry._replace(seconds=entry.seconds + fresh, until=max(entry.until, end))


def _confirm_pending(runner: Any, session_key: str, holder: str, read_started: float) -> None:
    """A read starting at ``read_started`` saw ``holder``: an earlier waited tail up to then is proven."""
    entry = _entry(runner, session_key, holder)
    if entry is None or entry.pending_to <= entry.until:
        return
    upto = min(entry.pending_to, read_started)
    confirmed = _with_span(entry, holder, entry.until, upto)
    if upto >= entry.pending_to:
        confirmed = confirmed._replace(pending_to=0.0)
    bounded_put(_spent_ledger(runner), session_key, confirmed, _SPENT_LEDGER_MAX)


def note_turn_hold_observed(runner: Any, session_key: str, holder: Any, start: Any, end: float) -> None:
    """Charge ``holder`` for [start, end], a span a turn waited while it held the lock."""
    if not session_key or not is_in_place_fenced(holder):
        return
    if not isinstance(start, (int, float)) or isinstance(start, bool) or start >= end:
        return
    span = _with_span(_entry(runner, session_key, holder), holder, float(start), end)
    bounded_put(_spent_ledger(runner), session_key, span, _SPENT_LEDGER_MAX)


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
    # This hold's run of reads behind one holder: [holder, end of its first read, start of its
    # latest read]. A unique holder seen in both reads held the lock between them; time before the
    # first read returned it (including that read's own latency) is never counted.
    run: list = [None, 0.0, 0.0]
    # Spans of run[0] proven before an unknown read broke the run; ``broken`` while no read has
    # seen run[0] since. The unobserved gap is never counted, and a different holder discards them.
    spans: list = []
    broken = False

    def budget() -> float | None:
        return settings.result() if settings.done() else None

    def charged() -> float:
        # Early release needs the current holder positively identified: while broken, the lock may
        # have passed to another attempt, so proven spans stay recorded but authorize nothing. Only
        # an attested in-place, watermark-fenced attempt keeps a turn released early: any other
        # holder may drop rows appended before it commits, so its turns each wait the full budget.
        return observed().seconds if not broken and is_in_place_fenced(run[0]) else 0.0

    def observed() -> _Observed:
        entry = _entry(runner, session_key, run[0])
        for start, end in spans:
            entry = _with_span(entry, run[0], start, end)
        return _with_span(entry, run[0], run[1], run[2])

    async def wait_until_clear():
        nonlocal held, broken
        while True:
            limit = budget()
            before = time.monotonic()
            active, seen = await _probe_lock(runner, session_key)
            after = time.monotonic()
            if not active:
                return None
            if not held:
                held = True
                logger.info("Holding new turn for compression (session=%s)", hash_for_log(session_key))
            if seen is None:
                broken = run[0] is not None  # unreadable: no span crosses this read
            elif seen == run[0] and not broken:
                run[2] = before
            elif seen == run[0]:
                spans.append((run[1], run[2]))
                run[1:] = [after, after]
                broken = False
            else:
                _confirm_pending(runner, session_key, seen, before)
                spans.clear()
                run[:] = [seen, after, after]
                broken = False
            # Only a probe started with the budget known may release a turn early. If
            # settings arrived during a read or between polls, recheck the holder.
            if limit is None:
                if not settings.done():
                    await asyncio.wait({settings}, timeout=_POLL_SECONDS)
            else:
                deficit = limit - charged()
                if deficit <= 0:
                    return _SPENT
                await asyncio.sleep(min(_POLL_SECONDS, deficit))
            if not runner._is_session_run_current(session_key, run_generation):
                return None

    # Poll the lock independently: a clear result needs no settings, and a held
    # or unanswered lock must not expire on a guessed deadline while settings are still loading.
    # The probe starts first: its first read must be in flight (so cancellation reaches it) before a
    # failed settings read can surface, never skipped by it.
    probe = asyncio.create_task(wait_until_clear())
    settings = asyncio.create_task(read_hold_budget(runner))
    timeout = _POLL_SECONDS
    while True:
        commit, spent = False, None  # spent: the budget the probe found already observed
        try:
            while True:
                pending = {probe} if settings.done() else {probe, settings}
                await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                limit = budget()
                if not runner._is_session_run_current(session_key, run_generation):
                    logger.info("Held turn displaced during compression (session=%s)", hash_for_log(session_key))
                    return False
                if probe.done() and probe.result() is not _SPENT:
                    _spent_ledger(runner).pop(session_key, None)  # lock clear: no attempt left to charge
                    if held:
                        logger.info("Compression finished after %.1fs (session=%s)", time.monotonic() - started,
                                    hash_for_log(session_key))
                    break
                timeout = _POLL_SECONDS
                if limit is not None:
                    if probe.done():
                        commit, spent = True, limit
                        break
                    remaining = limit - (time.monotonic() - started)
                    if remaining <= 0:
                        logger.info("Compression hold reached %.1fs (session=%s)", limit,
                                    hash_for_log(session_key))
                        commit = True
                        break
                    timeout = min(timeout, remaining)
        finally:
            settings.cancel()
            probe.cancel()
            await asyncio.gather(settings, probe, return_exceptions=True)
        finished = time.monotonic()
        # A stop can also arrive while cancelled reads unwind.
        current = runner._is_session_run_current(session_key, run_generation)
        # Credit releases the turn only if its holder is still attested now, with no await left
        # before the return: the holder withdraws before it deletes its lock row, and its attestation
        # lapses before that row's first expiry, so a successor that acquired (or reclaimed by TTL)
        # after the probe decided, or during cleanup, never inherits this credit.
        if spent is None or not current or spent - charged() <= 0:
            break
        logger.info("Compression wait credit lost its holder before release; holding (session=%s)",
                    hash_for_log(session_key))
        probe = asyncio.create_task(wait_until_clear())
        timeout = max(0.0, min(_POLL_SECONDS, spent - (finished - started)))  # same deadline as before
    if spent is not None and current:
        logger.info("Compression hold budget already observed behind this attempt; proceeding "
                    "(session=%s)", hash_for_log(session_key))
    if commit and current and is_in_place_fenced(run[0]):
        # Counted: the proven span. Pending: the waited tail after the last read, proven only if a
        # later read sees this holder again. A displaced or cancelled hold commits nothing.
        # After an unknown last read the tail is unobserved, so nothing is pending.
        span = observed()._replace(pending_to=0.0 if broken else finished)
        bounded_put(_spent_ledger(runner), session_key, span, _SPENT_LEDGER_MAX)
    return current
