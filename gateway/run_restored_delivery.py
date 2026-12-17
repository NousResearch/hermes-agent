"""Candidate selection for resumed sessions, including Relay fronted platforms."""
import logging
from typing import Any, Iterator, Optional

from gateway.config import Platform

logger = logging.getLogger("gateway.run")


def resume_pending_candidates(runner: Any, platform: Optional[Platform] = None) -> Optional[list]:
    """Snapshot pending entries unless enumeration fails or the boot loop breaker trips."""
    relay = runner._primary_adapters().get(Platform.RELAY) if platform == Platform.RELAY else None
    fronts = getattr(relay, "fronts_platform", None)
    try:
        runner.session_store._ensure_loaded()
        from gateway.delivery_ledger import ledger_enabled, pending_resume_sessions
        # A saved reply still owed for a session means its turn was answered: recovery delivers
        # that reply, and a resume here would generate a second one.
        owed = pending_resume_sessions() if ledger_enabled() else set()
        with runner.session_store._lock:
            candidates = [
                entry for entry in runner.session_store._entries.values()
                if entry.resume_pending
                and not entry.suspended
                and entry.origin is not None
                and entry.resume_reason in runner._AUTO_RESUME_REASONS
                and (platform is None or entry.origin.platform == platform
                     or (callable(fronts) and fronts(entry.origin.platform)))
                and entry.session_key not in owed
            ]
    except Exception as exc:
        logger.warning("Failed to enumerate resume-pending sessions: %s", exc, exc_info=True)
        return None
    # Only boots with interrupted sessions count; a tripped boot still serves inbound. One process
    # is one boot: adapter reconnects and later platforms reuse its verdict instead of each
    # recording another boot and tripping the breaker on themselves.
    if candidates:
        tripped = runner.__dict__.get("_restart_loop_tripped")
        if tripped is None:
            try:
                from gateway import restart_loop_guard as guard
                max_restarts, window, max_gap = runner._restart_loop_guard_config()
                tripped = guard.check_and_record(max_restarts, window, max_gap_seconds=max_gap)
            except Exception as exc:
                logger.debug("Restart-loop guard check skipped: %s", exc, exc_info=True)
                tripped = False
            runner._restart_loop_tripped = tripped
        if tripped:
            return None
    return candidates


def resume_interruption_token(entry: Any) -> tuple:
    """Identity of one restart interruption: scheduling claims it, dispatch re-checks it."""
    return entry.session_id, entry.last_resume_marked_at or entry.updated_at


def unclaimed_interruptions(runner: Any, candidates: list) -> Iterator[tuple]:
    """``(entry, token)`` of each candidate whose interruption this process has not resumed yet.

    ``resume_pending`` outlives a failed resume, so each adapter reconnect would otherwise replay
    it; a new interruption moves the marker."""
    claims = runner.__dict__.get("_resume_interruption_claims", {})
    for entry in candidates:
        token = resume_interruption_token(entry)
        if claims.get(entry.session_key) != token:
            yield entry, token


def claim_interruption(runner: Any, entry: Any, token: tuple) -> None:
    runner.__dict__.setdefault("_resume_interruption_claims", {})[entry.session_key] = token


def startup_resume_superseded(runner: Any, event: Any, session_key: str) -> bool:
    """True when a scheduled startup resume is no longer current (scheduling and dispatch are
    separate event-loop turns): the entry left ``resume_pending``, was suspended or replaced, a
    human message for it is queued behind the restore gate, or the slot no longer holds our
    pending sentinel."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    token = (event.metadata or {}).get("resume_interruption")
    if token is None:
        return False
    store = runner.session_store
    store._ensure_loaded()
    with store._lock:
        entry = store._entries.get(session_key)
        current = resume_interruption_token(entry) if entry is not None else None
        valid = bool(entry and entry.resume_pending and not entry.suspended)
    human_waiting = any(
        not queued.internal and runner._session_key_for_source(queued.source) == session_key
        for queued in getattr(runner, "_startup_restore_queue", ())
    )
    state = runner._peek_session_state(session_key)
    ours = bool(state) and state.turn.agent is _AGENT_PENDING_SENTINEL
    if valid and current == token and not human_waiting and ours:
        return False
    logger.info(
        "Skipping superseded startup resume for %s (valid=%s same_interruption=%s human_waiting=%s "
        "slot_ours=%s)", session_key, valid, current == token, human_waiting, ours,
    )
    return True
