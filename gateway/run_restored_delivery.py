"""Candidate selection for resumed sessions, including Relay fronted platforms."""
import asyncio
import logging
from typing import Any, Optional

from gateway.config import Platform
from gateway.session_compression_pause import is_paused

logger = logging.getLogger("gateway.run")


async def boot_owes_a_message(runner: Any) -> bool:
    """Whether the start is about to message a chat: a /restart answer, a reply it still owes, a chat to resume,
    a message queued while the platforms connected, or the state.db warning. Only such a start gives fresh
    adapters a moment first. Read-only: a claim spends one of a reply's few attempts, so a start stopped during
    that moment must not have claimed yet. Errs towards True: an extra second, never a lost thread."""
    from gateway.delivery_ledger import ledger_enabled, pending_resume_sessions
    from gateway.run import _restart_notification_pending
    if (_restart_notification_pending() or getattr(runner, "_startup_restore_queue", None)
            or getattr(runner, "_session_db_init_error", None)):
        return True
    try:
        if await asyncio.to_thread(lambda: ledger_enabled() and bool(pending_resume_sessions())):
            return True
        store = runner.session_store
        store._ensure_loaded()
        with store._lock:
            return any(entry.resume_pending and not entry.suspended for entry in store._entries.values())
    except Exception:  # health: allow BLE001 -- the claim and resume_pending_candidates report the same failure next
        return True


def answers_interrupted_turn(store: Any, session_key: str, held_since: Optional[float]) -> bool:
    """Whether an owed reply answers the session's interrupted turn. Only one that waited for its contact
    (``held_since``, its creation time) can be older; without a recorded turn start every reply counts."""
    entry = store.lookup_by_session_key(session_key) if held_since is not None and store is not None else None
    started = getattr(entry, "resume_turn_started_at", None)
    return started is None or held_since is None or held_since >= started.timestamp()


def resume_pending_candidates(runner: Any, platform: Optional[Platform] = None) -> Optional[list]:
    """Snapshot pending entries unless enumeration fails or the boot loop breaker trips."""
    relay = runner._primary_adapters().get(Platform.RELAY) if platform == Platform.RELAY else None
    fronts = getattr(relay, "fronts_platform", None)
    try:
        runner.session_store._ensure_loaded()
        from gateway.delivery_ledger import ledger_enabled, pending_resume_sessions
        # A saved reply still owed for a session means its turn was answered: recovery delivers
        # that reply, and a resume here would generate a second one.
        with runner.session_store._lock:
            turn_starts = {key: entry.resume_turn_started_at.timestamp() for key, entry in
                           runner.session_store._entries.items() if entry.resume_turn_started_at}
        owed = pending_resume_sessions(turn_starts) if ledger_enabled() else set()
        with runner.session_store._lock:
            candidates = [
                entry for entry in runner.session_store._entries.values()
                if entry.resume_pending
                and not entry.suspended
                and not is_paused(entry)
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


def resumable(runner: Any, entry: Any, window: float, *, recheck: bool = False) -> Optional[tuple]:
    """``(source, adapter)`` when *entry* may be auto-resumed now, else ``None``. *recheck*: a deferred
    pass re-reads the live entry first, since a turn may have answered (or a /new replaced) it meanwhile."""
    from gateway.run import _is_fresh_gateway_interruption
    from gateway.session_authorities import all_authorities, holds_admission
    if recheck:
        live = runner.session_store.lookup_by_session_key(entry.session_key)
        if live is None or live.session_id != entry.session_id or not live.resume_pending or live.suspended:
            return None
    # Canonical admissions own restart decisions, including unknown pauses: legacy synthetic resume must
    # not race their restored FIFO.
    if any(holds_admission(authority, entry.session_id) for authority in all_authorities(runner)):
        return None
    # Epoch math: the marker was stamped naive-local by the previous process, possibly on the other side
    # of a DST change; wall-clock subtraction is off by the shift.
    if not _is_fresh_gateway_interruption(entry.last_resume_marked_at or entry.updated_at, window_secs=window):
        return None
    if runner._is_session_running(entry.session_key):  # already being resumed: no second turn
        return None
    source = runner._restored_source(entry)
    adapter = runner._delivery_adapter_for(source)
    if adapter is None:
        logger.debug("Skipping auto-resume for %s: adapter not ready for %s", entry.session_key,
                     getattr(source.platform, "value", source.platform))
        return None
    return source, adapter


def resume_interruption_token(entry: Any) -> tuple:
    """Identity of one restart interruption: scheduling claims it, dispatch re-checks it.
    Binds to the route entry's creation stamp (not ``session_id``) so compression rotation during
    a failed resume does not mint a fresh claim and replay on reconnect."""
    created = getattr(entry, "created_at", None)
    conv = created.isoformat() if created else entry.session_id
    return conv, entry.last_resume_marked_at or entry.updated_at


def startup_resume_superseded(runner: Any, event: Any, session_key: str) -> bool:
    """True when a scheduled startup resume is no longer current (scheduling and dispatch are
    separate event-loop turns): the entry left ``resume_pending``, was suspended or replaced, a
    canonical admission or queued human message superseded it, or the slot no longer holds our
    specific pending claim."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    from gateway.session_authorities import all_authorities, holds_admission
    meta = event.metadata or {}
    token = meta.get("resume_interruption")
    if token is None:
        return False
    expected_sid = meta.get("resume_session_id")
    claim_ts = meta.get("resume_claim_ts")
    store = runner.session_store
    with store._lock:
        entry = store._entries.get(session_key)
        current = resume_interruption_token(entry) if entry is not None else None
        same_sid = expected_sid is None or (entry is not None and entry.session_id == expected_sid)
        valid = bool(entry and entry.resume_pending and not entry.suspended and same_sid)
    admitted = bool(entry) and any(holds_admission(a, entry.session_id) for a in all_authorities(runner))
    auth_check = getattr(runner, "_is_user_authorized_for_source", None)
    human_waiting = any(
        not queued.internal
        and runner._session_key_for_source(queued.source) == session_key
        and (not callable(auth_check) or auth_check(queued.source))
        for queued in getattr(runner, "_startup_restore_queue", ())
    )
    state = runner._peek_session_state(session_key)
    ours = (
        bool(state)
        and state.turn.agent is _AGENT_PENDING_SENTINEL
        and (claim_ts is None or state.turn.started_ts == claim_ts)
    )
    if valid and current == token and not admitted and not human_waiting and ours:
        return False
    logger.info(
        "Skipping superseded startup resume for %s (valid=%s same_interruption=%s admitted=%s "
        "human_waiting=%s slot_ours=%s)", session_key, valid, current == token, admitted, human_waiting, ours,
    )
    return True
