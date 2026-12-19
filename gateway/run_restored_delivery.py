"""Candidate selection for resumed sessions, including Relay fronted platforms."""
import logging
from typing import Any, Optional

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
    # Only boots with interrupted sessions count; a tripped boot still serves inbound.
    if candidates:
        try:
            from gateway import restart_loop_guard as guard
            max_restarts, window, max_gap = runner._restart_loop_guard_config()
            if guard.check_and_record(max_restarts, window, max_gap_seconds=max_gap):
                return None
        except Exception as exc:
            logger.debug("Restart-loop guard check skipped: %s", exc, exc_info=True)
    return candidates


def resumable(runner: Any, entry: Any, window: float, *, recheck: bool = False) -> Optional[tuple]:
    """``(source, adapter)`` when *entry* may be auto-resumed now, else ``None``. *recheck*: a deferred
    pass re-reads the live entry first, since a turn may have answered (or a /new replaced) it meanwhile."""
    from gateway.run import _is_fresh_gateway_interruption
    from gateway.session_authorities import all_authorities, holds_admission
    if recheck:
        with runner.session_store._lock:
            live = runner.session_store._entries.get(entry.session_key)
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
