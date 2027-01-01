"""One stall, one strike: the timeout record the host and a cancelled compression worker share.

Host timeout record vs the cancelled worker's rollback. The host gives up on a pre-commit worker without always
joining it (the idle-stall branch never waits; the ceiling branch orphans a worker that outlives its grace), then
records the timeout strike and cooldown. The worker's later rollback restores a snapshot taken BEFORE that
record, which used to erase it. Both writes now run under the compressor's serial lock, and the host stamps its
record with the generation that owned the compressor at the time. A rollback by that same generation re-applies
the record after restoring, so the result is the one a joined worker gives (rollback first, record second)
whichever thread gets there first. A newer attempt's snapshot already holds the record and skips the replay, and
a rollback that restored none of the ladder's fields (an engine whose state lives elsewhere) erased nothing to redo.

One stall, one strike. With the idle watchdog on, the unwinding worker also re-arms its own ``stall_interrupted``
backoff once the idle window has elapsed. The host and the worker see the same stall, so whichever records first
stamps the attempt's generation and the other skips its strike: the worker after a rollback that replayed the
host's record, and the host after a worker that rolled back and recorded before it.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Collection
from typing import Any, Optional

from agent.compaction.attempt import (
    _COMPRESSOR_ATTEMPT_LOCK,
    _COMPRESSOR_COOLDOWN_STATE_FIELDS,
    _attempt_slots,
    _compressor_attempt_serial_lock,
    _entry_generation,
)

logger = logging.getLogger("agent.compaction.attempt")

# What ``record_timeout_failure`` writes: a rollback restoring any of these erased a host timeout record.
_TIMEOUT_LADDER_FIELDS = frozenset((*_COMPRESSOR_COOLDOWN_STATE_FIELDS, "_consecutive_timeout_failures"))


def _stall_already_counted(compressor: Any, generation: Optional[int]) -> bool:
    """True when a strike is already stamped for *generation*'s stall. Caller holds the compressor's serial lock."""
    if not generation:
        return False
    with _COMPRESSOR_ATTEMPT_LOCK:
        slots = _attempt_slots(compressor)
        stamp = slots._compression_stall_timeout_record if slots is not None else None
    return stamp is not None and stamp[0] == generation


def _stamp_stall_timeout_record(compressor: Any, generation: int, error: str, failure_kind: str) -> None:
    with _COMPRESSOR_ATTEMPT_LOCK:
        slots = _attempt_slots(compressor)
        if slots is not None:
            with contextlib.suppress(Exception):
                slots._compression_stall_timeout_record = (generation, error, failure_kind)


def _record_host_timeout_failure(compressor: Any, error: str, failure_kind: str) -> None:
    """Record a host-detected compression timeout through *compressor*'s ``record_timeout_failure`` so the owning
    attempt's rollback keeps it. Skipped when that attempt's worker already counted the stall. An exception from
    the engine propagates and nothing is stamped."""
    with _compressor_attempt_serial_lock(compressor):
        with _COMPRESSOR_ATTEMPT_LOCK:
            generation = _entry_generation(compressor)
        if _stall_already_counted(compressor, generation):
            logger.info("Host compression timeout already counted by the cancelled worker (generation %s)", generation)
            return
        compressor.record_timeout_failure(error, failure_kind=failure_kind)
        _stamp_stall_timeout_record(compressor, generation, error, failure_kind)


def _record_worker_stall_failure(
    compressor: Any, error: str, failure_kind: str, attempt_generation: Optional[int],
) -> bool:
    """Record the cancelled worker's own stall backoff after its rollback, unless the host already counted this
    attempt's stall (its record survived the rollback by replay). Returns False when skipped for that reason. An
    exception from the engine propagates and nothing is stamped."""
    with _compressor_attempt_serial_lock(compressor):
        if _stall_already_counted(compressor, attempt_generation):
            return False
        compressor.record_timeout_failure(error, failure_kind=failure_kind)
        if attempt_generation:
            _stamp_stall_timeout_record(compressor, attempt_generation, error, failure_kind)
        return True


def _replay_stall_timeout_record(
    compressor: Any, attempt_generation: Optional[int], restored: Collection[str],
) -> None:
    """Re-apply the stall's timeout record after *attempt_generation*'s rollback put the *restored* fields back, when
    it was stamped while that generation owned the compressor. Caller holds the compressor's serial lock."""
    if not attempt_generation or _TIMEOUT_LADDER_FIELDS.isdisjoint(restored):
        return
    with _COMPRESSOR_ATTEMPT_LOCK:
        slots = _attempt_slots(compressor)
        stamp = slots._compression_stall_timeout_record if slots is not None else None
    if stamp is None or stamp[0] != attempt_generation:
        return
    _generation, error, failure_kind = stamp
    try:
        compressor.record_timeout_failure(error, failure_kind=failure_kind)
    except Exception:
        logger.warning("Re-applying the stall's compression timeout record after rollback failed", exc_info=True)
