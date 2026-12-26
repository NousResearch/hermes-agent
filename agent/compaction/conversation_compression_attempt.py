"""Compressor attempt ownership, snapshot, and stale-attempt guards for ``agent/compaction/``."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import logging
import threading
from typing import Any, Optional

from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.compaction.conversation_compression_store import _rollback_durable_cooldown

logger = logging.getLogger(__name__)

_COMPRESSOR_ATTEMPT_STATE_FIELDS = (
    "_previous_summary", "_summary_has_user_turn", "compression_count", "_last_compression_savings_pct",
    "_ineffective_compression_count", "_anti_thrash_recovery_deadline", "_fallback_compression_streak",
    "_verify_compaction_cleared_threshold", "_last_compression_made_progress", "_summary_failure_cooldown_until",
    "_cooldown_persist_failed", "_last_summary_error", "_consecutive_timeout_failures", "_consecutive_truncation_failures",
    "_last_summary_dropped_count",
    "_last_summary_fallback_used", "_last_compress_aborted", "_last_summary_auth_failure",
    "_last_summary_network_failure", "_last_summary_empty_content_failure", "_last_summary_truncated_failure",
    "_last_summary_overload_failure", "_last_summary_server_failure", "_consecutive_overload_aborts", "_last_summary_overload_degraded",
    "_last_aux_model_failure_error", "_last_aux_model_failure_model", "_last_aux_resolved_model",
    "_summary_model_fallen_back", "summary_model",
    "_last_compression_telemetry", "_active_compression_telemetry", "_compression_telemetry_seed",
    "_proactive_prune_rearm_tokens", "_proactive_prune_cold_credit",
)

_COMPRESSOR_COOLDOWN_STATE_FIELDS = ("_summary_failure_cooldown_until", "_last_summary_error", "_cooldown_persist_failed")


def _snapshot_compressor_attempt_state(compressor: Any) -> dict[str, Any]:
    """Copy only the mutable bookkeeping owned by one compression attempt.
    The allow-list avoids copying clients, DB handles, locks and plugin resources; missing fields are ignored
    so legacy/third-party compressors keep working."""
    try:
        values = vars(compressor)
    except TypeError:
        return {}
    selected = {name: values[name] for name in _COMPRESSOR_ATTEMPT_STATE_FIELDS if name in values}
    # Copy the collection as one object so aliases between fields (notably
    # _active_compression_telemetry and _last_compression_telemetry) survive.
    return copy.deepcopy(selected)


# Attempt ownership: stall-fallback detaches a timed-out worker and reuses the compressor, so its late unwind could
# restore a stale snapshot or clear the fallback's cancel check. Generation guards ATTRIBUTE writes; fence, COMMITs.

# --------------------------------------------------------------------------- Attempt ownership (#96634
# follow-up). The stall-fallback path deliberately DETACHES a timed-out primary worker (fence cancel wins;
# the future stays on the shared pool) and immediately starts a fallback attempt against the SAME
# ContextCompressor. Two races follow from that overlap: 1. The late primary's unwind still calls
# _restore_compressor_attempt_state with the PRIMARY's pre-attempt snapshot. Landing after the fallback's
# commit, it rolls _previous_summary / cooldown / provenance / telemetry back to pre-primary values —
# silently discarding fallback-owned state. 2. _compression_cancelled_check is one shared attribute: the
# late primary's ``finally`` clears the callback the fallback just installed, so the fallback's F4
# cancellation consult reads None. Both are fixed with a monotonic per-compressor attempt generation,
# claimed under one module lock. Restores and callback set/clear are keyed to the claiming generation and
# no-op when a newer attempt owns the compressor. The commit fence still owns COMMIT admission; the
# generation owns compressor-ATTRIBUTE writes — two different boundaries.
# ---------------------------------------------------------------------------
_COMPRESSOR_ATTEMPT_LOCK = threading.Lock()

# The calling attempt's generation rides a ContextVar (not a compressor attribute) so compressor code
# deep in the call stack can tell ITS OWN attempt apart from whichever attempt currently owns the
# compressor. A shared attribute can only answer "who owns now", never "am I stale". Set/reset inside
# _run_summary_dispatch around compress_fn, which always runs in the calling attempt's own thread, so
# worker and fallback threads each see their own generation. Callers outside the dispatch machinery
# (manual compress, legacy paths) read None and keep unguarded historical behavior.
_COMPRESSOR_ATTEMPT_GENERATION: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "hermes_compressor_attempt_generation", default=None
)


def _compressor_attempt_serial_lock(compressor: Any) -> Any:
    """Per-compressor lock serializing the durable cooldown rollback against claims. The process-wide
    claim lock must stay cheap (every compressor in a gateway shares it), so the slow SQLite write in
    ``_restore_compressor_attempt_state`` is fenced by THIS lock instead; ``_claim_compressor_attempt``
    takes it first so a claim on that compressor waits for the restore while other compressors proceed.
    A slotted/frozen compressor that cannot hold the attribute gets a no-op (its guard is off anyway)."""
    with _COMPRESSOR_ATTEMPT_LOCK:
        lock = getattr(compressor, "_compression_attempt_serial_lock", None)
        if lock is None:
            lock = threading.Lock()
            try:
                compressor._compression_attempt_serial_lock = lock
            except Exception:
                return contextlib.nullcontext()
        return lock


def _claim_compressor_attempt(compressor: Any) -> int:
    """Claim the compressor for a new attempt; return its monotonic generation id.
    Restores or cancelled-check mutations stamped with an OLDER generation no-op, so a detached late attempt
    cannot clobber its successor's state."""
    with _compressor_attempt_serial_lock(compressor), _COMPRESSOR_ATTEMPT_LOCK:
        generation = int(getattr(compressor, "_compression_attempt_generation", 0) or 0) + 1
        try:
            compressor._compression_attempt_generation = generation
        except Exception:
            return 0  # slotted/frozen compressor: gen 0 disables the guard (per-instance, so never mixed)
        return generation


def _compressor_attempt_is_current(compressor: Any, generation: int) -> bool:
    """True when *generation* still owns the compressor (or guard disabled)."""
    if not generation:
        return True
    with _COMPRESSOR_ATTEMPT_LOCK:
        return int(getattr(compressor, "_compression_attempt_generation", 0) or 0) == generation


def _mark_compressor_working_attempt(compressor: Any, generation: int) -> None:
    """Publish the generation of the attempt that is ACTUALLY running summary work.

    The entry claim is taken before the breaker gates and the per-session lock, so no-op
    entries (lock sit-outs, transient gates) bump ``_compression_attempt_generation``
    without doing any work. Candidate supersession must key on this separate marker,
    published only when the summary dispatch begins, or those no-op claims discard a
    completed candidate and compression livelocks. Slotted/frozen compressors that
    cannot hold the attribute keep the entry-generation check as a conservative fallback.
    """
    with _COMPRESSOR_ATTEMPT_LOCK:
        with contextlib.suppress(Exception):
            compressor._compression_working_attempt_generation = generation


def _raise_if_stale_attempt(compressor: Any) -> None:
    """Unwind the CALLING attempt (its generation rides the ContextVar) as a cancellation when a newer
    attempt has since begun summary work on *compressor*, so none of the shared-state writes that
    follow the call site can land."""
    if not _caller_attempt_is_current(compressor):
        raise AuxiliaryExplicitCancellation()


def _caller_attempt_is_current(compressor: Any) -> bool:
    """Working-attempt check for the calling attempt's own generation (ContextVar; None → unguarded)."""
    return _working_attempt_is_current(compressor, _COMPRESSOR_ATTEMPT_GENERATION.get())


def _working_attempt_is_current(compressor: Any, generation: Any) -> bool:
    """True when *generation* is still the last attempt that began summary work.

    Without a published marker (attribute-less compressor, or the attempt never reached
    dispatch) supersession falls back to the entry-generation ownership check; a compressor
    that no attempt has ever claimed cannot have been superseded."""
    if not generation:
        return True
    with _COMPRESSOR_ATTEMPT_LOCK:
        marker = getattr(compressor, "_compression_working_attempt_generation", None)
        if marker is None:
            entry_generation = int(getattr(compressor, "_compression_attempt_generation", 0) or 0)
            return not entry_generation or entry_generation == generation
        return int(marker) == int(generation)


def _install_compression_cancelled_check(compressor: Any, check: Any, generation: int) -> None:
    """Install the F4 cancellation consult, stamped with its owner attempt."""
    with _COMPRESSOR_ATTEMPT_LOCK:
        with contextlib.suppress(Exception):
            compressor._compression_cancelled_check = check
            compressor._compression_cancelled_check_owner = generation


def _clear_compression_cancelled_check_if_owner(compressor: Any, generation: int) -> bool:
    """Clear the cancellation consult only when *generation* installed it.
    Prevents a detached late primary from tearing down a newer fallback's callback. Returns True when cleared."""
    with _COMPRESSOR_ATTEMPT_LOCK:
        owner = getattr(compressor, "_compression_cancelled_check_owner", None)
        if owner is not None and generation and owner != generation:
            return False
        with contextlib.suppress(Exception):
            compressor._compression_cancelled_check = None
            compressor._compression_cancelled_check_owner = None
        return True


def _restore_compressor_attempt_state(
    compressor: Any, snapshot: dict[str, Any], *, durable_cooldown_authoritative: Optional[bool] = None,
    durable_cooldown_state: Optional[dict[str, Any]] = None, attempt_generation: Optional[int] = None,
) -> None:
    """Restore the per-attempt snapshot after a pre-commit hard cancel.
    A restore stamped with a stale ``attempt_generation`` no-ops so a timed-out primary's late unwind cannot
    roll back state owned by the fallback attempt.

    ``attempt_generation`` (when provided) is the claim the calling attempt took via
    :func:`_claim_compressor_attempt`. See #96634.
    """
    if attempt_generation is not None and not _compressor_attempt_is_current(compressor, attempt_generation):
        logger.warning(
            "Skipping stale compressor attempt-state restore: attempt "
            "generation %s no longer owns the compressor (current: %s). A newer (stall-fallback) attempt's state is preserved.",
            attempt_generation, getattr(compressor, "_compression_attempt_generation", None),
        )
        return
    restored = copy.deepcopy(snapshot)
    # Re-validate AND run the durable rollback under this compressor's serial lock: the slow DB
    # write used to sit between the first ownership check and this re-check, so a fallback
    # claiming mid-restore could have its freshly written cooldown row overwritten by this
    # attempt's stale snapshot row. _claim_compressor_attempt takes the same per-compressor
    # lock, so the write is serialized against claims on THIS compressor without stalling
    # every other compressor behind the process-wide claim lock. The row still lands BEFORE
    # the in-memory restore so the next refresh cannot overwrite the rollback.
    with _compressor_attempt_serial_lock(compressor):
        with _COMPRESSOR_ATTEMPT_LOCK:
            lost = attempt_generation and int(getattr(compressor, "_compression_attempt_generation", 0) or 0) != attempt_generation
        if lost:
            logger.warning(
                "Skipping stale compressor attempt-state restore at write "
                "time: attempt generation %s lost the compressor mid-restore.", attempt_generation,
            )
            return
        # Success clears the durable cooldown pre-commit; recreate/clear that row BEFORE
        # restoring in-memory values or the next refresh overwrites the rollback. Never
        # turn unknown durable state / unpersisted local cooldowns into DB writes.
        if (
            "_summary_failure_cooldown_until" in snapshot
            and durable_cooldown_authoritative is not False
            and (durable_cooldown_authoritative is True or not bool(snapshot.get("_cooldown_persist_failed", False)))
        ):
            _rollback_durable_cooldown(compressor, snapshot, durable_cooldown_authoritative, durable_cooldown_state)
        for name, value in restored.items():
            setattr(compressor, name, value)

