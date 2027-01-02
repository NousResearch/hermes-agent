"""What a compaction attempt that spliced a prepared summary owes that summary once its commit succeeded or was refused.

Nothing first-party is imported at load: a process updated in place may hold an older copy of every module that existed before this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.conversation_compression import _Attempt, _CommitOutcome


def _builtin(compressor: Any) -> Optional[ContextCompressor]:
    from agent.compaction.context_compressor import ContextCompressor

    return compressor if isinstance(compressor, ContextCompressor) else None


def settle_prepared(attempt: _Attempt, compressor: Any, commit: _CommitOutcome, *, deferred: bool) -> None:
    """The commit ran: a rolled back one keeps the spliced summary for a retry, an in-memory one used it up (a stored
    one says so through its boundary notification)."""
    if commit.rolled_back:
        restore_prepared_head(attempt, compressor)
    elif commit.split_status == "not_applicable" and not deferred:
        builtin = _builtin(compressor)
        if builtin is not None and builtin.prepared_compaction is not None:
            builtin.prepared_compaction.consumed()


def restore_prepared_head(attempt: _Attempt, compressor: Any, *, would_grow: bool = False) -> None:
    """A refused splice must not decay ``protect_first_n`` on retry. Keep the refusal's telemetry and backoff."""
    from agent.compaction.attempt import _compressor_attempt_is_current, _compressor_attempt_serial_lock
    from agent.compaction.conversation_compression import _restore_compression_count

    builtin = _builtin(compressor)
    state = builtin.prepared_compaction if builtin is not None else None
    if builtin is None or state is None or state.spliced_attempt_id != attempt.seed["attempt_id"]:
        return
    with _compressor_attempt_serial_lock(compressor):
        if _compressor_attempt_is_current(compressor, attempt.generation):
            _restore_compression_count(compressor, attempt.snapshot)
            builtin._previous_summary = attempt.snapshot.get("_previous_summary")
            builtin._summary_has_user_turn = attempt.snapshot.get("_summary_has_user_turn")
            if would_grow:
                state.discard("splice grew transcript", "would_grow")
