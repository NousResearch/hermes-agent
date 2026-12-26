"""User-facing text for compression outcomes: manual /compress feedback and the automatic abort warning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

from agent.redact import redact_sensitive_text


@dataclass(frozen=True)
class CompressionOutcome:
    """What one attempt left in the chat, for the caller that reports it. ``compress_context`` keeps the latest on
    ``agent._last_compression_outcome`` (``None`` until an attempt reaches the summary phase): the returned list
    cannot tell, since a rotation may have swapped in a longer stored history, and the compressor's own fallback
    fields are cleared by the commit's session-end reset."""

    status: Literal["unchanged", "commit_failed", "committed"]
    fallback_used: bool = False
    dropped_count: Any = None
    failure_reason: Any = None
    saved_not_adopted: bool = False
    native_checkpoint: bool = False

    @classmethod
    def committed(cls, compressor: Any, phase: Any) -> CompressionOutcome:
        """The report of *compressor*'s candidate, read before the commit resets it. A feasibility skip chose
        the fallback on purpose, so it is not reported as a failed summary."""
        from agent.compaction.native_manual_compaction import has_new_native_compaction_checkpoint

        native_checkpoint = has_new_native_compaction_checkpoint(
            phase.messages_before_compression or phase.messages, phase.compressed,
        )
        return cls("committed", getattr(compressor, "_last_summary_fallback_used", False) is True
                   and getattr(compressor, "_last_feasibility_skip", False) is not True,
                   getattr(compressor, "_last_summary_dropped_count", None),
                   getattr(compressor, "_last_summary_error", None),
                   native_checkpoint=native_checkpoint)


def describe_compression_lock_skip(lock_signal: Any) -> str:
    """User-facing text for a manual /compress skipped by the compression lock.

    ``lock_signal`` is a holder string when another compressor CONFIRMED holds
    the lock, else ``True``/``None``. A failed acquire is NOT proof another
    compression is running (``try_acquire_compression_lock`` swallows
    ``sqlite3.Error``), so the two cases are worded differently.
    """
    if isinstance(lock_signal, str) and lock_signal.strip():
        return (
            f"⏳ Compression already in progress for this session "
            f"(holder: {lock_signal}). Please wait for it to finish."
        )
    return (
        "⏳ Compression skipped: could not acquire this session's compression lock. Another compression may "
        "still be running, or the lock check failed — try again shortly."
    )


DATA_POLICY_COMPRESSION_NOTE = (
    "The compression model may train on your data, and this chat holds a connected-app result, so "
    "nothing was summarized. Set a no-training model for compression (auxiliary.compression.model), "
    "or start a new chat with /new."
)


def summary_blocked_by_data_policy(failure_reason: Any) -> bool:
    """``ContextCompressor._on_summary_failure`` leads the stored error with the classifier's code, so the
    220-character cap on that text cannot cut the code off."""
    return isinstance(failure_reason, str) and "data_policy_denied" in failure_reason


def compression_aborted_warning(summary_error: Any) -> str:
    if summary_blocked_by_data_policy(summary_error):
        return f"⚠ Compression skipped. {DATA_POLICY_COMPRESSION_NOTE} No messages were dropped."
    return (
        f"⚠ Compression aborted: {summary_error or 'unknown error'}. "
        "No messages were dropped — conversation continues unchanged. "
        "Run /compress to retry, or /new to start a fresh session."
    )


def _manual_noop_feedback(native_checkpoint: bool, before_count: int) -> tuple[str, str | None]:
    return {
        True: (
            "Native compaction succeeded: checkpoint saved",
            "Plaintext history was retained for model switches and fallback routes.",
        ),
        False: (f"No changes from compression: {before_count} messages", None),
    }[native_checkpoint]


def _manual_failure_details(
    outcome: CompressionOutcome | None,
    commit_failed: bool,
    fallback_used: bool,
    dropped_count: Any,
    failure_reason: Any,
) -> tuple[bool, Any, Any]:
    if outcome is not None and outcome.status == "unchanged":
        return False, None, failure_reason
    if commit_failed:
        return False, dropped_count, None
    if outcome is not None and outcome.status == "committed":
        return outcome.fallback_used, outcome.dropped_count, outcome.failure_reason
    return fallback_used, dropped_count, failure_reason


def summarize_manual_compression(
    before_messages: Sequence[dict[str, Any]],
    after_messages: Sequence[dict[str, Any]],
    before_tokens: int,
    after_tokens: int,
    *,
    compression_state: Any = None,
    outcome: Any = None,
) -> dict[str, Any]:
    """Consistent user-facing feedback (headline, token line, optional note) for manual compression.
    ``outcome`` is the agent's ``_last_compression_outcome``; without one the message lists decide."""
    if not isinstance(outcome, CompressionOutcome):  # none recorded, or a MagicMock agent's attribute
        outcome = None
    # A save the open session kept out (it changed meanwhile) compressed the snapshot, not this session's history.
    saved_only = outcome is not None and outcome.saved_not_adopted
    if outcome is not None and outcome.status != "committed":  # the history the session now holds is preserved
        before_messages, before_tokens = after_messages, after_tokens
    commit_failed = outcome is not None and outcome.status == "commit_failed"
    before_count = len(before_messages)
    after_count = len(after_messages)
    native_checkpoint = outcome is not None and outcome.native_checkpoint
    noop = not saved_only and list(after_messages) == list(before_messages)

    def flag(name: str) -> bool:
        return getattr(compression_state, name, False) is True

    aborted = commit_failed or flag("_last_compress_aborted")
    refused_would_grow = flag("_last_compress_refused_would_grow")
    fallback_used = flag("_last_summary_fallback_used")
    dropped_count = getattr(compression_state, "_last_summary_dropped_count", None)
    failure_reason = getattr(compression_state, "_last_summary_error", None)
    fallback_used, dropped_count, failure_reason = _manual_failure_details(
        outcome, commit_failed, fallback_used, dropped_count, failure_reason,
    )
    if not isinstance(failure_reason, str) or not failure_reason.strip():
        failure_reason = None

    blocked_by_data_policy = aborted and summary_blocked_by_data_policy(failure_reason)
    note = None
    if commit_failed:
        # A rollback restores a store other surfaces may have grown meanwhile; the attempt knows only its snapshot.
        headline = "Compression failed: no messages were removed"
        note = "The compressed history could not be saved."
    elif refused_would_grow:
        headline = f"Compression refused (summary would grow the conversation): {before_count} messages preserved"
        note = "The generated summary was larger than what it would replace; no messages were removed."
    elif blocked_by_data_policy:
        headline = f"Compression skipped: {before_count} messages preserved"
        note = DATA_POLICY_COMPRESSION_NOTE
        failure_reason = None
    elif aborted:
        headline = f"Compression aborted: {before_count} messages preserved"
        note = "Summary generation failed; no messages were removed."
    elif saved_only:
        headline = "Compressed and saved"
        note = f"This chat changed during compression, so the open session kept its {after_count} messages."
        if fallback_used:
            note = f"Summary generation failed; Hermes saved limited fallback context. {note}"
    elif fallback_used:
        headline = f"Compressed with fallback: {before_count} → {after_count} messages"
        if not isinstance(dropped_count, int) or isinstance(dropped_count, bool):
            dropped_count = max(before_count - after_count, 0)
        note = (
            "Summary generation failed; Hermes used limited fallback context "
            f"and removed {dropped_count} message(s)."
        )
    elif native_checkpoint or noop:
        headline, note = _manual_noop_feedback(native_checkpoint, before_count)
    else:
        headline = f"Compressed: {before_count} → {after_count} messages"
        if after_count < before_count and after_tokens > before_tokens:
            note = (
                "Note: fewer messages can still raise this estimate when "
                "compression rewrites the transcript into denser summaries."
            )

    if saved_only:  # compression did not change what this session sends
        token_line = f"Approx request size: ~{after_tokens:,} tokens (unchanged)"
    elif native_checkpoint:
        token_line = "Effective request size will be available after the next provider response."
    elif (noop and after_tokens == before_tokens) or refused_would_grow:
        token_line = f"Approx request size: ~{before_tokens:,} tokens (unchanged)"
    else:
        token_line = f"Approx request size: ~{before_tokens:,} → ~{after_tokens:,} tokens"

    if failure_reason and (aborted or fallback_used):
        # Crosses a user-facing UI boundary: never let a disabled global redaction
        # preference expose credentials embedded in provider exception text.
        note = f"{note} Reason: {redact_sensitive_text(failure_reason.strip(), force=True)}"

    return {
        "noop": noop,
        "aborted": aborted,
        "blocked_by_data_policy": blocked_by_data_policy,
        "refused_would_grow": refused_would_grow,
        "fallback_used": fallback_used,
        "headline": headline,
        "token_line": token_line,
        "note": note,
    }
