"""User-facing text for compression outcomes: manual /compress feedback and the automatic abort warning."""

from __future__ import annotations

from typing import Any, Sequence

from agent.redact import redact_sensitive_text

# Trigger attribution for every manual-compression banner. Automatic
# compactions name their trigger in the announce head (threshold, hygiene,
# overflow, ... via the compaction reason clause); the manual surfaces did
# not, so a user-invoked /compress rendered a result banner indistinguishable
# on the surface from the system compacting on its own ("why did you compress
# here, there was no reason stated" — asked about a compress the user had run
# themselves minutes earlier; the reason existed as
# trigger=manual_compress_command in the logs but was never rendered). This
# module is the chokepoint the manual surfaces (gateway /compress, TUI
# session.compress RPC, TUI slash mirror, CLI) route through, so the clause
# is appended to the headline HERE — callers must not append their own copy
# or the banner double-attributes.
MANUAL_TRIGGER_CLAUSE = " (you ran /compress)"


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


def summarize_manual_compression(
    before_messages: Sequence[dict[str, Any]],
    after_messages: Sequence[dict[str, Any]],
    before_tokens: int,
    after_tokens: int,
    *,
    compression_state: Any = None,
) -> dict[str, Any]:
    """Consistent user-facing feedback (headline, token line, optional note) for manual compression."""
    before_count = len(before_messages)
    after_count = len(after_messages)
    noop = list(after_messages) == list(before_messages)

    def flag(name: str) -> bool:
        return getattr(compression_state, name, False) is True

    aborted = flag("_last_compress_aborted")
    refused_would_grow = flag("_last_compress_refused_would_grow")
    fallback_used = flag("_last_summary_fallback_used")
    failure_reason = getattr(compression_state, "_last_summary_error", None)
    if not isinstance(failure_reason, str) or not failure_reason.strip():
        failure_reason = None

    blocked_by_data_policy = aborted and summary_blocked_by_data_policy(failure_reason)
    note = None
    if refused_would_grow:
        headline = f"Compression refused (summary would grow the conversation): {before_count} messages preserved"
        note = "The generated summary was larger than what it would replace; no messages were removed."
    elif blocked_by_data_policy:
        headline = f"Compression skipped: {before_count} messages preserved"
        note = DATA_POLICY_COMPRESSION_NOTE
        failure_reason = None
    elif aborted:
        headline = f"Compression aborted: {before_count} messages preserved"
        note = "Summary generation failed; no messages were removed."
    elif fallback_used:
        headline = f"Compressed with fallback: {before_count} → {after_count} messages"
        dropped_count = getattr(compression_state, "_last_summary_dropped_count", None)
        if not isinstance(dropped_count, int) or isinstance(dropped_count, bool):
            dropped_count = max(before_count - after_count, 0)
        note = (
            "Summary generation failed; Hermes used limited fallback context "
            f"and removed {dropped_count} message(s)."
        )
    elif noop:
        headline = f"No changes from compression: {before_count} messages"
    else:
        headline = f"Compressed: {before_count} → {after_count} messages"
        if after_count < before_count and after_tokens > before_tokens:
            note = (
                "Note: fewer messages can still raise this estimate when "
                "compression rewrites the transcript into denser summaries."
            )

    if (noop and after_tokens == before_tokens) or refused_would_grow:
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
        # Chokepoint attribution: every manual banner names its initiator.
        "headline": f"{headline}{MANUAL_TRIGGER_CLAUSE}",
        "token_line": token_line,
        "note": note,
    }
