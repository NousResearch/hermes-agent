"""Manual ``/compress`` core shared by the CLI, gateway, TUI and ACP surfaces.

Manual compression is the ONE sanctioned history mutation (prompt-cache invariant): each surface parses
its own flags and renders its own text, but the sequence — split for ``here [N]``, estimate, run
``agent._compress_context(force=True)``, detect a lock-skip, rejoin the verbatim tail, summarize — lives
here so ``--preview`` / ``--aggressive`` and the lock-skip wording cannot drift per surface again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

#: Every surface renders the same refusal; hard truncation has no persistence path outside the guarded
#: ``_compress_context`` rotation, so ``--aggressive`` is refused rather than mis-parsed as a focus topic.
AGGRESSIVE_UNSUPPORTED = (
    "--aggressive is not supported; use '/compress here [N]' to keep only recent exchanges, "
    "or /undo to drop turns.")
MIN_MESSAGES = 4


@dataclass
class CompressRequest:
    """Parsed ``/compress`` arguments (``extract_compress_flags`` + ``parse_partial_compress_args``)."""
    preview: bool = False
    aggressive: bool = False
    partial: bool = False
    keep_last: int = 2
    focus_topic: Optional[str] = None


@dataclass
class CompressResult:
    status: str  # "preview" | "compressed" | "lock_skipped" | "nothing_to_do"
    before_messages: list[dict[str, Any]]
    after_messages: list[dict[str, Any]]
    before_tokens: int
    after_tokens: int
    request: CompressRequest
    lines: list[str] = field(default_factory=list)  # preview report lines (status == "preview")
    lock_holder: Any = None
    summary: Optional[dict[str, Any]] = None  # ``summarize_manual_compression`` payload when compressed

    @property
    def removed(self) -> int:  # an uncommitted attempt may hand back a longer adopted history: it removed nothing
        return len(self.before_messages) - len(self.after_messages) if self.committed else 0

    @property
    def committed(self) -> bool:
        """The chat got smaller: ``compressed`` and not a no-op, an aborted summary or a refused one."""
        return self.status == "compressed" and summary_committed(self.summary)


def summary_committed(summary: Optional[dict[str, Any]]) -> bool:
    """A ``summarize_manual_compression`` payload for a compaction that replaced history (``compress_now``
    reports ``compressed`` for an unchanged history too; its summary flags tell)."""
    return bool(summary) and not (summary.get("noop") or summary.get("aborted") or summary.get("refused_would_grow"))


def parse_compress_args(raw_args: str) -> CompressRequest:
    """One parser for every surface: flags anywhere, then the boundary-aware / focus positional forms."""
    from hermes_cli.partial_compress import extract_compress_flags, parse_partial_compress_args
    rest, preview, aggressive = extract_compress_flags((raw_args or "").strip())
    partial, keep_last, focus_topic = parse_partial_compress_args(rest)
    return CompressRequest(preview=preview, aggressive=aggressive, partial=partial, keep_last=keep_last,
                           focus_topic=focus_topic or None)


def estimate_request_tokens(agent: Any, messages: Sequence[dict[str, Any]]) -> int:
    """Transcript + system prompt + tool schemas: a transcript-only figure understates real request pressure
    and can even appear to grow after a dense handoff summary replaces many short turns (#6217)."""
    from agent.model_metadata import estimate_request_tokens_rough
    if not messages:
        return 0
    return estimate_request_tokens_rough(
        list(messages), system_prompt=getattr(agent, "_cached_system_prompt", "") or "",
        tools=getattr(agent, "tools", None) or None)


def _context_compressor(agent: Any) -> Any:
    return getattr(agent, "context_compressor", None)


def has_compression_window(agent: Any, messages: list[dict[str, Any]]) -> bool:
    """Accept engines without a window check. An explicit refusal skips the attempt."""
    check = getattr(_context_compressor(agent), "has_content_to_compress", None)
    return not callable(check) or check(messages) is not False


def compress_now(
    agent: Any, history: Sequence[dict[str, Any]], request: CompressRequest, *,
    system_message: Any = None, task_id: str = "default", skip_without_window: bool = False,
    snapshot_is_current: Optional[Callable[[], bool]] = None, trigger: Optional[str] = None,
) -> CompressResult:
    """Run one manual compression of ``history`` on ``agent`` and return the outcome; the caller installs
    ``after_messages`` (and re-anchors session ids) — history is never mutated here.

    ``snapshot_is_current`` validates the host's snapshot after durable lease admission, before the
    summarizer runs; the normal timeout/fallback pipeline remains in charge of the attempt.
    ``preview=True`` performs no compression and leaves ``agent`` untouched. A held compression lock
    yields ``lock_skipped`` with the agent's signal cleared and the deferred context-engine notification
    discarded; ``trigger`` (an automatic owner, e.g. cache-expiry compaction) runs the same sequence
    WITHOUT ``force``, so the failure cooldown and breakers apply and telemetry names that trigger. Either
    way a ready prepared summary (``compression.prepare_ahead``) that fits is spliced, or a running pass
    awaited, unless a focus topic or ``here [N]`` asks for a new one. The caller must call
    ``finalize_context_engine_compression_notification(agent, committed=True)`` once its own history
    transaction commits (``committed=False`` on failure).
    ``system_message=None`` makes ``_compress_context`` rebuild the prompt; passing the cached prompt
    duplicated the identity block (#15281). ``skip_without_window`` (gateway) answers ``nothing_to_do``
    when the local compressor sees no summarizable middle; the in-process surfaces leave it off because
    ``_compress_context`` still does useful work there — codex_app_server native compaction, and the
    phase-1 tool-result prune / blank-echo drop that ``ContextCompressor.compress`` commits even when no
    summary window exists."""
    from agent.context_compressor import _DB_PERSISTED_MARKER, _fresh_compaction_message_copy, stamp_db_persisted_markers
    from agent.conversation_compression import finalize_context_engine_compression_notification
    from agent.compaction.conversation_compression_store import RetainedTail
    from agent.compaction.manual_compression_feedback import summarize_manual_compression
    from hermes_cli.partial_compress import (
        rejoin_compressed_head_and_tail, split_history_for_partial_compress, summarize_compress_preview)

    before = list(history)
    before_tokens = estimate_request_tokens(agent, before)
    head, tail = list(before), []  # an engine may edit its input list; the report compares against ``before``
    if request.partial:
        head, tail = split_history_for_partial_compress(before, request.keep_last)
        if not tail:  # degenerate split: nothing to keep verbatim → full compression
            head = list(before)
    if request.preview:
        report = summarize_compress_preview(before, request.partial, request.keep_last, request.focus_topic, before_tokens)
        return CompressResult("preview", before, before, before_tokens, before_tokens, request, lines=report["lines"])

    compressor = _context_compressor(agent)
    if skip_without_window and not has_compression_window(agent, head):
        return CompressResult("nothing_to_do", before, before, before_tokens, before_tokens, request)
    # An in-place commit archives every durable row under the lease watermark, the kept tail's included, so
    # it must store the tail again itself. It gets copies because the insert writes row ids onto them. A copy
    # keeps its source's row id only while the source is unchanged since it was loaded (marker present): a
    # resume merge rewrote the row and dropped the marker, and its id no longer bounds what the row holds.
    tail_rows = RetainedTail()
    for m in tail:
        row = _fresh_compaction_message_copy(m)
        if not m.get(_DB_PERSISTED_MARKER):
            # A rewritten row's id does not bound the archive, but it and any row a merge
            # folded into it were still in the compressor's input. Keep them named so the
            # commit archives those originals instead of cloning them beside the tail.
            dropped = row.pop("_row_id", None)
            if isinstance(dropped, int) and not isinstance(dropped, bool) and dropped > 0:
                absorbed = [*(row.get("_absorbed_row_ids") or ())]
                if dropped not in absorbed:
                    absorbed.append(dropped)
                row["_absorbed_row_ids"] = absorbed
        tail_rows.append(row)
    agent._last_compression_outcome = None  # set by an attempt that reaches its summary phase
    try:
        compressed, _ = agent._compress_context(
            head, system_message, approx_tokens=before_tokens, focus_topic=request.focus_topic, force=trigger is None,
            defer_context_engine_notification=True, **({"trigger": trigger} if trigger else {}),
            **({"task_id": task_id} if task_id != "default" else {}),
            **({"snapshot_is_current": snapshot_is_current} if snapshot_is_current is not None else {}),
            **({"verbatim_tail": tail_rows} if tail_rows else {}))
    except Exception:
        finalize_context_engine_compression_notification(agent, committed=False)
        raise
    # Type-pinned (is True / str): bare truthiness is fooled by MagicMock auto-attributes on test doubles.
    lock_signal = getattr(agent, "_compression_skipped_due_to_lock", None)
    if lock_signal is True or isinstance(lock_signal, str):
        agent._compression_skipped_due_to_lock = None
        finalize_context_engine_compression_notification(agent, committed=False)
        return CompressResult("lock_skipped", before, before, before_tokens, before_tokens, request,
                              lock_holder=lock_signal if isinstance(lock_signal, str) else None)
    # Stamped copies mean the commit (in place or rotated) stored the tail and already returned head + tail.
    # A no-op or a rolled-back commit leaves them unstamped, and the tail is then only in the caller's dicts.
    if tail_rows.adopted_parent is not None and agent.session_id == tail_rows.adopted_parent:
        # A rotation that adopted the grown parent re-cut the tail from its stored rows (late appends included) and
        # then published nothing: those rows, not the caller's, follow the head it handed back. Checked first: a
        # resume merge in that tail is projected, not stored, so it carries no stamp either way. Every one of them
        # is already in the parent, so stamp them: the next flush (a retry's pre-adoption flush included) must
        # not write a merge a second time.
        stamp_db_persisted_markers(tail_rows)
        compressed = rejoin_compressed_head_and_tail(compressed, tail_rows)
    elif tail and not all(row.get(_DB_PERSISTED_MARKER) is True for row in tail_rows):
        compressed = rejoin_compressed_head_and_tail(compressed, tail)
    if tail_rows.adopted_parent is not None:
        # Published or not, only the history handed back to the open chat gets the original attachments.
        compressed = tail_rows.with_live_media(compressed)
    after_tokens = estimate_request_tokens(agent, compressed)
    # A gateway-backed agent compresses on its owner, whose compressor holds the abort/refusal/reason
    # flags: the owner's report is the result. Type-pinned (dict) for the MagicMock reason above.
    summary = getattr(agent, "compression_summary", None)
    if not isinstance(summary, dict):
        summary = summarize_manual_compression(before, compressed, before_tokens, after_tokens,
                                               compression_state=compressor,
                                               outcome=agent._last_compression_outcome)
    return CompressResult("compressed", before, list(compressed), before_tokens, after_tokens, request, summary=summary)


def render_compress_result(result: CompressResult, *, prefix: str = "") -> list[str]:
    """Surface-neutral text lines for a result (each surface may add its own icon/prefix)."""
    if result.status == "preview":
        return [f"{prefix}{line}" for line in result.lines]
    if result.status == "lock_skipped":
        from agent.compaction.manual_compression_feedback import describe_compression_lock_skip
        return [f"{prefix}{describe_compression_lock_skip(result.lock_holder or True)}"]
    if result.status == "nothing_to_do":
        return [f"{prefix}Nothing to compress yet."]
    summary = result.summary or {}
    return [f"{prefix}{line}" for line in (summary.get("headline"), summary.get("token_line"), summary.get("note")) if line]
