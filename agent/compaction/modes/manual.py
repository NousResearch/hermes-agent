"""Manual ``/compress`` core shared by the CLI, gateway, TUI and ACP surfaces.

Manual compression is the ONE sanctioned history mutation (prompt-cache invariant): each surface parses
its own flags and renders its own text, but the sequence — split for ``here [N]``, estimate, run
``agent._compress_context(force=True)``, detect a lock-skip, rejoin the verbatim tail, summarize — lives
here so ``--preview`` / ``--aggressive`` and the lock-skip wording cannot drift per surface again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Protocol, Sequence, assert_never, runtime_checkable

#: Every surface renders the same refusal; hard truncation has no persistence path outside the guarded
#: ``_compress_context`` rotation, so ``--aggressive`` is refused rather than mis-parsed as a focus topic.
AGGRESSIVE_UNSUPPORTED = (
    "--aggressive is not supported; use '/compress here [N]' to keep only recent exchanges, "
    "or /undo to drop turns.")
MIN_MESSAGES = 4


@runtime_checkable
class _LockSkipLatch(Protocol):
    """A host whose ``_compress_context`` reports a compression-lock skip through this latch (``True`` = holder
    unconfirmed, ``str`` = the holder). A local agent declares it (``CompactionHostDefaults``); a gateway-backed
    agent compresses on its owner, which takes the lock, and carries no latch."""

    _compression_skipped_due_to_lock: bool | str | None


CompressStatus = Literal["preview", "compressed", "lock_skipped", "nothing_to_do"]
_Rows = list[dict[str, Any]]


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
    status: CompressStatus
    before_messages: _Rows
    after_messages: _Rows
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
    from agent.compaction.host_defaults import tool_schemas
    from agent.compaction.protocols import SessionContextHost
    from agent.model_metadata import estimate_request_tokens_rough
    if not messages:
        return 0
    # A gateway-backed agent carries no cached prompt (not a SessionContextHost): its owner's is not local.
    system_prompt = agent._cached_system_prompt if isinstance(agent, SessionContextHost) else None
    return estimate_request_tokens_rough(list(messages), system_prompt=system_prompt or "", tools=tool_schemas(agent) or None)


def _tail_copies(tail: _Rows) -> _Rows:
    """The kept tail as the commit may store it. An in-place commit archives every durable row under the lease
    watermark, the kept tail's included, so it must store the tail again itself. It gets copies because the insert
    writes row ids onto them. A copy keeps its source's row id only while the source is unchanged since it was loaded
    (marker present). A rewritten row's id does not bound the archive, but it and any row a merge folded into it were
    still in the compressor's input: they stay named so the commit archives those originals instead of cloning them."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER, _fresh_compaction_message_copy

    rows = []
    for source in tail:
        row = _fresh_compaction_message_copy(source)
        dropped = None if source.get(_DB_PERSISTED_MARKER) else row.pop("_row_id", None)
        if isinstance(dropped, int) and not isinstance(dropped, bool) and dropped > 0:
            row["_absorbed_row_ids"] = list(dict.fromkeys([*(row.get("_absorbed_row_ids") or ()), dropped]))
        rows.append(row)
    return rows


def _take_lock_skip(agent: Any) -> bool | str:
    """Clear and return the agent's lock-skip signal (the holder, or True when unconfirmed), else False. Type-pinned
    (is True / str): bare truthiness is fooled by MagicMock auto-attributes on test doubles."""
    signal = agent._compression_skipped_due_to_lock if isinstance(agent, _LockSkipLatch) else None
    if signal is not True and not isinstance(signal, str):
        return False
    agent._compression_skipped_due_to_lock = None
    return signal


def _split(before: _Rows, request: CompressRequest) -> tuple[_Rows, _Rows]:
    """``(head to summarize, tail to keep verbatim)``. The head is its own list: an engine may edit its input, and the
    report compares against ``before``."""
    from hermes_cli.partial_compress import split_history_for_partial_compress

    head, tail = split_history_for_partial_compress(before, request.keep_last) if request.partial else (before, [])
    return (head, tail) if tail else (list(before), [])  # a degenerate split keeps nothing → full compression


def _has_window(compressor: Any, head: _Rows) -> bool:
    # The package re-export, which the pre-package flat ``agent.context_engine`` also defines.
    from agent.context_engine import ContextEngine
    return not (isinstance(compressor, ContextEngine) and compressor.has_content_to_compress(head) is False)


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
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
    from agent.compaction.host_defaults import compression_report, context_engine_of
    from agent.compaction.ui.display import summarize_manual_compression
    from hermes_cli.partial_compress import rejoin_compressed_head_and_tail, summarize_compress_preview

    before = list(history)
    before_tokens = estimate_request_tokens(agent, before)

    def unchanged(status: CompressStatus, **details: Any) -> CompressResult:
        return CompressResult(status, before, before, before_tokens, before_tokens, request, **details)

    if request.preview:
        report = summarize_compress_preview(before, request.partial, request.keep_last, request.focus_topic, before_tokens)
        return unchanged("preview", lines=report["lines"])
    head, tail = _split(before, request)
    compressor = context_engine_of(agent)
    if skip_without_window and not _has_window(compressor, head):
        return unchanged("nothing_to_do")
    tail_rows = _tail_copies(tail)
    # An option left at its default is not passed: not every host's ``_compress_context`` takes all of them.
    options = {"trigger": trigger or None, "task_id": task_id if task_id != "default" else None,
               "snapshot_is_current": snapshot_is_current, "verbatim_tail": tail_rows or None}
    agent._last_compression_outcome = None  # set by an attempt that reaches its summary phase
    try:
        compressed, _ = agent._compress_context(
            head, system_message, approx_tokens=before_tokens, focus_topic=request.focus_topic, force=trigger is None,
            defer_context_engine_notification=True, **{name: value for name, value in options.items() if value is not None})
    except Exception:
        finalize_context_engine_compression_notification(agent, committed=False)
        raise
    if skipped := _take_lock_skip(agent):
        finalize_context_engine_compression_notification(agent, committed=False)
        return unchanged("lock_skipped", lock_holder=skipped if isinstance(skipped, str) else None)
    # Stamped copies mean the commit stored the tail and already returned head + tail. A no-op or a
    # rolled-back commit leaves them unstamped, and the tail is then only in the caller's dicts.
    if not all(row.get(_DB_PERSISTED_MARKER) is True for row in tail_rows):
        compressed = rejoin_compressed_head_and_tail(compressed, tail)
    after_tokens = estimate_request_tokens(agent, compressed)
    # A gateway-backed agent compresses on its owner, whose compressor holds the abort/refusal/reason
    # flags: the owner's report is the result.
    summary = compression_report(agent)
    if summary is None:
        summary = summarize_manual_compression(before, compressed, before_tokens, after_tokens,
                                               compression_state=compressor, outcome=agent._last_compression_outcome)
    return CompressResult("compressed", before, list(compressed), before_tokens, after_tokens, request, summary=summary)


def render_compress_result(result: CompressResult, *, prefix: str = "") -> list[str]:
    """Surface-neutral text lines for a result (each surface may add its own icon/prefix)."""
    match result.status:
        case "preview":
            lines = result.lines
        case "lock_skipped":
            from agent.compaction.ui.display import describe_compression_lock_skip
            lines = [describe_compression_lock_skip(result.lock_holder or True)]
        case "nothing_to_do":
            lines = ["Nothing to compress yet."]
        case "compressed":
            summary = result.summary or {}
            lines = [line for line in (summary.get("headline"), summary.get("token_line"), summary.get("note")) if line]
        case _:
            assert_never(result.status)
    return [f"{prefix}{line}" for line in lines]
