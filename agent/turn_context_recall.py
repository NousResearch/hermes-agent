"""Which recall the context window already replays at request time, and re-stamping the current turn's
user row when a later compaction removes the rows that recall was left to (#136229)."""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.memory_context import RecallKey, recall_covered_by_window, window_recall_lines

logger = logging.getLogger(__name__)


def replayed_recall(
    agent: Any, history: list[Any], *, canonical: Optional[list[Any]] = None,
    request: Optional[list[Any]] = None,
) -> set[RecallKey]:
    """The recall ``history`` (the rows before this turn) replays, read from its canonical
    replay, the bytes ``build_api_messages`` sends: a row whose replay drops its sidecar (an
    expired confirmation) no longer carries its recall. ``canonical`` is that replay when the
    caller already has it.

    Empty when something after this read may still drop those rows from the request, so nothing can
    be assumed to be in the window: a context engine that selects the request itself, or a native
    compaction checkpoint anywhere in ``request`` (default ``history``; the Responses transport prunes
    the user rows before it to a token budget, and a response of this turn can bring one)."""
    if not history:
        return set()  # the conversation's first row: no earlier block to repeat
    from agent.conversation_loop import _engine_overrides_hook
    from agent.native_compaction import has_compaction_checkpoint
    from agent.replay_cleanup import canonicalize_replay_history
    if _engine_overrides_hook(getattr(agent, "context_compressor", None), "select_context"):
        return set()
    if any(isinstance(msg, dict) and has_compaction_checkpoint(msg.get("codex_reasoning_items"))
           for msg in (history if request is None else request)):
        return set()
    if canonical is None:
        canonical = canonicalize_replay_history(history, now=agent._current_turn_timestamp)
    return window_recall_lines(canonical)


def restamp_if_recall_left(
    agent: Any, messages: list[Any], current_turn_user_idx: int, ext_prefetch_cache: str,
    plugin_user_context: str, *, canonical_history: list[Any],
) -> Optional[str]:
    """The current turn's stamp left out recall the window carried. A compaction later in the turn can
    remove the rows carrying it while the current row survives, and the summary does not read their
    sidecars: re-stamp the row against the window as it is now, so the request states that recall
    again. ``None`` when the stamp still holds; otherwise the bytes to send for the current row.

    A re-stamp is sent only once the store holds it, or will (``_restamp_row``). A row the store
    refuses goes out as the store holds it; the next request tries again, and the next turn recalls anew."""
    omitted = getattr(agent, "_turn_recall_omitted", frozenset())
    if not omitted:
        return None
    msg = messages[current_turn_user_idx]
    live = msg.get("content")
    if not isinstance(live, str):
        return None
    from agent.turn_context import compose_user_api_content
    window = replayed_recall(
        agent, messages[:current_turn_user_idx], canonical=canonical_history, request=messages,
    )
    if omitted <= window:
        return None
    held = msg.get("api_content") or live
    composed = compose_user_api_content(live, ext_prefetch_cache, plugin_user_context, window)
    if composed is None:
        return None
    if not _restamp_row(agent, msg, live, composed):
        return held
    agent._turn_recall_omitted = recall_covered_by_window(ext_prefetch_cache, window)
    return composed


def _restamp_row(agent: Any, msg: dict[str, Any], live: str, composed: str) -> bool:
    """Stamp ``composed`` on the current row. A row already in the store takes it only through the
    row-addressed CAS, which compares the stored content: a flush wrote the clean transcript (persist
    override), a compaction the live text, and the row's markers do not say which, so both are tried.
    A row not written yet carries the stamp from the live dict to its flush. ``False`` leaves the row
    and its stored sidecar as they are."""
    from agent.context_compressor import _DB_PERSISTED_MARKER
    from agent.session_persistence import _persist_lock, durable_user_row_content
    from agent.turn_context import _turn_session_db
    durable, _ = durable_user_row_content(agent, msg, live, composed)
    with _persist_lock(agent):
        row_id = msg.get("_row_id")
        addressed = isinstance(row_id, int) and not isinstance(row_id, bool)
        db = _turn_session_db(agent)
        if db is not None and (addressed or msg.get(_DB_PERSISTED_MARKER)):
            if not addressed or getattr(agent, "_persist_disabled", False):
                return False
            from agent.agent_init_session import agent_interface
            store = agent_interface(agent)
            target = store.messages if store is not None else db
            try:
                if not any(target.set_message_api_content(agent.session_id, row_id, content, composed)
                           for content in ([live] if durable == live else [durable, live])):
                    return False
            except Exception:
                logger.warning("api_content re-stamp failed for session=%s row_id=%s",
                               getattr(agent, "session_id", None) or "none", row_id, exc_info=True)
                return False
        msg["api_content"] = composed
    return True
