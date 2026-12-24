"""Changed native memory (MEMORY.md / USER.md) in an open conversation, without rebuilding its system prompt.

``tools.memory_tool_store.MemoryStore`` compares the files with what the model last saw. This module calls it at
the points a conversation needs: prompt restore, turn start, compaction, and a request composed again afterwards.
Every call is best-effort: a failure is logged and the turn goes on with the memory it already had.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _store_method(agent: Any, name: str) -> Optional[Callable[..., Any]]:
    """The memory store's ``name``; None without a store, or with one that does not track refreshes."""
    method = getattr(getattr(agent, "_memory_store", None), name, None)
    return method if callable(method) else None


def restore_native_memory_baseline(agent: Any, stored_prompt: str, conversation_history: Any) -> None:
    """A fresh agent loaded current MEMORY.md / USER.md before an older prompt was restored. Rebase freshness
    tracking on what the restored prompt and replayable sidecars actually delivered, so changes made while
    Hermes was closed ride this turn without mutating the prefix."""
    restore = _store_method(agent, "restore_delivery_baseline")
    if restore is None:
        return
    try:
        restore(stored_prompt, conversation_history)
    except Exception:
        logger.warning("Native memory restore reconciliation failed", exc_info=True)


def consume_native_memory_freshness_context(agent: Any) -> str:
    """Read changed native memory for this turn without rebuilding the system prompt."""
    consume = _store_method(agent, "consume_freshness_context")
    if consume is None:
        return ""
    try:
        note = consume()
        return note if isinstance(note, str) else ""
    except Exception:
        logger.warning("Native memory freshness check failed", exc_info=True)
        return ""


def rebase_native_memory_freshness(agent: Any, prompt: Any, messages: Any) -> None:
    """Track what this request will show, not what an earlier one did: compaction can drop or keep a refresh, and
    an aborted one reloads the store while the old prompt stays. MoA and codex_app_server turns never stamp the
    ``api_content`` sidecar, so they keep the store's own record."""
    if getattr(agent, "provider", None) == "moa" or getattr(agent, "api_mode", None) == "codex_app_server":
        return
    rebase = _store_method(agent, "restore_delivery_baseline")
    if rebase is None or not isinstance(prompt, str):
        return
    try:
        rebase(prompt, messages)
    except Exception:
        logger.warning("Native memory freshness check failed", exc_info=True)


def correct_kept_memory_refreshes(agent: Any, prompt: Any, messages: list) -> bool:
    """Compaction rebuilt ``prompt`` from current memory: correct older refreshes left in ``messages``."""
    correct = _store_method(agent, "correct_kept_refreshes")
    if correct is None or not isinstance(prompt, str):
        return False
    try:
        return correct(prompt, messages) is True
    except Exception:
        logger.warning("Native memory refresh correction failed", exc_info=True)
        return False


def settle_memory_note(agent: Any, memory_in_prompt: bool, rolled_back: bool) -> None:
    """After the compaction commit: a stored prompt that carries current memory makes this turn's note obsolete."""
    if memory_in_prompt and not rolled_back:
        agent._native_memory_note_superseded = True


def current_memory_note(agent: Any) -> str:
    """The refresh staged for this turn, if turn preparation has run."""
    return getattr(agent, "_native_memory_note", "")


def _without_superseded_memory_note(agent: Any, context: Any) -> Any:
    """This turn's context minus a memory refresh that a compaction later in the turn made obsolete. Only a request
    that recomposes the context (no stamped row survived) still reads it."""
    note = current_memory_note(agent)
    if not (getattr(agent, "_native_memory_note_superseded", False) is True and note and isinstance(context, str)):
        return context
    return context.replace(note, "").strip()
