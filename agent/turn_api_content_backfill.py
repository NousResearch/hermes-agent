"""Record the bytes a request sends on the current user row before it sends them.

``build_api_messages`` (agent/turn_context.py) re-composes the current row when a caller skipped the turn prologue or a
same-turn compaction dropped the recall a stamp relied on. ``backfill_committed_api_content`` writes those bytes onto a row
mid-turn compaction already committed (row-addressed CAS); ``restamp_turn_row`` also covers an unflushed row, whose flush
writes the sidecar. Both stamp the row's recall provenance once the bytes are recorded.
"""

from __future__ import annotations

import logging
from typing import Any

from agent import memory_context
from agent.compaction.host_views import agent_session_db

logger = logging.getLogger(__name__)


def backfill_committed_api_content(agent: Any, msg: dict[str, Any], composed: str, recall: Any = "") -> bool:
    """Persist ``composed`` onto an already-committed user row before sending it.

    Mid-turn compaction commits its summary / restatement row to ``state.db`` with
    ``api_content = NULL`` and ``_db_persisted = True``, so later flushes skip it.
    Mirroring ``turn_context._stamp_api_content_sidecar``, write the exact bytes via the row-addressed
    CAS before sending; return ``False`` (caller sends the committed bare content that
    the next turn will replay) if the store refuses or cannot address the row. ``recall`` is the memory
    the composed bytes inject; once they are recorded, the row's provenance stamp lists it.
    """
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER

    if not msg.get(_DB_PERSISTED_MARKER) or getattr(agent, "api_mode", None) == "codex_app_server":
        return True
    from agent.session_persistence import _persist_lock

    with _persist_lock(agent):
        _db = agent_session_db(agent)  # the optional session store
        if _db is None:
            msg["api_content"] = composed
            memory_context.stamp_recall_origin(msg, recall)
            return True
        if getattr(agent, "_persist_disabled", False):
            return False
        row_id = msg.get("_row_id")
        if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id <= 0:
            return False
        from agent.agent_init_session import agent_interface

        store = agent_interface(agent)
        target = store.messages if store is not None else _db
        setter = getattr(target, "set_message_api_content", None)
        if not callable(setter):
            return False
        from agent.session_persistence import durable_user_row_content

        # The row holds the durable text (a persist override's clean content), not the live prefix.
        durable_content, _ = durable_user_row_content(agent, msg, msg.get("content"), composed)
        try:
            updated = bool(setter(agent.session_id, row_id, durable_content, composed))
        except Exception:
            logger.warning(
                "mid-turn api_content backfill failed for session=%s row_id=%s",
                getattr(agent, "session_id", None) or "none", row_id, exc_info=True,
            )
            return False
        if updated:
            msg["api_content"] = composed
            if (digests := memory_context.stamp_recall_origin(msg, recall)) is not None:
                memory_context.persist_recall_origin(agent, target, row_id, digests)
        return updated


def restamp_turn_row(agent: Any, msg: dict[str, Any], composed: str, recall: Any = "") -> bool:
    """Record ``composed`` as the current row's sent bytes before sending them: a committed row through the row-addressed
    CAS (``backfill_committed_api_content``), an unflushed one as the sidecar its flush writes. ``False`` only when refused."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER

    if msg.get(_DB_PERSISTED_MARKER):
        return backfill_committed_api_content(agent, msg, composed, recall)
    if agent.api_mode != "codex_app_server":
        msg["api_content"] = composed
        memory_context.stamp_recall_origin(msg, recall)  # the flush writes it with the row
    return True
