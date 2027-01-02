"""Display-metadata writes that address ONE known row: a turn's own presentation stamp."""


from __future__ import annotations

from typing import Any, Optional

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import _MERGE_DISPLAY_META
from persistence.sqlite.conversation._store.messages import _encode_display_metadata
from persistence.sqlite.conversation._store.messages_sql import _scrub_surrogates
from persistence.sqlite.conversation._store.reply_clock import recompute


def merge_message_display_metadata(holder: StoreHolder, session_id: str, row_id: int, *,
                                   display_kind: Optional[str],
                                   display_metadata: Optional[dict[str, Any]] = None) -> int:
    """Merge one row's committed presentation into it: id-addressed and merge-patched (idempotent).

    The caller holds the row the turn itself wrote (submit / busy accept / drain), so nothing is
    matched by content: a second prompt with the same text still queued for its own turn keeps its
    own ``reply_to`` and its ``_queued_prompt`` marker. Only the keys given are written, so metadata
    another writer added while the turn ran (an emoji reaction, a delivery flag) survives the
    completion stamp. A missing kind leaves the row's own display kind as it is.
    """
    if not session_id or isinstance(row_id, bool) or not isinstance(row_id, int) or row_id <= 0:
        return 0
    sets: list[str] = []
    params: list[Any] = []
    if display_kind:
        sets.append("display_kind = ?")
        params.append(_scrub_surrogates(display_kind))
    if display_metadata:
        sets.append(f"display_metadata = {_MERGE_DISPLAY_META}")
        params.append(_encode_display_metadata(display_metadata))
    if not sets:
        return 0
    def _do(conn):
        row = conn.execute("SELECT role FROM messages WHERE id = ? AND session_id = ?", (row_id, session_id)).fetchone()
        changed = conn.execute(
            f"UPDATE messages SET {', '.join(sets)} WHERE id = ? AND session_id = ? AND active = 1",
            (*params, row_id, session_id)).rowcount
        if changed and row is not None and row[0] == "assistant":
            recompute(conn, session_id)  # a completion strip decides whether the reply counts
        return changed
    return holder._execute_write(_do)
