"""List-visible counter bumps with their 8915 v3 first-message tap (t_5e5c073d).

Lives apart from ``messages.py`` for two reasons. Topic: this is the ONE audited
place where a message insert may declare a LIST change — the first message of a
session (zero -> non-zero ``message_count``, read from the row INSIDE the same
transaction because a consumed tombstone would re-qualify any weaker rule). Offset:
``messages.py`` sits over its FILE_LINES cap; growth here must be paid for by moving
code out (house ratchet: existing files may only shrink).
"""
from __future__ import annotations


def _bump_session_counters(conn, session_id: str, inserted: int, tool_calls: int, *, unit: bool,
                           holder=None) -> None:
    """Bump sessions.* counters after an insert; *unit* bakes the ``+ 1`` literal into the SQL.

    8915 v3 FIRST-MESSAGE tap: when *holder* is given and the bump takes
    ``message_count`` from zero to non-zero (the RETURNING value minus what THIS
    statement added is zero), the session declares itself — the first message is the
    one audited to tombstone. The condition reads the row's committed count INSIDE the
    transaction (a consumed tombstone would re-qualify any weaker rule). Later
    messages never declare."""
    inc, params = ("1", ()) if unit else ("?", (inserted,))
    applied = 1 if unit else inserted
    if tool_calls > 0:
        row = conn.execute(
            f"""UPDATE sessions SET message_count = message_count + {inc},
                       tool_call_count = tool_call_count + ? WHERE id = ?
                   RETURNING message_count""",
            (*params, tool_calls, session_id)).fetchone()
    elif inserted > 0:
        row = conn.execute(
            f"UPDATE sessions SET message_count = message_count + {inc} WHERE id = ? "
            "RETURNING message_count", (*params, session_id)).fetchone()
    else:
        row = None
    if row is not None and holder is not None and applied > 0 and row[0] == applied:
        holder.note_list_mutation(session_id)  # zero -> some: the FIRST message
