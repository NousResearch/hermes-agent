"""The rewind body run inside a write transaction."""


from session_rules.turns import STEER_DISPLAY_KIND
from persistence.sqlite.conversation._store.compaction_display import retire_pre_compaction_rows, rewind_repaired_replies
from persistence.sqlite.conversation._store.sql_common import _placeholders
from persistence.sqlite.conversation._store.messages import _active_transcript_counts, _check_transcript_write_guards, _insert_message_rows, _split_rewind_target
from persistence.sqlite.conversation._store.messages_sql import _ACTIVE_IDS_SQL, _SET_COUNTERS_SQL
from persistence.sqlite.conversation._store.reply_clock import recompute
from persistence.sqlite.conversation._store.uid_carry import link_legacy_display_copies, snapshot_display_links


def rewind_in_transaction(holder, conn, session_id, target_message_id, *,
                          preserve_compaction_handoff=False, expected_active_ids=None,
                          expected_target_content=None):
    _check_transcript_write_guards(holder,
        conn, session_id, None, reject_active_turn_lease=True, reject_active_compression_lock=True)
    if expected_active_ids is not None:
        active_rows = conn.execute(_ACTIVE_IDS_SQL, (session_id,)).fetchall()
        if [int(r[0]) for r in active_rows] != expected_active_ids:
            raise RuntimeError("active transcript changed before the rewind could be persisted")
    row = conn.execute(
        "SELECT * FROM messages WHERE id = ? AND session_id = ?", (target_message_id, session_id)).fetchone()
    if row is None:
        raise ValueError(f"message {target_message_id} not found in session {session_id}")
    target_row = dict(row)
    if target_row.get("role") != "user":
        raise ValueError(
            f"rewind target must be a 'user' message (got role={target_row.get('role')!r}, id={target_message_id})")
    replacement_message_id = replacement = None
    if preserve_compaction_handoff or expected_target_content is not None:
        replacement = _split_rewind_target(holder, target_row, expected_target_content, preserve_compaction_handoff)
    ids = [r[0] for r in conn.execute("SELECT id FROM messages WHERE session_id = ? AND id >= ? AND active = 1",
                                     (session_id, target_message_id)).fetchall()]
    if ids:
        links = snapshot_display_links(conn, session_id)
        # A legacy replay has a fresh UID. Retire only archived steers explicitly
        # linked to a rewound steer before the visibility trigger clears the link.
        # Equal text and clocks on independent turns are not evidence of a copy.
        conn.execute(
            "UPDATE messages SET compacted = 0 WHERE session_id = ? AND active = 0 AND compacted = 1 "
            "AND display_kind = ? AND display_order > id AND display_order IN ("
            "SELECT id FROM messages WHERE session_id = ? AND active = 1 AND display_kind = ? AND id >= ?)",
            (session_id, STEER_DISPLAY_KIND, session_id, STEER_DISPLAY_KIND, target_message_id))
        rewind_repaired_replies(conn, session_id, target_message_id)
        retire_pre_compaction_rows(conn, session_id, target_message_id)
        conn.execute(f"UPDATE messages SET active = 0 WHERE id IN ({_placeholders(ids)})", ids)
        recompute(conn, session_id)  # the replies this rewound away no longer order the chat
        # The same trigger can also reset an unrelated surviving link on this clock tick.
        for row_id in ids:
            links.pop(row_id, None)
        link_legacy_display_copies(conn, session_id, (links, []))
    if replacement is not None:
        _insert_message_rows(holder, conn, session_id, [replacement])
        replacement_message_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.execute(
        "UPDATE sessions SET rewind_count = COALESCE(rewind_count, 0) + 1 WHERE id = ?", (session_id,))
    message_count, tool_call_count = _active_transcript_counts(conn, session_id)
    conn.execute(f"{_SET_COUNTERS_SQL} WHERE id = ?", (message_count, tool_call_count, session_id))
    head_id = conn.execute(
        "SELECT MAX(id) FROM messages WHERE session_id = ? AND active = 1", (session_id,)).fetchone()[0]
    return target_row, ids, head_id, replacement_message_id
