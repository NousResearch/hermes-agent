"""Meeting tags travel with copied content: a child row inherits its lineage's tags when it is created."""

from persistence.conversation.sessions import meeting_tag_session_prefix, parse_model_config

# Fork markers in the order the first non-blank one names a row's kind (``sessions._MARKERS``).
_MARKER_ORDER = ("_delegate_from", "_branched_from", "_reset_from")
# Bounds a corrupt (cyclic or absurd) lineage, never a real one (``agent.meeting_recall._MAX_LINEAGE``).
_MAX_LINEAGE = 4096


def _link(conn, session_id):
    """``(parent id, is reset row)`` the way ``agent.meeting_recall`` walks it; ``None`` for no row."""
    row = conn.execute("SELECT parent_session_id, model_config FROM sessions WHERE id=?", (session_id,)).fetchone()
    if row is None:
        return None
    config = parse_model_config(row[1])
    kind = next((key for key in _MARKER_ORDER if isinstance(config.get(key), str) and config[key].strip()), None)
    branched = config.get("_branched_from")
    parent = row[0] or (branched.strip() if isinstance(branched, str) and branched.strip() else None)
    return parent, kind == "_reset_from"


def carry_meeting_tags(conn, child_session_id):
    """Copy every meeting tag on *child_session_id*'s ancestors (up to a reset boundary) onto the child itself,
    on the caller's write transaction. The child carries their content from now on, so its tag must not depend
    on the parent edge that deleting an ancestor nulls. Rows are only added (``INSERT OR IGNORE``): tags stay
    monotonic, and a /new reset child, which starts empty, copies nothing."""
    link = _link(conn, child_session_id)
    if link is None or link[1]:
        return
    target = meeting_tag_session_prefix(child_session_id)
    current, seen = link[0], {child_session_id}
    while current and current not in seen and len(seen) <= _MAX_LINEAGE:
        seen.add(current)
        prefix = meeting_tag_session_prefix(current)
        conn.execute(
            "INSERT OR IGNORE INTO state_meta(key, value) SELECT ? || substr(key, ?), value FROM state_meta "
            "WHERE key >= ? AND key < ?",
            (target, len(prefix) + 1, prefix, prefix[:-1] + ";"))
        step = _link(conn, current)
        if step is None or step[1]:
            break
        current = step[0]
