"""Meeting tags travel with copied content: a child row inherits its lineage's tags when it is created."""

from persistence.conversation.sessions import (SESSION_MEETING_WORKSPACE, meeting_tag_digest, meeting_tag_row,
                                               meeting_tag_session_prefix, parse_model_config)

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


def lineage_meeting_tagged(conn, session_id):
    """Whether *session_id* or an ancestor up to a reset boundary holds a meeting tag row: the walk
    ``agent.meeting_recall.is_meeting`` makes, answered by the owner on its own connection for a managed
    worker, which holds no ``state_meta`` reader. A corrupt (cyclic or unbounded) lineage reads as tagged."""
    current, seen = session_id, set()
    while current and current not in seen:
        if len(seen) >= _MAX_LINEAGE:
            return True
        seen.add(current)
        prefix = meeting_tag_session_prefix(current)
        if conn.execute("SELECT 1 FROM state_meta WHERE key >= ? AND key < ? LIMIT 1",
                        (prefix, prefix[:-1] + ";")).fetchone():
            return True
        link = _link(conn, current)
        if link is None or link[1]:
            return False
        current = link[0]
    return False


def mark_session_meeting(conn, session_id, profile_key):
    """Tag *session_id* with its own session-scoped meeting identity (meeting id = the session id, workspace
    ``session``, the profile of the store's scope *profile_key*) unless its lineage already holds a tag, on the caller's write transaction:
    ``tools.meeting_ingest.mark_session`` answered by the owner for a managed worker. Returns whether a row was added."""
    if lineage_meeting_tagged(conn, session_id):
        return False  # keep the existing marker and its meeting identity
    key, value = meeting_tag_row(session_id, meeting_tag_digest("meeting", session_id),
                                 meeting_tag_digest("workspace", SESSION_MEETING_WORKSPACE),
                                 meeting_tag_digest("profile", profile_key))
    conn.execute("INSERT OR IGNORE INTO state_meta(key, value) VALUES(?, ?)", (key, value))
    return True


def carry_meeting_tags(conn, child_session_id):
    """Copy every meeting tag on *child_session_id*'s ancestors (up to a reset boundary) onto the child itself,
    on the caller's write transaction. The child carries their content from now on, so its tag must not depend
    on the parent edge that deleting an ancestor nulls. Rows are only added (``INSERT OR IGNORE``): tags stay
    monotonic, and a /new reset child, which starts empty, copies nothing."""
    link = _link(conn, child_session_id)
    if link is None or link[1]:
        return
    _copy_lineage_tags(conn, child_session_id, link[0])


def inherit_meeting_tags(conn, session_id, source_session_id):
    """Copy every meeting tag of *source_session_id*'s lineage onto *session_id* (a delegation parent receiving a
    child's summary), on the caller's write transaction; ``agent.meeting_recall.inherit_meeting`` for a managed
    worker. Rows are only added. Returns whether the source lineage held any tag."""
    if not lineage_meeting_tagged(conn, source_session_id):
        return False
    _copy_lineage_tags(conn, session_id, source_session_id)
    return True


def _copy_lineage_tags(conn, target_session_id, start):
    target = meeting_tag_session_prefix(target_session_id)
    current, seen = start, {target_session_id}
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
