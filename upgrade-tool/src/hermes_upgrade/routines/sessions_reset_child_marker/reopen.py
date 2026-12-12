"""The child UPDATE inside one selected reopen; transaction ownership stays with its caller."""

from sqlite3 import Connection

from hermes_upgrade import RELEASES

_REASONS = ("session_reset", "session_switch", "idle", "daily", "suspended", "resume_pending_expired")
_GUARDED = RELEASES.index("0.21.2")
_NARROW = RELEASES.index("0.21.4")


# Copied from hermes-agent v2026.9.11 hermes_state_common.py:37-48; changes: fixed column and keys.
def _guarded_marker(key: str) -> str:
    return (
        "json_extract((CASE WHEN json_valid(child.model_config) "
        f"THEN child.model_config ELSE json_object() END), '$.{key}')"
    )


# Copied from hermes-agent v2026.8.13 hermes_state_common.py:118-134; changes: fixed alias.
def _legacy_edge() -> str:
    placeholders = ",".join("?" for _ in _REASONS)
    return (
        "EXISTS (SELECT 1 FROM sessions p"
        "            WHERE p.id = child.parent_session_id"
        f"            AND p.end_reason IN ({placeholders})"
        "            AND child.session_key IS NOT NULL"
        "            AND child.session_key != ''"
        "            AND child.session_key = p.session_key)"
    )


# Copied from hermes-agent v2026.9.21 hermes_state_sessions.py:491-497; changes: predicate reusable by notice.
def _narrow_edge() -> str:
    return (
        f"{_guarded_marker('_branched_from')} IS NULL "
        f"AND {_guarded_marker('_delegate_from')} IS NULL "
        "AND COALESCE(child.source, '') != 'tool' "
        "AND child.started_at >= (SELECT p.started_at FROM sessions p "
        "WHERE p.id = child.parent_session_id)"
    )


# Original: compare the two tagged selectors on pre-reopen data, using SQL's three-valued logic.
def has_excluded_legacy_edge(db: Connection) -> bool:
    return bool(
        db.execute(
            f"SELECT 1 FROM sessions AS child WHERE {_guarded_marker('_reset_from')} IS NULL "
            f"AND {_legacy_edge()} AND ({_narrow_edge()}) IS NOT TRUE LIMIT 1",
            _REASONS,
        ).fetchone()
    )


# Also v2026.9.11:hermes_state_sessions.py:454-460; v2026.9.21:hermes_state_sessions.py:487-497.
# Copied from hermes-agent v2026.8.13 hermes_state.py:5167-5176; changes: choose target predicate.
def stamp_for_reopen(db: Connection, target: str, parent: str) -> None:
    """Stamp one parent's children inside the caller's reopen transaction; let failures escape.

    Call before clearing the parent's end_reason. The caller rolls back the complete
    reopen on error (including preceding writes), as the release writer does.
    """
    if not db.in_transaction:
        raise ValueError("reset-child stamping requires the active reopen transaction")
    index = RELEASES.index(target)
    marker = (
        _guarded_marker("_reset_from")
        if index >= _GUARDED
        else "json_extract(COALESCE(child.model_config, '{}'), '$._reset_from')"
    )
    narrow = f"AND {_narrow_edge()} " if index >= _NARROW else ""
    db.execute(
        "UPDATE sessions AS child SET model_config = json_set("
        "COALESCE(child.model_config, '{}'), '$._reset_from', child.parent_session_id) "
        f"WHERE child.parent_session_id = ? AND {marker} IS NULL {narrow}AND {_legacy_edge()}",
        (parent, *_REASONS),
    )
