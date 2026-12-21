"""Remove a contradictory delegate marker and restore eligible trigram postings."""

from sqlite3 import Connection, Error, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema.ddl import eligible

ROUTINE = "sessions-reset-delegate-heal"
SINCE = "0.23.2"

# Copied from hermes-agent v0.23.2 hermes_state_schema.py:849-853; changes: inline JSON extraction.
POLLUTED = """session_key IS NOT NULL AND session_key != '' AND json_valid(model_config)
    AND CASE WHEN json_valid(model_config) THEN json_extract(model_config, '$._delegate_from') END IS NOT NULL
    AND CASE WHEN json_valid(model_config) THEN json_extract(model_config, '$._reset_from') END IS NOT NULL"""


# Original: safe immutable probe for sessions before column reconciliation.
def pending(db: Connection, state: State) -> bool:
    if not {"session_key", "model_config"} <= sqlitex.columns(db, "sessions").keys():
        return False
    try:
        return db.execute(f"SELECT 1 FROM sessions WHERE {POLLUTED} LIMIT 1").fetchone() is not None
    except OperationalError:
        return False


# Copied from hermes-agent v0.23.2 hermes_state_schema.py:842-865; changes: no logging; scope fatal SQL.
def run(db: Connection, state: State) -> None:
    updated = False
    try:
        with state.suppressed(OperationalError, source="v0.23.2:hermes_state_schema.py:854-863"):
            ids = [row[0] for row in db.execute(f"SELECT id FROM sessions WHERE {POLLUTED}")]
            if not ids:
                return
            db.execute(
                "UPDATE sessions SET model_config=json_remove(model_config,'$._delegate_from') "
                f"WHERE {POLLUTED}"
            )
            updated = True
    except Error:
        state.stop("S11", "Reset-row marker repair failed; open stopped.")
    if not updated:
        return
    try:
        _index(db, state, ids)
    except Error:
        state.stop("F04", "Reset-row search indexing failed after marker repair; open stopped.")


# Copied from hermes-agent v0.23.2 hermes_state_schema.py:867-886; changes: staged capability probe.
def _index(db: Connection, state: State, ids: list[str]) -> None:
    if f.inline(db) or not f.probe(db, f.TRI, state):
        return
    marks = ", ".join("?" for _ in ids)
    db.execute(
        "INSERT INTO messages_fts_trigram(rowid, content, tool_name) "
        "SELECT m.id, m.content, m.tool_name FROM messages m JOIN sessions s ON s.id = m.session_id "
        f"WHERE m.session_id IN ({marks}) AND m.role <> 'tool' AND {eligible('s.')} "
        "AND (m.id > COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta "
        "WHERE key = 'fts_rebuild_high_water'), -1) "
        "OR m.id <= COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta "
        "WHERE key = 'fts_rebuild_progress'), -1)) "
        "AND NOT EXISTS (SELECT 1 FROM messages_fts_trigram_docsize d WHERE d.id = m.id)",
        ids,
    )
