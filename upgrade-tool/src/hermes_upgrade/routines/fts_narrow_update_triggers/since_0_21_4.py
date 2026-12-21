"""Replace broad FTS UPDATE triggers, including the pre-retirement CJK candidate."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State, present, put
from hermes_upgrade.routines.fts_reconcile_cjk import CJK, detach_unavailable
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "fts-narrow-update-triggers"
SINCE = "0.21.4"


# Copied from hermes-agent v2026.9.21 hermes_state_schema.py:238-281; changes: staged eligibility.
def _broad(db: Connection, state: State) -> list[str]:
    if not state.extra.fts5 or present(db, "fts_stale") or f.probe(db, f.WORD, state) is not True:
        return []
    names = (f.WORD + "_update", f.TRI + "_update") + (() if f.inline(db) else (CJK + "_update",))
    placeholders = ", ".join("?" for _ in names)
    rows = db.execute(
        f"SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND name IN ({placeholders})",
        names,
    )
    return [name for name, sql in rows if _needs_narrowing(sql)]


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:238-245; changes: none.
def _needs_narrowing(sql: str | None) -> bool:
    normalized = " ".join((sql or "").upper().split())
    return "AFTER UPDATE ON " in normalized and "AFTER UPDATE OF " not in normalized


# Original: expose the read-only selection.
def pending(db: Connection, state: State) -> bool:
    return bool(_broad(db, state))


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:439-451; changes: separate caught statements.
def _quarantine(db: Connection, state: State) -> None:
    with state.suppressed(Exception, source="v0.23.0:hermes_state_schema.py:444-447"):
        put(db, "fts_cjk_stale", "1")
    with state.suppressed(Exception, source="v0.23.0:hermes_state_schema.py:448-451"):
        db.execute("DROP TRIGGER IF EXISTS messages_fts_cjk_update")


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:251-289; changes: staged SQL and scoped stop.
def run(db: Connection, state: State) -> None:
    if state.extra.search_blocked:
        return
    try:
        if not (broad := _broad(db, state)):
            return
        legacy = f.inline(db)
        for name in broad:
            db.execute(f"DROP TRIGGER IF EXISTS {name}")
        for table in (f.WORD, f.TRI):
            f.ensure(db, table, legacy, state)
        if CJK + "_update" in broad:
            try:
                detach_unavailable(db, state)
            except Exception:
                _quarantine(db, state)
                raise
            sql = f.stored(db, CJK + "_update", "trigger")
            if not sql or _needs_narrowing(sql):
                _quarantine(db, state)
    except Error:
        state.stop("F04", "FTS update trigger narrowing failed; open stopped.")
