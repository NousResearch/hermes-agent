"""Keep the pre-retirement CJK family and detach its unusable sync triggers."""

from sqlite3 import Connection, DatabaseError, OperationalError

from hermes_upgrade.passes.state_open_memory import State, present
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "fts-reconcile-cjk"
SINCE = "0.21.3"
CJK = "messages_fts_cjk"
# Copied from hermes-agent v0.23.0 hermes_state_fts.py:47-54; changes: sqlite_master form.
_NATIVE_TABLE = f.normalize("""CREATE VIRTUAL TABLE messages_fts_cjk USING fts5(
    content, tool_name, tool_calls,
    content='messages_fts_cjk_src', content_rowid='id', tokenize='cjk_unicode61'
)""")


# Copied from hermes-agent v2026.9.14 hermes_state_fts.py:249-251; changes: reusable exact lookup.
def native_table_exists(db: Connection) -> bool:
    row = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (CJK,)).fetchone()
    return row is not None


# Copied from hermes-agent v2026.9.14 hermes_state_fts.py:249-276; changes: separate read-only predicate.
def live(db: Connection) -> list[str]:
    if not native_table_exists(db):
        return []
    return [r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name IN (?,?,?)", f.triggers(CJK)
    )]


# Original: recognize the stored virtual declaration without asking SQLite to load its tokenizer.
def native_external(db: Connection) -> bool:
    return f.stored(db, CJK, "table") == _NATIVE_TABLE and f.known(db, f.WORD) and not f.inline(db)


# Original: capable external base eligibility; stale recovery also runs CJK ensure on success.
def pending(db: Connection, state: State) -> bool:
    return bool(
        state.extra.fts5 and not present(db, "fts_stale") and not f.inline(db)
        and f.probe(db, f.WORD, state) is True and live(db)
    )


# Copied from hermes-agent v2026.9.14 hermes_state_fts.py:249-285; changes: no native loader.
def detach_unavailable(db: Connection, state: State) -> None:
    with state.suppressed(OperationalError, source="v2026.9.14:hermes_state_fts.py:249-285"):
        if names := live(db):
            db.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, '1') "
                "ON CONFLICT(key) DO UPDATE SET value = '1'",
                ("fts_cjk_stale",),
            )
            for name in names:
                db.execute(f"DROP TRIGGER IF EXISTS {name}")
                state.extra.native_detached = True


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:1260-1310; changes: staged guard, no holder flags.
def run(db: Connection, state: State) -> None:
    if state.extra.search_blocked:
        return
    try:
        if pending(db, state):
            detach_unavailable(db, state)
    except DatabaseError:
        state.stop("F04", "CJK trigger reconciliation failed; open stopped.")
