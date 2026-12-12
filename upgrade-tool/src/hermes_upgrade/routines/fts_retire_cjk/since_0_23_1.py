"""Retire CJK without ever instantiating the old tokenizer."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    clear,
    has_meta,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "fts-retire-cjk"
SINCE = "0.23.1"


C = "messages_fts_cjk"
NAMES = (C, C + "_src", *f.triggers(C), *(C + "_" + s for s in f.SHADOWS))


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    marks = ",".join("?" for _ in NAMES)
    return (
        db.execute(f"SELECT 1 FROM sqlite_master WHERE name IN ({marks}) LIMIT 1", NAMES).fetchone()
        is not None
    )


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:170-224; changes: F04/F06 unknown and
# occupied guards, engine owns transaction, scope fatal errors to the open.
# Copied from hermes-agent v0.23.1 hermes_state_fts.py:170-224; changes: F04/F06 guards; scope fatal errors.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    parent = f.stored(db, C, "table")
    # Copied from hermes-agent v0.23.0 hermes_state_fts.py:47-54; changes: normalize stored form.
    if parent and parent != (
        "CREATE VIRTUAL TABLE messages_fts_cjk USING fts5(content,tool_name,tool_calls,"
        "content='messages_fts_cjk_src',content_rowid='id',tokenize='cjk_unicode61')"
    ):
        state.hold("F04", "Unexpected CJK table; kept existing objects.")
        return
    shadows = []
    for suffix in f.SHADOWS:
        name = f"{C}_{suffix}"
        if not f.stored(db, name, "table"):
            continue
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name=? COLLATE NOCASE", ("fts_v22_trash_" + name,)
        ).fetchone():
            state.hold("F06", "CJK trash destination occupied; retained the old index.")
            return
        if not f.recognizable_shadow(db, C, suffix):
            state.hold("F04", "Unexpected CJK shadow definition; retained the old index.")
            return
        shadows.append(name)
    try:
        _retire(db, shadows)
    except Error:
        state.stop("F06", "CJK retirement failed; rolled back this group and stopped the open.")


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:199-224; changes: SQL on the
# staged atomic group, prevalidated exact shadow set, reset writable_schema on errors.
# Copied from hermes-agent v0.23.1 hermes_state_fts.py:199-224; changes: staged adaptation (see above).
def _retire(db: Connection, shadows: list[str]) -> None:
    with sqlitex.savepoint(db):
        f.detach(db, C)
        db.execute("DROP VIEW IF EXISTS messages_fts_cjk_src")
        if has_meta(db):
            clear(db, "fts_cjk_stale", "fts_cjk_rebuild_high_water", "fts_cjk_rebuild_progress")
        db.execute("PRAGMA writable_schema=ON")
        try:
            db.execute("DELETE FROM sqlite_master WHERE type='table' AND name='messages_fts_cjk'")
        finally:
            db.execute("PRAGMA writable_schema=RESET")
        db.execute("PRAGMA legacy_alter_table=ON")
        try:
            for name in shadows:
                db.execute(f"ALTER TABLE {name} RENAME TO fts_v22_trash_{name}")
        finally:
            db.execute("PRAGMA legacy_alter_table=OFF")
