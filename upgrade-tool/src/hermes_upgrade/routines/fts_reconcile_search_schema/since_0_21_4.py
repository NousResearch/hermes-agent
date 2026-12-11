"""Detach stale writers before the ladder and restore the chosen layout after it."""

from sqlite3 import Connection, DatabaseError

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    clear,
    cursor_value,
    present,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "fts-reconcile-search-schema"
SINCE = "0.21.4"


FAMILIES = (f.WORD, f.TRI)


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.fts5:
        return any(sqlitex.trigger_exists(db, name) for t in FAMILIES for name in f.triggers(t))
    if not sqlitex.table_exists(db, "messages"):
        return False
    return present(db, "fts_stale") or any(
        not sqlitex.table_exists(db, t)
        or f.gap(db, t)
        or (not f.inline(db) and not sqlitex.view_exists(db, t + "_src"))
        for t in FAMILIES
        if t == f.WORD or state.extra.trigram
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:962-971; changes: validate F04/F06 before ladder.
def run_detach(db: Connection, state: State) -> None:
    # Validate before the ladder can publish a stamp, or a repair can discard a partial frontier.
    if state.extra.fts5:
        try:
            for table in FAMILIES:
                if f.stored(db, table) and not f.known(db, table):
                    raise UpgradeError("Unknown search table")
                _orphans(db, table, check_only=True)
            if present(db, f.HIGH) and cursor_value(db, f.HIGH) > 0:
                cursor_value(db, f.PROGRESS)
        except UpgradeError:
            state.extra.search_blocked = True
            state.hold("F04", "Unexpected search object; retained the existing index family.")
            return
        except ValueError, TypeError:
            state.extra.search_blocked = True
            state.hold("F06", "Invalid search frontier; retained the recorded progress.")
            return
    if not state.extra.fts5 or present(db, "fts_stale"):
        for t in FAMILIES:
            f.detach(db, t)


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:131-161; changes: validate shadow names.
def _orphans(db: Connection, table: str, *, check_only: bool = False) -> bool:
    if sqlitex.table_exists(db, table):
        return False
    repaired = False
    for suffix in f.SHADOWS:
        name = table + "_" + suffix
        if sqlitex.table_exists(db, name):
            cols = sqlitex.columns(db, name)
            if (
                not {
                    "data": {"id", "block"},
                    "docsize": {"id", "sz"},
                    "idx": {"segid", "term", "pgno"},
                    "content": {"id", "c0"},
                    "config": {"k", "v"},
                }[suffix]
                <= cols.keys()
            ):
                raise UpgradeError(f"state.db: unexpected {name} collision")
            if not check_only:
                db.execute(f"DROP TABLE {name}")
            repaired = True
    return repaired


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:616-665; changes: savepoint; clear before rebuild.
def _stale(db: Connection, legacy: bool, trigram: bool) -> None:
    for t in FAMILIES:
        if sqlitex.table_exists(db, t) and not f.known(db, t):
            raise UpgradeError(f"state.db: unknown stale {t}")
        f.detach(db, t)
    if trigram:
        db.execute("DROP TABLE IF EXISTS messages_fts_trigram")
    db.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
    db.execute("DROP TABLE IF EXISTS messages_fts")
    if not legacy:
        f.reset(db)
    clear(db, "fts_stale", "fts_rebuild_deferral")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1236-1293; changes: cached probes; later cleanup.
def run_ensure(db: Connection, state: State) -> None:
    if state.extra.search_blocked or not state.extra.fts5 or not pending(db, state):
        return
    legacy = f.inline(db)
    stale = present(db, "fts_stale")
    trigram = state.extra.trigram and (not stale or not legacy or sqlitex.table_exists(db, f.TRI))
    tables = FAMILIES if trigram else (f.WORD,)
    repaired = [t for t in tables if _orphans(db, t)]
    if stale:
        # A failed recovery must leave canonical writes detached and the stale marker intact.
        try:
            with sqlitex.savepoint(db):
                _stale(db, legacy, trigram)
                _populate(db, tables, legacy, True)
        except DatabaseError:
            state.hold("F04", "Stale index recovery failed; search triggers remain detached.")
        return
    _populate(db, tables, legacy, bool(repaired) or any(f.gap(db, t) for t in tables))


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1241-1293; changes: use probed capabilities.
def _populate(db: Connection, tables: tuple[str, ...], legacy: bool, rebuild: bool) -> None:
    for t in tables:
        f.ensure(db, t, legacy)
    if rebuild:
        for t in tables:
            f.rebuild(db, t, legacy)
        if not legacy:
            clear(db, f.HIGH, f.PROGRESS)
