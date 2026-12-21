"""Schema 30 ordered search conversions on a private staged store."""

from sqlite3 import Connection, DatabaseError, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, cursor_value, ladder_version, present, put
from hermes_upgrade.routines import early_fts_ddl as ddl
from hermes_upgrade.routines import floor_search as floor
from hermes_upgrade.routines.fts_reconcile_search_schema import layout, prepare

TOOL_HIGH = "fts_tool_full_content_high_water"


# Copied from hermes-agent v2026.9.11 hermes_state_schema.py:1127-1163; changes: validate orphan definitions.
def reconcile_212(db: Connection, state: State) -> None:
    prepare(db, state)
    if not state.extra.search_blocked:
        floor.ensure(db, state, enabled_gap_only=True, probe_trigram=True)


# Original: early bounds have different fresh and absent-index gates.
def bound_pending(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5
        and sqlitex.table_exists(db, "messages")
        and not present(db, floor.STALE)
        and not present(db, TOOL_HIGH)
        and (state.target == "0.21.1" or bool(floor._stored(db, floor.WORD, "table")))
    )


# From 0.21.2 omit absent-index migration per v2026.9.11 hermes_state_schema.py:333-366.
# Copied from hermes-agent v2026.9.7 hermes_state_schema.py:269-319; changes: staged savepoint.
def bound(db: Connection, state: State) -> None:
    if state.target != "0.21.1":
        prepare(db, state)
    if not bound_pending(db, state) or state.extra.search_blocked:
        return
    inline = floor._inline(db)
    tri = inline and bool(floor._stored(db, floor.TRI, "table"))
    families = floor.FAMILIES if tri else (floor.WORD,)
    state.extra.early_word_gap = bool(
        floor._stored(db, floor.WORD, "table")
        and db.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
        and any(floor._gap(db, family) for family in families)
    )
    try:
        with sqlitex.savepoint(db):
            high = db.execute("SELECT COALESCE(MAX(id),0) FROM messages").fetchone()[0]
            put(db, TOOL_HIGH, str(high))
            for family in families:
                for name in floor._triggers(family):
                    db.execute(f"DROP TRIGGER IF EXISTS {name}")
                floor._install(db, state, family, inline=inline)
    except DatabaseError:
        state.stop("F04", "Bounded tool trigger swap failed; open stopped.")


# Original: rung 30 skips inline and old external tool_calls projections.
def rung_pending(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5
        and 25 <= ladder_version(db, state) < 30
        and not floor._inline(db)
        and bool(sql := floor._stored(db, floor.TRI, "table"))
        and "tool_calls" not in sql
    )


# 0.21.2 uses the guarded source of v2026.9.11 hermes_state_schema.py:375-401.
# Copied from hermes-agent v2026.9.7 hermes_state_schema.py:327-353; changes: no live contention.
def rung(db: Connection, state: State) -> None:
    if not rung_pending(db, state) or state.extra.search_blocked:
        return
    try:
        if layout.probe(db, floor.TRI, state) is not True or not layout.known(db, floor.TRI):
            state.extra.search_blocked = True
            state.hold("F04", "Cannot inspect existing trigram index; version withheld.")
            return
        layout.detach(db, floor.TRI)
        db.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
        if not floor._install(db, state, floor.TRI, inline=False):
            state.extra.search_blocked = True
            state.hold("F04", "Trigram index unavailable; version withheld.")
            return
        floor._rebuild(db, floor.TRI, inline=False)
        state.extra.rung_30_rebuilt_trigram = True
    except DatabaseError:
        state.stop("F04", "Trigram ladder rebuild failed; open stopped.")


# Original: early version publication is gated independently of the layout stamp.
def advance_pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and 25 <= ladder_version(db, state) < 30


# Copied from hermes-agent v2026.9.7 hermes_state_schema.py:957-961; changes: rung hold gates publication.
def advance(db: Connection, state: State) -> None:
    if advance_pending(db, state) and not state.extra.search_blocked:
        db.execute("UPDATE schema_version SET version=30")


# Copied from hermes-agent v2026.9.7 hermes_state_search.py:208-245; changes: separate projections; F07.
def _index(db: Connection, state: State, low: int, high: int, *, boundary: int | None = None) -> None:
    raw = "m.content"
    args = (low, high)
    sweep = boundary is not None
    if sweep:
        raw = (
            "CASE WHEN m.role='tool' AND m.id>? THEN substr(COALESCE(m.content,''),1,8192) ELSE m.content END"
        )
        args = (boundary, low, high)
    suffix = " AND NOT EXISTS (SELECT 1 FROM messages_fts_docsize d WHERE d.id=m.id)" if sweep else ""
    db.execute(
        f"INSERT INTO messages_fts(rowid,content,tool_name,tool_calls) SELECT m.id,{raw},"
        "m.tool_name,m.tool_calls FROM messages m WHERE m.id>? AND m.id<=?" + suffix,
        args,
    )
    if (sweep or not state.extra.rung_30_rebuilt_trigram) and layout.probe(db, floor.TRI, state) is True:
        predicate = (
            ddl.fts_trigram_session_sql if state.target == "0.21.1" else ddl.fts_trigram_session_sql_212
        )("s")
        suffix = (
            " AND NOT EXISTS (SELECT 1 FROM messages_fts_trigram_docsize d WHERE d.id=m.id)" if sweep else ""
        )
        db.execute(
            "INSERT INTO messages_fts_trigram(rowid,content,tool_name) SELECT m.id,m.content,m.tool_name "
            "FROM messages m JOIN sessions s ON s.id=m.session_id WHERE m.id>? AND m.id<=? "
            f"AND m.role<>'tool' AND {predicate}" + suffix,
            (low, high),
        )


# Copied from hermes-agent v2026.9.7 hermes_state_search.py:254-327; changes: drain claims offline.
def finish(db: Connection, state: State) -> None:
    if not floor.finish_pending(db, state):
        return
    try:
        high = cursor_value(db, floor.HIGH)
        while present(db, floor.PROGRESS):
            low = cursor_value(db, floor.PROGRESS)
            if low >= high:
                break
            upper = min(low + 500, high)
            try:
                with sqlitex.savepoint(db):
                    _index(db, state, low, upper)
                    db.execute("UPDATE state_meta SET value=? WHERE key=?", (str(upper), floor.PROGRESS))
            except OperationalError as error:
                floor.chunk_failed(state, error)
                return
        if high > 0 and not present(db, floor.PROGRESS):
            state.hold("F06", "Unsettled FTS frontier; retained the last committed progress.")
            return
        with sqlitex.savepoint(db):
            _index(db, state, high - 1000, high + 1000, boundary=high)
            db.execute("DELETE FROM state_meta WHERE key IN (?,?)", (floor.HIGH, floor.PROGRESS))
    except DatabaseError:
        state.stop("F06", "FTS rebuild SQL failed; open stopped after the last committed progress.")
    except ValueError, TypeError, OverflowError:
        state.hold("F06", "Unsettled FTS frontier; retained the last committed progress.")
