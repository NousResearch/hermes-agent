"""Detach stale writers before the ladder and restore the chosen layout after it."""

from sqlite3 import Connection, DatabaseError, Error, OperationalError

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, clear, present, retains_cjk

from . import layout as f

ROUTINE = "fts-reconcile-search-schema"
SINCE = "0.21.4"
FAMILIES = (f.WORD, f.TRI)


CJK = "messages_fts_cjk"


# Original: read-only eligibility probe for this slot, including orphan cleanup without trigram.
def pending(db: Connection, state: State) -> bool:
    stale = present(db, "fts_stale")
    if retains_cjk(state.target) and stale and any(f.stored(db, name, "trigger") for name in f.triggers(CJK)):
        return True
    if retains_cjk(state.target) and state.extra.fts5 and _shadow_rows(db, CJK):
        return True
    if not state.extra.fts5:
        return any(f.stored(db, name, "trigger") for t in FAMILIES for name in f.triggers(t))
    if not sqlitex.table_exists(db, "messages"):
        return False
    return present(db, "fts_stale") or any(
        _shadow_rows(db, t)
        or (not f.inline(db) and not f.stored(db, t + "_src", "view"))
        or ((t == f.WORD or state.extra.trigram) and (f.probe(db, t, state) is False or f.gap(db, t)))
        for t in FAMILIES
    )


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:224-228; changes: staged CJK detach.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:962-971; changes: validate F04 before ladder.
def run_detach(db: Connection, state: State) -> None:
    if state.extra.fts5:
        try:
            for table in FAMILIES:
                _validate(db, table)
        except UpgradeError:
            state.extra.search_blocked = True
            state.hold("F04", "Unexpected search object; retained the existing index family.")
            return
    # Alignment, stale recovery and trigger-gap bootstrap can discard the frontier without reading it.
    # Only the later rebuild worker validates progress that survives those paths.
    if not state.extra.fts5 or present(db, "fts_stale"):
        for table in FAMILIES:
            f.detach(db, table, best_effort=True)
    if retains_cjk(state.target) and present(db, "fts_stale"):
        for name in f.triggers(CJK):
            with state.suppressed(OperationalError, source="v0.23.0:hermes_state_schema.py:224-228"):
                db.execute(f"DROP TRIGGER IF EXISTS {name}")


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:131-152; changes: return selected names only.
def _shadow_rows(db: Connection, table: str) -> tuple[str, ...]:
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? AND sql LIKE 'CREATE VIRTUAL TABLE%'",
        (table,),
    ).fetchone():
        return ()
    names = tuple(f"{table}_{suffix}" for suffix in f.SHADOWS)
    marks = ",".join("?" for _ in names)
    return tuple(
        row[0]
        for row in db.execute(
            f"SELECT name FROM sqlite_master WHERE type='table' AND name IN ({marks})", names
        )
    )


# Original: F04 safety gate before destructive cleanup or a case-insensitive CREATE collision.
def _validate(db: Connection, table: str) -> None:
    if f.stored(db, table) and not f.known(db, table):
        raise UpgradeError("Unknown search table")
    names = (table, *(f"{table}_{suffix}" for suffix in f.SHADOWS))
    marks = ",".join("?" for _ in names)
    if any(
        name not in names or kind != "table"
        for name, kind in db.execute(
            f"SELECT name,type FROM sqlite_master WHERE name COLLATE NOCASE IN ({marks})", names
        )
    ):
        raise UpgradeError("Ambiguous search-table name")
    for name in _shadow_rows(db, table):
        if not f.recognizable_shadow(db, table, name.rsplit("_", 1)[1]):
            raise UpgradeError("Unknown orphan shadow definition")


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:131-161 and
# hermes_state_schema.py:1241-1249; changes: only validated F04 families; store the pre-cleanup layout.
# Copied from hermes-agent v0.23.1 hermes_state_fts.py:131-161; changes: F04 guards; record repaired families.
def prepare(db: Connection, state: State) -> None:
    if state.extra.search_blocked or not state.extra.fts5 or state.extra.orphan_families is not None:
        return
    try:
        for table in FAMILIES:
            _validate(db, table)
    except UpgradeError:
        state.extra.search_blocked = True
        state.hold("F04", "Unexpected search object; retained the existing index family.")
        return
    state.extra.legacy_fts = f.inline(db)
    repaired = []
    try:
        for table in FAMILIES:
            names = _shadow_rows(db, table)
            for name in names:
                db.execute(f"DROP TABLE {sqlitex.q(name)}")
            if names:
                repaired.append(table)
        if retains_cjk(state.target):
            _clean_cjk_orphans(db, state)
    except Error:
        state.stop("F04", "Orphan search-table cleanup failed; open stopped.")
    state.extra.orphan_families = tuple(repaired)


# Copied from hermes-agent v0.23.0 hermes_state_fts.py:246-276; changes: preserve unknown F04 shadows.
def _clean_cjk_orphans(db: Connection, state: State) -> None:
    names = _shadow_rows(db, CJK)
    if any(not f.recognizable_shadow(db, CJK, name.rsplit("_", 1)[1]) for name in names):
        state.hold("F04", "Unexpected CJK orphan shadow; retained the existing family.")
        state.extra.search_blocked = True
        return
    for name in names:
        db.execute(f"DROP TABLE {sqlitex.q(name)}")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:616-665; changes: savepoint,
# stopped-process admission, injected capability, scope failures as unsettled F04 work.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:616-665; changes: savepoint; no live admission.
def _stale(db: Connection, state: State, legacy: bool) -> None:
    try:
        trigram = f.probe(db, f.TRI, state) is True
    except DatabaseError, UnicodeDecodeError:
        trigram = True
    else:
        trigram = trigram or (not legacy and state.extra.trigram)
    try:
        with sqlitex.savepoint(db):
            for table in FAMILIES:
                f.detach(db, table)
            if trigram:
                db.execute("DROP TABLE IF EXISTS messages_fts_trigram")
            db.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
            db.execute("DROP TABLE IF EXISTS messages_fts")
            tables = FAMILIES if trigram else (f.WORD,)
            for table in tables:
                f.ensure(db, table, legacy)
            for table in tables:
                f.rebuild(db, table, legacy, delete_first=not legacy or table == f.TRI)
            if not legacy:
                f.reset(db)
            clear(db, "fts_stale", "fts_rebuild_deferral")
    except DatabaseError:
        for table in FAMILIES:
            f.detach(db, table, best_effort=True)
        state.hold("F04", "Stale index recovery failed; search triggers remain detached.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1241-1290,1295-1317; changes:
# pre-alignment preparation is shared with the earlier slot; staged database needs no admission lock.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1241-1290; changes: staged adaptation (see above).
def run_ensure(db: Connection, state: State) -> None:
    prepare(db, state)
    if state.extra.search_blocked or not state.extra.fts5 or not sqlitex.table_exists(db, "messages"):
        return
    try:
        _init(db, state)
    except Error:
        state.stop("F04", "Search schema initialization failed; open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1250-1290; changes: dispatch
# after orphan preparation, with no cross-process admission on a stopped staged store.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1250-1290; changes: staged adaptation (see above).
def _init(db: Connection, state: State) -> None:
    legacy = bool(state.extra.legacy_fts)
    if present(db, "fts_stale"):
        _stale(db, state, legacy)
        return
    repaired = state.extra.orphan_families or ()
    word_gap = f.gap(db, f.WORD) or f.WORD in repaired
    tri_gap = f.gap(db, f.TRI) or f.TRI in repaired
    if not f.ensure(db, f.WORD, legacy, state):
        return
    trigram = f.ensure(db, f.TRI, legacy, state)
    if word_gap or (trigram and tri_gap):
        for table in FAMILIES if trigram else (f.WORD,):
            f.rebuild(db, table, legacy)
        if not legacy:
            clear(db, f.HIGH, f.PROGRESS)
