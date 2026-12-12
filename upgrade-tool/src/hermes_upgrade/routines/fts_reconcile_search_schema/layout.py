"""Recognize only the released FTS layouts; inspect sqlite_master without loading tokenizers."""

import re
from sqlite3 import Connection, OperationalError

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, clear, present

from .ddl import FTS_SQL, FTS_TRIGRAM_SQL, FTS_VTABLE_LAYOUTS, LEGACY_FTS_SQL, LEGACY_FTS_TRIGRAM_SQL

WORD = "messages_fts"
TRI = "messages_fts_trigram"
SHADOWS = ("content", "data", "docsize", "idx", "config")
HIGH = "fts_rebuild_high_water"
PROGRESS = "fts_rebuild_progress"
RETIRED = "fts_tool_full_content_high_water"


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:19-30; changes: combine normalization.
def normalize(sql: str) -> str:
    collapsed = re.sub(r"\s*([(),])\s*", r"\1", " ".join(sql.split()))
    return re.sub(r'^CREATE (VIRTUAL TABLE|VIEW) "([^"]+)"', r"CREATE \1 \2", collapsed)


VIEW = normalize("CREATE VIEW " + FTS_SQL.split("CREATE VIEW IF NOT EXISTS ")[1].split(";")[0])


# Original: local adapter for staged state-open work.
def stored(db: Connection, name: str, kind: str | None = None) -> str:
    row = db.execute(
        "SELECT sql FROM sqlite_master WHERE name=? AND (? IS NULL OR type=?)", (name, kind, kind)
    ).fetchone()
    return normalize(row[0]) if row and row[0] else ""


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:242-256; changes: use exact-name catalog helper.
def inline(db: Connection) -> bool:
    sql = stored(db, WORD, "table")
    return bool(sql and "tool_name" not in sql)


# Original: local adapter for staged state-open work.
def known(db: Connection, table: str) -> bool:
    return stored(db, table, "table") in FTS_VTABLE_LAYOUTS[table]


# Original: local adapter for staged state-open work.
def triggers(table: str) -> tuple[str, ...]:
    return tuple(f"{table}_{suffix}" for suffix in ("insert", "delete", "update"))


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:299-304; changes: optional
# suppression for stale/incapable detachment, not for explicit replacement migrations.
# Copied from hermes-agent v0.23.1 hermes_state_fts.py:299-304; changes: suppress only in best-effort callers.
def detach(db: Connection, table: str, *, best_effort: bool = False) -> None:
    for name in triggers(table):
        try:
            db.execute(f"DROP TRIGGER IF EXISTS {name}")
        except OperationalError:
            if not best_effort:
                raise


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:229-235; changes: fixed trigger sets.
def gap(db: Connection, table: str) -> bool:
    return (
        db.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name IN (?,?,?)",
            triggers(table),
        ).fetchone()[0]
        < 3
    )


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:230-240; changes: fold both capability errors.
def unavailable(error: OperationalError) -> bool:
    text = str(error).lower()
    return ("no such module" in text and "fts5" in text) or "no such tokenizer: trigram" in text


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:431-460; changes: no live flags/logging;
# honor injected machine capability on an otherwise capable test library.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:431-460; changes: no live flags; injected limits.
def probe(db: Connection, table: str, state: State | None = None) -> bool | None:
    try:
        db.execute(f"SELECT * FROM {table} LIMIT 0")
        return None if state is not None and table == TRI and not state.extra.trigram else True
    except UnicodeDecodeError:
        return None
    except OperationalError as error:
        if unavailable(error) or "decode to utf-8" in str(error).lower():
            return None
        if "no such table" in str(error).lower():
            return False
        raise


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:306-322; changes: execute individual
# statements, preserve unknown layouts under F04, and honor injected no-trigram capability.
# Copied from hermes-agent v0.23.1 hermes_state_fts.py:306-322; changes: staged adaptation (see above).
def ensure(db: Connection, table: str, legacy: bool, state: State | None = None) -> bool:
    if stored(db, table) and not known(db, table):
        raise UpgradeError(f"state.db: unrecognized {table} definition")
    if probe(db, table, state) is None:
        return False
    if table == WORD:
        ddl = LEGACY_FTS_SQL if legacy else FTS_SQL
    else:
        ddl = LEGACY_FTS_TRIGRAM_SQL if legacy else FTS_TRIGRAM_SQL
    try:
        for stmt in sqlitex.statements(ddl):
            if (
                state is not None
                and table == TRI
                and not state.extra.trigram
                and stmt.startswith("CREATE VIRTUAL TABLE")
            ):
                return False
            db.execute(stmt)
    except OperationalError as error:
        if unavailable(error):
            return False
        raise
    return True


# Original: recognize the complete FTS5 shadow DDL (not just columns) of selected released families.
def recognizable_shadow(db: Connection, family: str, suffix: str) -> bool:
    name = f"{family}_{suffix}"
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    if not row or not row[0]:
        return False
    full = re.fullmatch(
        rf"CREATE TABLE\s+(?:{name}|'{name}'|\"{name}\"|`{name}`|\[{name}\])\s*(.*)",
        row[0],
        re.IGNORECASE | re.DOTALL,
    )
    if full is None:
        return False
    shapes = {
        "data": ("(id integer primary key,block blob)",),
        "docsize": ("(id integer primary key,sz blob)",),
        "idx": ("(segid,term,pgno,primary key(segid,term))without rowid",),
        "config": ("(k primary key,v)without rowid",),
        "content": ("(id integer primary key,c0)",),
    }
    body = re.sub(r"\s*([(),])\s*", r"\1", " ".join(full[1].lower().split()))
    return (
        body in shapes[suffix]
        and not db.execute(
            "SELECT 1 FROM sqlite_master WHERE tbl_name=? AND type IN ('trigger','index')", (name,)
        ).fetchone()
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:416-429,631-640; changes: one family,
# optional DELETE on newly created inline base.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:416-429; changes: staged adaptation (see above).
def rebuild(db: Connection, table: str, legacy: bool = False, *, delete_first: bool = True) -> None:
    if legacy:
        if delete_first:
            db.execute(f"DELETE FROM {table}")
        db.execute(
            f"INSERT INTO {table}(rowid,content) SELECT id,COALESCE(content,'')||' '||"
            "COALESCE(tool_name,'')||' '||COALESCE(tool_calls,'') FROM messages"
        )
    else:
        db.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")


# Original: a current external layout with the retired marker takes the later full swap.
def marker_only_alignment(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5 and not present(db, "fts_stale") and known(db, WORD)
        and not inline(db) and present(db, RETIRED)
    )


# Original: local adapter for staged state-open work.
def reset(db: Connection) -> None:
    clear(db, HIGH, PROGRESS)
    clear(db, RETIRED)
