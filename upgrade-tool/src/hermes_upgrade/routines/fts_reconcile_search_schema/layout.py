"""Recognize only the released FTS layouts; inspect sqlite_master without loading tokenizers."""

import re
from sqlite3 import Connection

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import clear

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
def stored(db: Connection, name: str) -> str:
    row = db.execute("SELECT sql FROM sqlite_master WHERE name=?", (name,)).fetchone()
    return normalize(row[0]) if row and row[0] else ""


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:327-379; changes: infer from stored word DDL.
def inline(db: Connection) -> bool:
    sql = stored(db, WORD)
    return bool(sql and "tool_name" not in sql)


# Original: local adapter for staged state-open work.
def known(db: Connection, table: str) -> bool:
    return stored(db, table) in FTS_VTABLE_LAYOUTS[table]


# Original: local adapter for staged state-open work.
def triggers(table: str) -> tuple[str, ...]:
    return tuple(f"{table}_{suffix}" for suffix in ("insert", "delete", "update"))


# Copied from hermes-agent v0.23.1 hermes_state_fts.py:299-304; changes: one family at a time.
def detach(db: Connection, table: str) -> None:
    for name in triggers(table):
        db.execute(f"DROP TRIGGER IF EXISTS {name}")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1241-1293; changes: use probed capabilities.
def gap(db: Connection, table: str) -> bool:
    return any(not sqlitex.trigger_exists(db, name) for name in triggers(table))


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1241-1293; changes: use probed capabilities.
def ensure(db: Connection, table: str, legacy: bool) -> None:
    if stored(db, table) and not known(db, table):
        raise UpgradeError(f"state.db: unrecognized {table} definition")
    if table == WORD:
        ddl = LEGACY_FTS_SQL if legacy else FTS_SQL
    else:
        ddl = LEGACY_FTS_TRIGRAM_SQL if legacy else FTS_TRIGRAM_SQL
    for stmt in sqlitex.statements(ddl):
        db.execute(stmt)


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:416-429; changes: single family.
def rebuild(db: Connection, table: str, legacy: bool = False) -> None:
    if legacy:
        db.execute(f"DELETE FROM {table}")
        db.execute(
            f"INSERT INTO {table}(rowid,content) SELECT id,COALESCE(content,'')||' '||"
            "COALESCE(tool_name,'')||' '||COALESCE(tool_calls,'') FROM messages"
        )
    else:
        db.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")


# Original: local adapter for staged state-open work.
def reset(db: Connection) -> None:
    clear(db, HIGH, PROGRESS, RETIRED)
