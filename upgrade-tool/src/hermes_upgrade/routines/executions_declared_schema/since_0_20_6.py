"""Independent incident initializer joins the execution ledger's schema pass."""

import re
import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.executions_open_memory import State

from . import since_0_20_0 as floor

ROUTINE = floor.ROUTINE
SINCE = "0.20.6"

# Copied from hermes-agent v2026.8.27 cron/incidents.py:89-109; changes: none to SQL.
DDL = """CREATE TABLE IF NOT EXISTS cron_incidents (
             id            TEXT PRIMARY KEY,
             job_id        TEXT NOT NULL,
             error_sig     TEXT NOT NULL,
             state         TEXT NOT NULL,
             failure_type  TEXT NOT NULL DEFAULT 'unknown',
             first_seen_at TEXT NOT NULL,
             last_seen_at  TEXT NOT NULL,
             acked_at      TEXT,
             closed_at     TEXT,
             error         TEXT NOT NULL,
             output_file   TEXT
           )"""
INDEXES = {
    "idx_cron_incidents_job": "CREATE INDEX IF NOT EXISTS idx_cron_incidents_job ON cron_incidents(job_id)",
    "idx_cron_incidents_state": "CREATE INDEX IF NOT EXISTS idx_cron_incidents_state "
    "ON cron_incidents(state)",
}


# Original: compare declared tokens, not layout or unquoted identifier case.
def _tokens(sql: str) -> tuple[str, ...]:
    words = tuple(
        part if part.startswith("'") else part.lower()
        for part in re.findall(r"'(?:''|[^'])*'|\w+|[^\s]", sql)
    )
    return words[:2] + words[5:] if words[2:5] == ("if", "not", "exists") else words


# Original: only the released table declarations and unoccupied/stock index names qualify.
def incident_eligible(db: sqlite3.Connection, *declarations: str) -> bool:
    rows = db.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema "
        "WHERE type IN ('table','index','view') AND lower(name) IN (?,?,?)",
        ("cron_incidents", *INDEXES),
    ).fetchall()
    tables = {_tokens(ddl) for ddl in (DDL, *declarations)}
    for kind, name, table, sql in rows:
        if name.lower() == "cron_incidents":
            if kind != "table" or not sql or _tokens(sql) not in tables:
                return False
        elif (
            kind != "index"
            or table.lower() != "cron_incidents"
            or not sql
            or (_tokens(sql) != _tokens(INDEXES[name.lower()]))
        ):
            return False
    return True


# Original: schedule only missing declarations on a known shape.
def incidents_pending(db: sqlite3.Connection, state: State) -> bool:
    return incident_eligible(db) and missing_indexes(db)


# Original: eligibility is checked separately by the target's incident variant.
def missing_indexes(db: sqlite3.Connection) -> bool:
    return any(not sqlitex.index_exists(db, name) for name in INDEXES)


# Class (c): each reader initializes before querying (114-130,262-301).
# Copied from hermes-agent v2026.8.27 cron/incidents.py:88-110; changes: only constant DDL.
def incidents(db: sqlite3.Connection, state: State) -> None:
    if incidents_pending(db, state):
        apply_incident_ddl(db, state, (DDL, *INDEXES.values()))


# Original: keep the autocommitted prefix if a declaration fails; report only unfinished work.
def apply_incident_ddl(db: sqlite3.Connection, state: State, statements: tuple[str, ...]) -> None:
    source = "v2026.8.27:cron/incidents.py:81-130"
    with state.suppressed(sqlite3.Error, source=source):
        for sql in statements:
            db.execute(sql)


PENDING = floor.PENDING | {"incidents": incidents_pending}
PHASES = floor.PHASES | {"incidents": incidents}
