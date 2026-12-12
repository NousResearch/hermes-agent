"""Independent incident opener adds the nullable alert-once timestamp."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.executions_open_memory import State

from . import since_0_20_6 as incident
from . import since_0_21_2 as outcome

ROUTINE = outcome.ROUTINE
SINCE = "0.21.4"

# Copied from hermes-agent v2026.9.21 cron/incidents.py:74-87; changes: reuse equal SQL.
DDL = incident.DDL.replace(
    "             closed_at", "             alerted_at    TEXT,\n             closed_at"
)


# Original: the release ensures this column along with the table and indexes.
def incidents_pending(db: sqlite3.Connection, state: State) -> bool:
    return incident.incident_eligible(db, DDL, incident.DDL.rstrip()[:-1] + ", alerted_at TEXT)") and (
        incident.missing_indexes(db) or not sqlitex.has_column(db, "cron_incidents", "alerted_at")
    )


# The later readers still initialize before querying (v1.0.2:cron/incidents.py:107-111,281-310).
# Copied from hermes-agent v2026.9.21 cron/incidents.py:73-98; changes: only constant DDL.
def incidents(db: sqlite3.Connection, state: State) -> None:
    if not incidents_pending(db, state):
        return
    alter = ()
    if sqlitex.table_exists(db, "cron_incidents") and not sqlitex.has_column(
        db, "cron_incidents", "alerted_at"
    ):
        alter = ("ALTER TABLE cron_incidents ADD COLUMN alerted_at TEXT",)
    incident.apply_incident_ddl(db, state, (DDL, *alter, *incident.INDEXES.values()))


PENDING = outcome.PENDING | {"incidents": incidents_pending}
PHASES = outcome.PHASES | {"incidents": incidents}
