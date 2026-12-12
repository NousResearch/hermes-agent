"""Restore the delegate marker only on a proven first worker segment."""

from sqlite3 import Connection, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.passes.state_open_memory import State, ladder_version
from hermes_upgrade.routines.fts_reconcile_search_schema.ddl import marker

# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema_ddl.py:34-42; changes: fold aliases.
CONTINUATION = (
    " AND ".join(
        f"COALESCE({marker('c.model_config', key)}, '') != p.id"
        for key in ("_branched_from", "_delegate_from", "_reset_from")
    )
    + " AND COALESCE(c.source,'') != 'tool'"
)

# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema_ddl.py:80-85; changes: fold predicate.
SEGMENT = (
    "WITH RECURSIVE segment(id) AS (SELECT ? UNION SELECT p.id FROM segment "
    "JOIN sessions c ON c.id=segment.id JOIN sessions p ON p.id=c.parent_session_id "
    f"WHERE p.end_reason='compression' AND {CONTINUATION}) SELECT 1 FROM segment WHERE id=?"
)
NAMED = marker("s.model_config", "_delegate_from")
OWN = marker("s.model_config", "_subagent_id")
PARENT = marker("p.model_config", "_subagent_id")


# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema_ddl.py:88-113; changes: iterator over snapshot.
def _repairs(db: Connection):
    rows = db.execute(
        f"SELECT s.id,s.parent_session_id,{NAMED},{OWN},{PARENT} FROM sessions s "
        "LEFT JOIN sessions p ON p.id=s.parent_session_id WHERE s.parent_session_id IS NOT NULL "
        f"AND COALESCE({NAMED}, '') NOT IN ('', s.parent_session_id)"
    ).fetchall()
    for sid, parent, named, own, parent_own in rows:
        distinct = own != parent_own and all(isinstance(i, str) and i for i in (own, parent_own))
        if distinct or db.execute(SEGMENT, (named, parent)).fetchone() is not None:
            yield sid, parent


# Original: immutable probe; a published version never reopens the rung.
def pending(db: Connection, state: State) -> bool:
    return (
        25 <= ladder_version(db, state) < 35
        and {"id", "parent_session_id", "model_config", "end_reason", "source"}
        <= sqlitex.columns(db, "sessions").keys()
        and next(_repairs(db), None) is not None
    )


# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema.py:1308-1315; changes: scope lock failure.
def run(db: Connection, state: State) -> None:
    if state.extra.ladder_json_unsettled or not 25 <= ladder_version(db, state) < 35:
        return
    with state.suppressed(OperationalError, source="v1.0.0:persistence/sqlite/_schema.py:1312-1315"):
        try:
            for sid, parent in list(_repairs(db)):
                db.execute(
                    "UPDATE sessions SET model_config=json_set(model_config,'$._delegate_from',?) WHERE id=?",
                    (parent, sid),
                )
        except OperationalError as error:
            if state.extra.fts5 and sqlitex.is_lock_error(error):
                state.stop("S11", "Ladder write hit a SQLite lock; open stopped before publishing.")
            raise


VARIANTS = (
    Variant(
        "state-rung-35",
        "1.0.0",
        pending,
        run=run,
        deviations=(
            Deviation(
                "S11",
                "Do not traverse while a prerequisite JSON rung is unsettled",
                "Preserve the unresolved lineage and its unpublished stamp",
                "state-schema.md S11",
            ),
        ),
    ),
)
