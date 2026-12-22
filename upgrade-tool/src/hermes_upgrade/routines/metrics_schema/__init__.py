import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.metrics_open_memory import LATE_SCHEMA, Open, State

ROUTINE = "metrics-schema"
# v1.0.2 hermes_cli/observability/shared_metrics.py:52-103,138-155.
_STATE = """
            CREATE TABLE IF NOT EXISTS telemetry_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
COUNTERS = """
            CREATE TABLE IF NOT EXISTS counter_aggregates (
                period_start TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                hermes_version TEXT NOT NULL,
                os_family TEXT NOT NULL,
                architecture TEXT NOT NULL,
                install_method TEXT NOT NULL,
                dimensions_json TEXT NOT NULL,
                value INTEGER NOT NULL,
                packaged_value INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (
                    period_start, metric_name, hermes_version, os_family, architecture,
                    install_method, dimensions_json
                )
            )
            """
_OUTBOX = """
            CREATE TABLE IF NOT EXISTS package_outbox (
                package_id TEXT PRIMARY KEY,
                period_start TEXT NOT NULL,
                period_end TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                exported_at TEXT
            )
            """
_CONSENT = (
    """
            CREATE TABLE IF NOT EXISTS send_consent_windows (
                opened_at TEXT NOT NULL,
                last_confirmed_at TEXT NOT NULL,
                closed_at TEXT
            )
            """,
    """
            CREATE TABLE IF NOT EXISTS consent_marks (
                name TEXT PRIMARY KEY CHECK (name IN ('obs', 'data')),
                stamp TEXT NOT NULL
            )
            """,
)
_SEND = (
    "sent_at TEXT", "send_state TEXT", "send_attempts INTEGER NOT NULL DEFAULT 0", "next_attempt_at TEXT",
    "last_error TEXT", "sent_install_id TEXT", "claim_token TEXT",
)
_RESOURCES = {"os_family", "architecture", "install_method"}
_STAMP = "SELECT value FROM telemetry_state WHERE key='schema_version'"
_EARLY_COUNTERS = COUNTERS.replace(
    "period_start, metric_name, hermes_version, os_family, architecture,\n"
    "                    install_method, dimensions_json",
    "period_start,\n                    metric_name,\n                    hermes_version,\n"
    "                    os_family,\n                    architecture,\n                    install_method,\n"
    "                    dimensions_json",
)


# Original: use the tagged SQL spelling for the active era.
def counters_ddl(target: str) -> str:
    return COUNTERS if target in LATE_SCHEMA else _EARLY_COUNTERS


# Original: a per-invocation fact prevents another stamp during a convergence probe.
def boot_stamp(state: State) -> bool:
    return state.extra.boot and isinstance(state.invocation, Open) and not state.invocation.stamped


# Original: the reader's probe does not synthesize the state table.
def version(db: sqlite3.Connection) -> str | None:
    if not sqlitex.table_exists(db, "telemetry_state"):
        return None
    row = db.execute(_STAMP).fetchone()
    return str(row[0]) if row is not None else None


# Original: schedule unsupported or inconsistent versions for a named damage outcome.
def start_pending(db: sqlite3.Connection, state: State) -> bool:
    if not state.extra.active:
        return False
    try:
        return version(db) != "2"
    except sqlite3.Error:
        return True


# Copied from hermes-agent v1.0.2 hermes_cli/observability/shared_metrics.py:547-563; changes: damage guard.
def bootstrap(db: sqlite3.Connection, state: State) -> None:
    try:
        db.execute(_STATE)
        stamp = version(db)
        counters = sqlitex.columns(db, "counter_aggregates")
        ambiguous = stamp is None and counters and not counters.keys() >= _RESOURCES
        if stamp not in (None, "1", "2") or ambiguous:
            state.stop(ROUTINE, "Unsupported or ambiguous counter version in metrics.sqlite3.")
    except sqlite3.Error:
        state.stop(ROUTINE, "Cannot read the schema version in metrics.sqlite3.")


# Original: match the declarations alone, excluding consent intervals and install receipts.
def finish_pending(db: sqlite3.Connection, state: State) -> bool:
    if not state.extra.active:
        return False
    try:
        if state.extra.needs_modes or boot_stamp(state) or any(not sqlitex.table_exists(db, t)
                                         for t in ("counter_aggregates", "package_outbox")):
            return True
        if state.target not in LATE_SCHEMA:
            return False
        return any(not sqlitex.table_exists(db, t) for t in ("send_consent_windows", "consent_marks")) or any(
            not sqlitex.has_column(db, "package_outbox", col.split()[0]) for col in _SEND
        )
    except sqlite3.Error:
        return True


# Copied from hermes-agent v1.0.2 hermes_cli/observability/shared_metrics.py:563-582; changes: era gate.
def finish(db: sqlite3.Connection, state: State) -> None:
    try:
        db.execute(counters_ddl(state.target))
        db.execute(_OUTBOX)
        if state.target in LATE_SCHEMA:
            for decl in _SEND:
                sqlitex.add_column_if_missing(db, "package_outbox", decl)
            for ddl in _CONSENT:
                db.execute(ddl)
        if version(db) != "2" or boot_stamp(state):
            db.execute("INSERT INTO telemetry_state(key, value) VALUES ('schema_version', ?) "
                       "ON CONFLICT(key) DO UPDATE SET value = excluded.value", ("2",))
            if isinstance(state.invocation, Open):
                state.invocation.stamped = True
    except sqlite3.Error:
        state.stop(ROUTINE, "Cannot finish the declarations in metrics.sqlite3.")


VARIANTS = tuple(Variant(ROUTINE, since, {"bootstrap": start_pending, "finish": finish_pending},
                         phases={"bootstrap": bootstrap, "finish": finish}) for since in ("0.20.1", "0.21.1"))
__all__ = ["COUNTERS", "ROUTINE", "VARIANTS", "version"]
