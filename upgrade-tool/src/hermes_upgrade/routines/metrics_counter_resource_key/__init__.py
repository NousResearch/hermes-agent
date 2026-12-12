import sqlite3

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.metrics_open_memory import State
from hermes_upgrade.routines.metrics_schema import counters_ddl, version

ROUTINE = "metrics-counter-resource-key"
# v2026.8.13 hermes_cli/observability/shared_metrics.py:377-407 and v1.0.2 same file:105-119.
_COPY = """INSERT INTO counter_aggregates (
    period_start, metric_name, hermes_version, os_family, architecture, install_method,
    dimensions_json, value, packaged_value
) SELECT period_start, metric_name, hermes_version, 'unknown', 'unknown', 'unknown',
    dimensions_json, value, packaged_value FROM counter_aggregates_v1"""


# Original: the entry stamp, not the presence of counters, selects the copy.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not state.extra.active:
        return False
    try:
        return version(db) == "1"
    except sqlite3.Error:
        return True


# Copied from hermes-agent v1.0.2 hermes_cli/observability/shared_metrics.py:105-119; changes: name damage.
def run(db: sqlite3.Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        db.execute("ALTER TABLE counter_aggregates RENAME TO counter_aggregates_v1")
        db.execute(counters_ddl(state.target))
        db.execute(_COPY)
        db.execute("DROP TABLE counter_aggregates_v1")
    except sqlite3.Error:
        state.stop(ROUTINE, "Cannot carry v1 counters in metrics.sqlite3.")


VARIANTS = (Variant(ROUTINE, "0.20.1", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
