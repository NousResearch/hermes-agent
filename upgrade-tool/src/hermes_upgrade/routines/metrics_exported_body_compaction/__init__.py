import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.passes.metrics_compact_memory import State, duplicate

ROUTINE = "metrics-exported-body-compaction"
_WHERE = "exported_at IS NOT NULL AND send_state IN ('sent', 'rejected') AND payload_json != ''"
_UNVERIFIED = "Some exported metrics packages have no verified local copy; their bodies were kept."


# Original: allow an older, not-yet-declared metrics store to stay untouched here.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return state.extra.existing and {
        "package_id", "exported_at", "send_state", "payload_json",
    } <= sqlitex.columns(db, "package_outbox").keys() and db.execute(
        f"SELECT 1 FROM package_outbox WHERE {_WHERE} LIMIT 1",
    ).fetchone() is not None


# Copied from hermes-agent v0.21.6 hermes_cli/observability/shared_metrics.py:704-711; changes: copy proof.
def run(db: sqlite3.Connection, state: State) -> None:
    try:
        if not pending(db, state):
            return
        keep = []
        safe = []
        for key, body in db.execute(f"SELECT package_id,payload_json FROM package_outbox WHERE {_WHERE}"):
            (safe if duplicate(state, key, body) else keep).append(key)
        if keep and not safe:
            state.stop(ROUTINE, _UNVERIFIED)
        db.executemany(f"UPDATE package_outbox SET payload_json='' WHERE package_id=? AND {_WHERE}",
                       [(key,) for key in safe])
        if keep:
            state.hold(ROUTINE, _UNVERIFIED)
    except sqlite3.Error:
        state.stop(ROUTINE, "The exported metrics bodies could not be compacted.")


_COPY_REQUIRED = Deviation(
    "metrics-export-copy",
    "Keep terminal bodies without a verified equivalent outbox file",
    "The tagged export receipt alone cannot establish that a local copy survives",
    "other-stores.md metrics-exported-body-compaction; DESIGN.md rule 7",
)
VARIANTS = (Variant(ROUTINE, "0.21.6", pending, run=run, deviations=(_COPY_REQUIRED,)),)
__all__ = ["ROUTINE", "VARIANTS"]
