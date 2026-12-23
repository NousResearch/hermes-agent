"""Drop stored viewer closes that have nothing left to finish (0.23.6 through 1.0.2).

Every authority start prepares its local receipts by adopting untracked compression and then, before any
receipt is read, deletes each stored close whose session already ended (not by compression) with no
admission or worker still open (v0.23.6:gateway/session_local_startup.py:127-133;
v1.0.2:gateway/session_local_startup.py:125-131). PASS-BRIEF class (a), under a represented gateway start;
coordinator ruling OB-C1. A close is dropped, never completed: no session is ended and no receipt changed.
Any other close stays for the start's own recovery, which re-arms it
(v1.0.2:gateway/session_viewer_close.py:135-151).

Readers of the remaining closes at the target and at 1.0.2: the boot selection of receipts to restore
(v0.23.6:persistence/sqlite/authority/_local.py:198-214; v1.0.2:same:210-225) and ``stored_closes``
(v1.0.2:persistence/sqlite/authority/_runtime_ends.py:135-140).
"""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.owner_boot_memory import POLICY_PREFIX, State, served

ROUTINE = "gateway-forget-finished-closes"
SINCE = "0.23.6"

# Copied from hermes-agent v0.23.6 persistence/sqlite/conversation/_store/retirement.py:14-14; changes: name.
_CLOSE = "gateway.viewer_close.v1:"
# A receipt that does not decode names no row, so its close stays.
# Copied from hermes-agent v0.23.6 persistence/sqlite/authority/_runtime_ends.py:102-113; changes: WHERE only.
# Identical: v1.0.0, v1.0.1 and v1.0.2, same lines.
_FINISHED = (
    "key IN (SELECT c.key FROM state_meta c "
    "JOIN state_meta r ON r.key = ? || substr(c.key, ?) "
    "JOIN sessions s ON s.id = "
    "CASE WHEN json_valid(r.value) THEN json_extract(r.value, '$.entry.session_id') END "
    "WHERE c.key LIKE ? AND s.ended_at IS NOT NULL AND COALESCE(s.end_reason, '') != 'compression' "
    "AND NOT EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id = substr(c.key, ?) "
    "AND a.status IN ('queued','started','unknown')) "
    "AND NOT EXISTS (SELECT 1 FROM worker_executions w WHERE w.session_id IN (substr(c.key, ?), s.id) "
    "AND w.status IN ('registered','running','unknown')))"
)
_START = len(_CLOSE) + 1
_ARGS = (POLICY_PREFIX, _START, _CLOSE + "%", _START, _START)
_NEEDED = {
    "state_meta": {"key", "value"},
    "sessions": {"id", "ended_at", "end_reason"},
    "session_admissions": {"target_session_id", "status"},
    "worker_executions": {"session_id", "status"},
}


# A store missing one of the four tables cannot run the tagged statement.
# Original: read-only test of the tagged WHERE.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return (
        served(state)
        and all(sqlitex.columns(db, table).keys() >= columns for table, columns in _NEEDED.items())
        and db.execute(f"SELECT 1 FROM state_meta WHERE {_FINISHED} LIMIT 1", _ARGS).fetchone() is not None
    )


# Only an ownership refusal is caught there (v0.23.6 gateway/session_viewer_close.py:153-167); a store
# failure ends the start.
# Copied from hermes-agent v0.23.6 persistence/sqlite/authority/_runtime_ends.py:116-126; changes: no epoch.
def run(db: sqlite3.Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        db.execute(f"DELETE FROM state_meta WHERE {_FINISHED}", _ARGS)
    except sqlite3.Error:
        state.stop("owner-boot", "Could not drop the finished viewer closes.")
