"""Gateway authority initialization stamps the store's own profile onto unowned session rows.

``initialize_session_authority`` calls ``backfill_legacy_session_owners`` for every reserved
profile home of a gateway start, after exclusive ownership and before any adapter connects
(v0.22.1:gateway/session_authority.py:1034-1053,1071; v1.0.2:gateway/session_authority.py:1824-1845,1885).
PASS-BRIEF class (a): the pass does it only where the launch resolver represents that start.

Readers of the stamped rows at the target and at 1.0.2: the fail-closed owner ladder of the session
list and resume paths (``owned_by`` v1.0.2:persistence/sqlite/conversation/sessions.py:726-730) and
route-load's captured-owner repair (gateway.md routing-restore-captured-owner).
"""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import State, served

from . import stamp

ROUTINE = stamp.ROUTINE
SINCE = "0.22.1"


# The derived owner arrives with the invocation; the strip is v0.22.1 hermes_state_sessions.py:879-881.
# Copied from hermes-agent v0.22.1 gateway/session_authority.py:1043-1045; changes: owner from Boot.
def _owner(state: State) -> str:
    return (state.invocation.owner or "").strip() if served(state) else ""


# Original: read-only test of the tagged WHERE.
def pending(db: Connection, state: State) -> bool:
    return stamp.pending(db, _owner(state))


# The caller's catch is v0.22.1 gateway/session_authority.py:1046-1050 (logged, start continues).
# Original: bind the gateway's owner to the shared stamp.
def run(db: Connection, state: State) -> None:
    stamp.run(db, state, _owner(state), source="v0.22.1:gateway/session_authority.py:1046-1050")
