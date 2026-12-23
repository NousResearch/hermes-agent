"""The Desktop start stamps its own store's unowned rows (0.20.6 through 0.22.0 and 0.22.2).

The one caller of ``backfill_null_session_profiles`` at these releases is the REST route
``POST /api/sessions/owner-backfill`` (v2026.8.27:hermes_cli/web_routers/sessions.py:706-742;
v0.22.2:hermes_cli/web_routers/sessions.py:853-880), called by the Desktop renderer after each served
session list (v2026.8.27:apps/desktop/src/lib/legacy-session-owner-backfill.ts:47-92). PASS-BRIEF class (a)
under ruling Q6: the Desktop start after the upgrade is part of the start. ``owner_boot_desktop`` resolves
the one home it serves; an unresolved home keeps its rows (S02). No gateway start reaches the writer
before 0.22.1 (``git grep backfill_null_session_profiles v0.22.2``: the web route only).

Long jump for the rows left: the same UPDATE, accepting the same NULL or SQLite-blank rows, is run for
every served store by gateway authority initialization at 0.22.1 and at every later target through 1.0.2
(v0.22.1:gateway/session_authority.py:1034-1053,1071; v1.0.2:gateway/session_authority.py:1824-1845,1885;
v1.0.2:persistence/sqlite/conversation/_store/sessions.py:884-901), which is this routine's 0.22.1
variant; the Desktop route is unchanged through v1.0.2:hermes_cli/web_routers/sessions.py:1194-1228.
Readers of the stamped rows: see since_0_22_1.
"""

from sqlite3 import Connection

from hermes_upgrade.passes.owner_boot_memory import Boot, State

from . import stamp

ROUTINE = stamp.ROUTINE
SINCE = "0.20.6"


# Original: the serving identity arrives with the invocation.
def _owner(state: State) -> str:
    boot = state.invocation
    return ((boot.desktop if isinstance(boot, Boot) else None) or "").strip()


# Original: read-only test of the tagged WHERE.
def pending(db: Connection, state: State) -> bool:
    return stamp.pending(db, _owner(state))


# The route answers a failure with 500 and the renderer re-arms; the start continues.
# Copied from hermes-agent v2026.8.27 hermes_cli/web_routers/sessions.py:723-740; changes: see stamp.run.
def run(db: Connection, state: State) -> None:
    stamp.run(db, state, _owner(state), source="v2026.8.27:hermes_cli/web_routers/sessions.py:735-740")
