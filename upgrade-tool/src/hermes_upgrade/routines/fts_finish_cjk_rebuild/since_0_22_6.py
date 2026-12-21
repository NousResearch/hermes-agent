"""A native CJK claim cannot advance without the native tokenizer."""

from sqlite3 import Connection
from typing import Literal

from hermes_upgrade.passes.state_open_memory import OpenAttempt, State, cursor_value, present
from hermes_upgrade.routines.fts_reconcile_cjk import native_external

ROUTINE = "fts-finish-cjk-rebuild"
SINCE = "0.22.6"


HIGH = "fts_cjk_rebuild_high_water"
PROGRESS = "fts_cjk_rebuild_progress"


# Original: separate native catalogue recognition from parsing the retained claim (F05/F06).
def claim_status(db: Connection) -> Literal["absent", "invalid", "viable"]:
    if not present(db, HIGH) or not native_external(db):
        return "absent"
    try:
        if cursor_value(db, HIGH) > 0:
            cursor_value(db, PROGRESS)
            return "viable"
    except (ValueError, TypeError):
        pass
    return "invalid"


# Original: runnable native work is deferred; only diagnostics make this offline slot pending.
def pending(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5 and not state.extra.search_blocked
        and not (isinstance(state.invocation, OpenAttempt) and state.invocation.native_claim_reported)
        and claim_status(db) == "invalid"
    )


# Copied from hermes-agent v0.23.0 hermes_state_search.py:425-430; changes: defer native work; report F06.
def run(db: Connection, state: State) -> None:
    if pending(db, state):
        state.ctx.owe("damaged", "F06: state.db: Unfinishable native search frontier; retained the progress.")
        if isinstance(state.invocation, OpenAttempt):
            state.invocation.native_claim_reported = True
