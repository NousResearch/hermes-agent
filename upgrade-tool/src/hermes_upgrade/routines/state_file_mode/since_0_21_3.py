"""Tighten the staged regular inode, not the destination of a link."""

from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import (
    State,
)

ROUTINE = "state-file-mode"
SINCE = "0.21.3"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return state.extra.needs_mode


# Copied from hermes-agent v0.23.1 hermes_state.py:245-304,814-828; changes: stat all regular
# family members on probe; overlay stages sidecar mode changes and SQLite recovery before this slot.
# Copied from hermes-agent v0.23.1 hermes_state.py:245-304; changes: stage sidecars at the binding boundary.
def run_before(db: Connection, state: State) -> None:
    if state.extra.needs_mode:
        state.home.chmod(state.key, 0o600)
        state.extra.needs_mode = False


# Original: local adapter for staged state-open work.
def run_sidecars(db: Connection, state: State) -> None:
    # The engine tombstones original sidecars. Newly created private ones inherit main mode.
    run_before(db, state)
