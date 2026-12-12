from sqlite3 import Connection

from hermes_upgrade.passes.api import PassState

type State = PassState[None]


# Original: reopen accepts one session id, v2026.8.13:hermes_state.py:5156-5181.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: no selected parent, so no change to either child or parent rows.
def run(db: Connection, state: State) -> None:
    return None
