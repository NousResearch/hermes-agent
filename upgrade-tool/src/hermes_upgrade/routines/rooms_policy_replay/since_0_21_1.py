from sqlite3 import Connection

from hermes_upgrade.passes.room_replay_memory import Rules, State, pending, replay

SINCE = "0.21.1"
RULES = Rules(1)


# Original: identify this release's undone cursor or transcript work read-only.
def needs(db: Connection, state: State) -> bool:
    return pending(db, state, RULES)


# v2026.9.7:gateway/hosted_room_policy_checkpoint.py:202-314.
# Original: bind the tagged projection rule to the stopped-installation replay loop.
def apply(db: Connection, state: State) -> None:
    replay(db, state, RULES)
