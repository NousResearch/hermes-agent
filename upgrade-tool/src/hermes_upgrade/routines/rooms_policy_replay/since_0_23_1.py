from sqlite3 import Connection

from hermes_upgrade.passes.room_replay_memory import Rules, State, pending, replay

SINCE = "0.23.1"
RULES = Rules(5, receipts=True, assignment=True, routing=True, protect_newer=True)


# Original: identify this release's undone cursor or transcript work read-only.
def needs(db: Connection, state: State) -> bool:
    return pending(db, state, RULES)


# v0.23.1:gateway/hosted_room_policy_checkpoint.py:254-379.
# Original: bind the tagged projection rule to the stopped-installation replay loop.
def apply(db: Connection, state: State) -> None:
    replay(db, state, RULES)
