from sqlite3 import Connection

from hermes_upgrade.passes.notify_identity_memory import State, fills, update

ROUTINE = "kanban-notify-identity-fill"
SINCE = "0.20.1"
COLUMNS = ("user_id_alt", "notifier_profile")


# Original: only a matching authoritative registration can have writable pending work.
def pending(db: Connection, state: State) -> bool:
    return bool(fills(db, state, COLUMNS))


# omit subscription creation and last-write-wins routing metadata.
# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:11054-11076; changes: fill only.
def run(db: Connection, state: State) -> None:
    update(db, state, COLUMNS)
