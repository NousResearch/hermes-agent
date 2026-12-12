"""No offline cross-profile import or retirement without an exact request (S03)."""

from sqlite3 import Connection

from hermes_upgrade.passes.resume_import_memory import State


# Original: the profile-scoped lookup miss (v1.0.2:tui_gateway/methods_session.py:691-709) needs an RPC.
def pending(db: Connection, state: State) -> bool:
    return False


# Original: never infer a pending import or retire a possible donor from its saved history alone.
def run(db: Connection, state: State) -> None:
    return None
