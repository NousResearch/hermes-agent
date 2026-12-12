"""No installation data is required without a writable history read."""

from contextlib import contextmanager
from sqlite3 import DatabaseError

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine

State = PassState[None]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    yield None, None


def has_unscannable_display_slots(home: HomeView) -> bool:
    # v2026.9.21:hermes_state_messages.py:834-871: first keyset scan uses id > 0.
    if not home.store_exists("state.db"):
        return False
    try:
        return bool(
            home.store_reader("state.db")
            .execute(
                "SELECT 1 FROM messages WHERE id <= 0 AND (active = 1 OR compacted = 1) "
                "AND (display_order IS NULL OR display_identity IS NULL) LIMIT 1"
            )
            .fetchone()
        )
    except OSError, DatabaseError:
        return False
