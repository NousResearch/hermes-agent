import sqlite3
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.telegram_open_memory import Memory
from hermes_upgrade.routines.telegram_topics import V2, V3, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


_V2 = RELEASES[1 : RELEASES.index("0.21.1")]
_EARLY_V3 = RELEASES[RELEASES.index("0.21.1") : RELEASES.index("0.21.4")]
_V3 = RELEASES[RELEASES.index("0.21.4") :]
_GROUP_V2 = Group(V2, V2, "autocommit", "v2026.8.13:hermes_state.py:10730-10814")
_GROUP_EARLY_V3 = Group(V3, V3, "autocommit", "v2026.9.7:hermes_state_telegram.py:119-148")
_GROUP_V3 = Group(V3, V3, "atomic", "v2026.9.21:hermes_state_telegram.py:136-169")
BINDING = Binding(
    open_work,
    groups=dict.fromkeys(_V2, (_GROUP_V2,))
    | dict.fromkeys(_EARLY_V3, (_GROUP_EARLY_V3,))
    | dict.fromkeys(_V3, (_GROUP_V3,)),
)
