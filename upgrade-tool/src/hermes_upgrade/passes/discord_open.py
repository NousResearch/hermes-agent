"""(a) The optional Discord adapter's on_ready schedules a recovery probe if
missed-message recovery is enabled, before testing whether channels are empty:
v2026.8.13:plugins/platforms/discord/adapter.py:1378-1391,2557-2574;
v0.22.2 same file:1550-1560,2532-2542; v1.0.2:1452-1457,2374-2383,2449-2467.
Persisted selection and config cannot prove the live client reached on_ready.
(b) Live message/process/reply handlers also select message IDs and outcomes
(v1.0.2:2738-2863); neither these nor the remote recovery probe are replayed.
(c) Existing-store declarations only: every callback goes through call and
_initialize before reading, so the three fixed CREATEs change no callback's
result. v2026.8.13:plugins/platforms/discord/recovery.py:26-99; v0.22.2 same
opener; v1.0.2:25-74. The last opener accepts the oldest shape; retention,
which depends on the clock and changes dedup results, is excluded.
"""

import sqlite3
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.discord_open_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.routines.discord_recovery_schema import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    existing = home.store_exists(key)
    mem = Memory(existing)
    if write and mem.active:
        yield home.store(key), mem
    elif existing:
        yield home.store_reader(key), mem
    else:
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, mem


_GROUP = Group(ROUTINE, ROUTINE, "autocommit", "v1.0.2:plugins/platforms/discord/recovery.py:55-74")
_BINDING = Binding(open_work, groups={
    target: (_GROUP,) for target in RELEASES[RELEASES.index("0.20.1"):]
})
_PROTECTED = protect(_BINDING, VARIANTS)
BINDING = _PROTECTED[0]
VARIANTS = _PROTECTED[1]
