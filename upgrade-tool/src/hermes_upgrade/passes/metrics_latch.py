"""(c) Carry each eligible old daily latch and apply its UTC cutoff.

v1.0.0, v1.0.1 and v1.0.2 shared_metrics.py:352-386 all implement carry and
cutoff before the caller's event. The floor's emitters are v0.23.6
shared_metrics_subscriber.py:134 and shared_metrics_desktop.py:285.
All three targets select feature-disabled and off-default configuration at
subscriber.py:149-150 and desktop feature use at desktop.py:343.
At every target the same writer reads the converted form by inserting the
exact day key with OR IGNORE; no parsed date is read back from the key.
Non-day values still participate in the tagged SQL comparison on value, but
cannot satisfy an exact ISO day-key lookup unless their key matches that day.
Leave today's latch, install ID and counter to the live event (b).
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.metrics_latch_memory import Memory
from hermes_upgrade.passes.other_store_boundary import protect
from hermes_upgrade.routines.metrics_daily_latch_keys import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    if home.store_exists(key):
        yield (home.store(key) if write else home.store_reader(key)), Memory(True)
    else:
        with closing(sqlite3.connect(":memory:")) as scratch:
            yield scratch, Memory(False)


def writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        key = member.key + suffix
        if member.home.info(key, follow_symlinks=False):
            yield Member(member.home, key)


_GROUP = Group(ROUTINE, ROUTINE, "autocommit", "v1.0.0:hermes_cli/observability/shared_metrics.py:352-386")
BINDING = Binding(
    open_work, writes=writes, groups=dict.fromkeys(RELEASES[RELEASES.index("1.0.0"):], (_GROUP,)),
)
BINDING, VARIANTS = protect(BINDING, VARIANTS)
