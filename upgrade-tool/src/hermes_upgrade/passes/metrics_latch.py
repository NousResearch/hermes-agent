"""(b) A daily metric write selects the latch, not metrics schema open.
v1.0.0, v1.0.1 and v1.0.2 hermes_cli/observability/shared_metrics.py:352-386
all retain INSERT OR IGNORE from the old unsuffixed base, then the deletion
of that base and expired days. The entry points at each tag are subscriber
:149-150 (a qualifying signal, e.g. a disabled feature) and desktop:336-345
(a feature-use RPC). Runtime emissions, not persisted enablement, supply
metric and dimensions. At :360-386 that call computes the base and submits
one write closure: carry, cutoff, today's latch and counter. No opener
or separate conversion calls its first two statements. The clock is an
allowed machine fact; the live caller's selected base and action are not.
The final writer handles an untouched 0.23.6 base directly, including collisions.
"""

import sqlite3
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.metrics_latch_memory import Memory
from hermes_upgrade.routines.metrics_daily_latch_keys import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


_GROUP = Group(ROUTINE, ROUTINE, "autocommit", "v1.0.0:hermes_cli/observability/shared_metrics.py:352-386")
BINDING = Binding(open_work, groups=dict.fromkeys(RELEASES[RELEASES.index("1.0.0"):], (_GROUP,)))
