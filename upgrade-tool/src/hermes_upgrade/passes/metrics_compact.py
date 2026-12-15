"""(b) Leave export and its subsequent prune transaction together with Hermes.

v0.21.6 shared_metrics.py:447-459,681-727; v0.23.1:474-485,745-791;
v1.0.1 and v1.0.2:492-504,763-810. The final exporter still accepts the
older store after metrics-open and uses the same terminal-state UPDATE
and age predicates. At the same final time, with no intervening exports
or changes, older successful prunes are redundant. Live exports, failures
and user triggers can differ; replaying them is not a conversion.
"""

import sqlite3
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.metrics_exported_body_compaction import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine):
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, None


_GROUP = Group(ROUTINE, ROUTINE, "autocommit", "v1.0.2:hermes_cli/observability/shared_metrics.py:498-504")
BINDING = Binding(open_work, groups=dict.fromkeys(RELEASES[RELEASES.index("0.21.6"):], (_GROUP,)))
