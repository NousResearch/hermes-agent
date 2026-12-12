"""Leave the verification ledger opener to permitted live use (O04).

Long jump: all supported tags retain the original three tables, session/root
index, and version-1 seed. v2026.8.13:agent/verification_evidence.py:63-81,
101-150 opens on use. v2026.9.11:114-129,159-165 adds the verify-on-stop gate;
v0.23.2:127-155 adds hosted-artifact permission, not a schema rung.
v1.0.2:57-94,127-156 still uses CREATE IF NOT EXISTS and the same stamp;
765-808 reads the same state and event columns, with no rebuild or projection
that drops extensions. The oldest stock shape remains readable after any jump.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Group, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.verification_open_memory import Memory
from hermes_upgrade.routines.verification_schema import ROUTINE, VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    with closing(sqlite3.connect(":memory:")) as scratch:
        yield scratch, Memory()


_GATES = {
    "0.20.1": "v2026.8.13:agent/verification_evidence.py:629-648",
    "0.21.2": "v2026.9.11:agent/verification_evidence.py:114-129",
    "0.23.2": "v0.23.2:agent/verification_evidence.py:127-140",
}
BINDING = Binding(open_work, groups={
    target: (Group(ROUTINE, ROUTINE, "autocommit", _GATES[start]),)
    for (start, end) in (("0.20.1", "0.21.2"), ("0.21.2", "0.23.2"), ("0.23.2", None))
    for target in RELEASES[RELEASES.index(start):RELEASES.index(end) if end else None]
})
