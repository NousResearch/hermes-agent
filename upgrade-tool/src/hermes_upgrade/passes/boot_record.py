"""Leave the boot bootstrap record to Hermes's first start (no write; see the routine's docstring)."""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.bootstrap_record_result import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# Original: nothing is read; the record's inputs are outside the installation.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, None]]:
    yield None, None


# Original: the family is keyed by the installs folder; no member is ever written.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.root, "installs")


BINDING = Binding(open_work, members=_members)
