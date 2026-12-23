"""The 0.21.6-0.21.7 returning-user latch: guided root write or H15 for ambiguous ownership."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.returning_user_memory import Memory, intro_owner
from hermes_upgrade.routines.setup_latch_returning_user import VARIANTS

__all__ = ["BINDING", "NOTICES", "VARIANTS", "notices"]


# Original: nothing is opened; the decision reads the overlay.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


# Original: each home's config.yaml is the candidate datum.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.home, "config.yaml")


def notices(machine: Machine | None = None) -> dict[str, NoticePredicate]:
    return {"home-layout-intro-owner": NoticePredicate(entries=partial(intro_owner, machine))}


BINDING = Binding(open_work, members=_members)
NOTICES = notices()
