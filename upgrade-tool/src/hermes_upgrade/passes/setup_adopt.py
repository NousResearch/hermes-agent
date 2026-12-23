"""Desktop guided onboarding's setup-profile adoption at 0.21.5 (see setup_adopt_memory)."""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.setup_adopt_memory import NAME, PATH, Adoption, Memory
from hermes_upgrade.routines.setup_adopt_named_profile import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# Original: profile metadata is read and staged through the views; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


# Original: one member keyed by the fixed datum of the plan.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.root, f"profiles/{NAME}/{PATH}")


# Original: the only file ever written is the hermes-setup profile's metadata, through its own view.
def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for view in ctx.homes:
        if view.profile == NAME:
            yield Member(view, PATH)


BINDING = Binding(
    open_work, members=_members, writes=_writes, invocation=lambda ctx, member, machine: Adoption(),
)
