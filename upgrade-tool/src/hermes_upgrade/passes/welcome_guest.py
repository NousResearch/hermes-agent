"""Desktop first-install latch and report-only guest eligibility (see welcome_guest_memory)."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.welcome_guest_memory import AUTH, Memory, outcome
from hermes_upgrade.routines.nous_grandfather_welcome_guest import VARIANTS as GRANDFATHER
from hermes_upgrade.routines.onboarding_latch_first_install import VARIANTS as LATCH
from hermes_upgrade.routines.welcome_mark_machine import VARIANTS as MARK
from hermes_upgrade.routines.welcome_settle_reservation import VARIANTS as SETTLE

__all__ = ["BINDING", "NOTICES", "VARIANTS", "notices"]

VARIANTS = (*LATCH, *SETTLE, *GRANDFATHER, *MARK)


# Original: config and guest eligibility use the overlay; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


# Original: independent level gates. The latch can publish only the root config; the
# historical auth member is report-only and must not be gated on the config's level.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.root, "config.yaml")
    yield Member(ctx.root, AUTH)


def _invocation(ctx: StepContext, member: Member, machine: Machine) -> Memory:
    return Memory()


# Original: PASSES.md section 4, credentials-welcome-owner (H13): candidate launch homes disagree.
def _contested(machine: Machine | None, ctx: StepContext) -> Iterator[str]:
    if outcome(ctx, ctx.target, machine or Machine.current()).contested:
        yield ctx.root.id


def notices(machine: Machine | None = None) -> dict[str, NoticePredicate]:
    return {"credentials-welcome-owner": NoticePredicate(entries=partial(_contested, machine))}


BINDING = Binding(open_work, members=_members, invocation=_invocation)
NOTICES = notices()
