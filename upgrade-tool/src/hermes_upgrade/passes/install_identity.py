"""Read or mint the root installation identity on every Desktop start (see install_identity_memory).

Root scope, one member: the physical root's `install_id` (never a profile's).
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.install_identity_memory import LOCK, PATH, Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.install_create_id import VARIANTS as CREATE
from hermes_upgrade.routines.install_publish_identity import VARIANTS as PUBLISH

__all__ = ["BINDING", "VARIANTS"]

VARIANTS = (*CREATE, *PUBLISH)


# Original: the identity file is read and staged through the root view; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


# Original: one member, the root's identity file.
def _members(ctx: StepContext) -> Iterator[Member]:
    yield Member(ctx.root, PATH)


# Original: the publication lock file, which the release creates beside the identity from 0.21.0.
def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    yield Member(member.home, LOCK)


BINDING = Binding(open_work, members=_members, writes=_writes)
