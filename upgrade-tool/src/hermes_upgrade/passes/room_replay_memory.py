"""The offline runner has no live policy snapshot invocation."""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Member
from hermes_upgrade.passes.machine import Machine


def members(ctx: StepContext) -> Iterator[Member]:
    # A local authority row or an existing cursor does not select a room for sync.
    return iter(())


@contextmanager
def open_work(ctx: StepContext, member: Member, write: bool, machine: Machine) -> Iterator[tuple[None, None]]:
    yield None, None
