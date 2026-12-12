"""Leave legacy routine pauses to the mounted Desktop pane's owner-scoped RPC."""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.jobs_pause_legacy_bot_routines import VARIANTS as VARIANTS


@contextmanager
def open_work(
    ctx: StepContext,
    member: Member,
    write: bool,
    machine: Machine,
) -> Iterator[tuple[None, None]]:
    # The request gate precedes even reading the owner's jobs, not just saving a pause.
    yield None, None


BINDING = Binding(open_work)
