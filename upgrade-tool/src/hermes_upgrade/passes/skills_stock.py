"""Update-tail START: project only the independent manifest subtraction (H05/H06).

v2026.8.13 hermes_cli/update_cmd.py:4690-4717; v1.0.2 hermes_cli/update_cmd_maint.py:706,1079.
The loop before cleanup mutates manifest keys only for target names, which cannot be
candidates. Do not model package moves or treat an existing copy as already replaced.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib.writers.text import manifest
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.scoped_write import stage
from hermes_upgrade.passes.skills_stock_memory import Memory, State, load
from hermes_upgrade.routines import skills_clean_bundled_provenance

VARIANTS = skills_clean_bundled_provenance.VARIANTS


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[dict, Memory]]:
    yield load(ctx, member.home, member.key, machine)


def save(work: dict[str, str], state: State, stopped: bool) -> None:
    if stopped or not state.extra.changed:
        return
    image = manifest(
        state.target, work, platform=state.machine.platform, old=state.extra.mode, umask=state.machine.umask
    )
    # v1.0.2 tools/skills_sync.py:162-170 catches writer failures. Drop only this write's stage (an
    # earlier pass's staged manifest is put back, passes/scoped_write.py; SK03); only catch I/O here,
    # not engine policy errors or a later transaction commit failure.
    if stage(state.home, state.key, image.data, image.mode) is not None:
        state.hold("H06", f"{state.key}: Manifest replacement failed.")


BINDING = Binding(open_work, save=save)
