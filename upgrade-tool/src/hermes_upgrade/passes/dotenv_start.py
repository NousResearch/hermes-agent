"""Repair the encoding and line shape of each home's `.env` (credentials.md dotenv-repair-encoding).

Trigger (a): `load_hermes_dotenv` pre-sanitizes the home's `.env` at every start before python-dotenv
reads it (v2026.8.3 hermes_cli/env_loader.py:355; v1.0.2 hermes_cli/env_loader.py:800). Each
admitted home. The project `.env` beside the release's code is not installation data.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.dotenv_start_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.dotenv_repair_encoding import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# Original: the file is read through the member's view; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


BINDING = Binding(open_work)
