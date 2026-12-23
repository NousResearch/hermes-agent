"""Seed a missing SOUL.md or replace a known stock persona (home-layout.md soul-replace-stock).

Trigger (a): the end of `ensure_hermes_home` on every config load (v2026.8.3
hermes_cli/config.py:909; v1.0.2 hermes_cli/config_home.py:72). Each admitted home.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.stock_persona_memory import Memory
from hermes_upgrade.routines.soul_replace_stock import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# Original: the decision reads the overlay through the member's view; nothing is opened.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[None, Memory]]:
    yield None, Memory()


BINDING = Binding(open_work)
