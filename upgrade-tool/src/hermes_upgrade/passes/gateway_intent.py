"""Leave the persisted run intent of a selected s6 slot to the container's boot (G02).

From 0.23.6 the supervised container boot, while it registers slots, records a legacy
``gateway_state`` intent as ``desired_state: running`` on the slot it is about to start:
v0.23.6:hermes_cli/container_boot.py:105-157 (selection: fold, foreground owner, standalone
slots) and :328-350 (``_persist_legacy_run_intent``); same at v1.0.2:hermes_cli/container_boot.py:
113-158,328-350. The caller is the boot of an s6-supervised container (``main()``,
v1.0.2:449); which slot it selects depends on the container's command line and the parent
environment (foreground owner, ``HERMES_GATEWAY_NO_SUPERVISE``, :263-296), none of which is stored
in the installation (gateway.md, gateway-persist-run-intent: "Never guess container argv/services;
owe"). Class (b): the write needs facts that are not stored, so nothing is written offline.

Long jump (DESIGN.md rule 6): ``_persist_legacy_run_intent`` exists unchanged in purpose at 0.23.6,
1.0.0, 1.0.1 and 1.0.2 and accepts the oldest shape this pass leaves: a mapping with a legacy
``gateway_state`` and no ``desired_state``; the boot reader prefers a non-null ``desired_state``
and otherwise folds the legacy value (v1.0.2:hermes_cli/container_boot.py:305-321). Leaving the
file unchanged loses nothing a later boot would need.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.gateway_intent_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.gateway_persist_run_intent import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[None, Memory]]:
    # Slot selection precedes reading the slot's gateway_state.json (v0.23.6:container_boot.py:105-157).
    yield None, Memory()


BINDING = Binding(open_work)
