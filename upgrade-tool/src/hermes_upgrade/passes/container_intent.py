"""Leave the legacy-container run-state seed to the container's own boot (G01).

The seed is written by the s6 boot of a container whose main program was the pre-s6 ``gateway
run`` command line, and only when root ``gateway_state.json`` is absent:
v2026.8.3:hermes_cli/container_boot.py:214-249 (called from the supervised boot at :152; argv from
``_read_container_argv`` :252, request test :345);
v1.0.2:hermes_cli/container_boot.py:175-195, argv read from the command line of PID 1 and of every
other process at :203-215, request test at :263-270, call site :120. Neither the argv,
nor ``HERMES_GATEWAY_NO_SUPERVISE`` of that process, nor whether the boot is the supervised one is
stored in the installation (gateway.md, gateway-seed-container-intent: "The invocation/override
cannot be inferred from path; owe, no write"). Class (b) by PASS-BRIEF: the write needs a fact
that is not stored.

Long jump (DESIGN.md rule 6): the same function, with the same guard (an existing file of any
content wins) and the same output, exists at every target from 0.20.0 through 1.0.2
(``def _maybe_migrate_legacy_gateway_run_state`` at every tag of RELEASES; v0.22.0:157,
v1.0.2:175). The shape this pass leaves behind is the input unchanged: an absent root file stays
absent, which is exactly the precondition of the seed at 1.0.2. Nothing is lost.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.container_intent_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.gateway_seed_container_intent import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[None, Memory]]:
    # The request gate precedes reading gateway_state.json (v1.0.2:hermes_cli/container_boot.py:179-186).
    yield None, Memory()


BINDING = Binding(open_work)
