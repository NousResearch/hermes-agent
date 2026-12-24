"""The update summary consumes the retired-opt-out notice marker (multiplex-consume-notice).

``hermes update`` ends with ``consume_rewritten_notice()`` on the default root
(v2026.9.24:hermes_cli/update_cmd_maint.py:396-402; v1.0.2:hermes_cli/update_cmd_maint.py:
1312-1317): if ``<root>/.multiplex_opt_out_rewritten`` exists it is unlinked and its notice is
printed; an ``OSError`` from the unlink leaves it (v2026.9.24:hermes_cli/gateway_multiplex_mode.py:
208-218; v1.0.2:233-243). The update is the migration (PASS-BRIEF class (a)): the unlink depends
on nothing but the marker's existence. Readers that now see the absence: the next update summary
(nothing to print) at the target and at 1.0.2; no other code reads the marker. The printed lines
are the notice ``gateway-multiplex-rewritten`` (PASSES.md section 4, trigger ``save-result``): it
has no predicate, because the marker's presence alone would also report an unlink that fails.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Binding, Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.multiplex_summary_memory import Memory
from hermes_upgrade.routines.multiplex_consume_notice import VARIANTS

__all__ = ["BINDING", "VARIANTS"]

@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[HomeView, Memory]]:
    yield member.home, Memory()


def save(home: HomeView, state: PassState[Memory], stopped: bool) -> None:
    if state.extra.acknowledged and not stopped:
        state.notice("gateway-multiplex-rewritten")


BINDING = Binding(open_work, save=save, result_notice_ids=("gateway-multiplex-rewritten",))
