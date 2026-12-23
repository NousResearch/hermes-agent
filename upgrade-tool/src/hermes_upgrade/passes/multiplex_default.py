"""Leave the persisted multiplex default and its notice marker to the gateway boot (G03).

A gateway boot resolves an unset or retired ``false`` ``multiplex_profiles`` and, only when the
implicit preflight finds no blocker, writes ``gateway.multiplex_profiles: true`` into the root
config.yaml (and, for a retired false, the ``.multiplex_opt_out_rewritten`` marker):
v2026.9.24:hermes_cli/gateway_multiplex_mode.py:124-163 (blocker), :171-197 (persist),
:228-258 (resolve), :271-288 (boot log); v0.23.4 counts run-elsewhere profiles (:165-186);
v1.0.2:hermes_cli/gateway_multiplex_mode.py:147-243,253-283,315-328. The preflight is the
decision: ``_host_supports_migration`` asks whether this process runs under s6 and inspects the
container's scan directory (v2026.9.24:hermes_cli/gateway_migrate.py:1146-1164; v1.0.2:1275),
``build_migration_plan`` probes each profile's live gateway pid and its installed service units
(systemd, launchd, Scheduled Tasks) and the port/credential guards (v2026.9.24:
hermes_cli/gateway_migrate.py:588-640; v1.0.2:299,696-704). Those are host runtime facts outside
the installation; a failed preflight is itself a blocker (``resolve_multiplex_mode``, :246-252),
so unknown never authorizes the write (gateway.md, multiplex-persist-default: "Owe missing
host/env inputs"; "Never turn unknown service/override status into authorization"). Class (b):
no offline write. The golden driver did not exercise the decision either (DRIVER.md:690).

Long jump (DESIGN.md rule 6): ``persist_resolved_default`` and ``resolve_multiplex_mode`` exist at
every target from 0.21.5 through 1.0.2 and keep resolving a retired ``false`` like an unset key
(v1.0.2:hermes_cli/gateway_multiplex_mode.py:253-283), so the stored shape this pass leaves (the
key unchanged) is still converted by the first real boot whose preflight is clear.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.multiplex_default_memory import Memory
from hermes_upgrade.routines.multiplex_persist_default import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[None, Memory]]:
    # The preflight verdict precedes reading config.yaml (v1.0.2:gateway_multiplex_mode.py:195-201).
    yield None, Memory()


BINDING = Binding(open_work)
