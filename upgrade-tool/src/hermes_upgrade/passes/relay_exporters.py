"""Leave the Relay exporter conversion to a run that has the deployed Relay validator (H08).

``hermes update`` runs ``migrate_profile_relay_env(home)`` for the default home and every named
profile (v2026.9.21:hermes_cli/relay_plugin_migrate.py:160-217,242-244, called from
hermes_cli/update_cmd_maint.py:941-942; v1.0.2:hermes_cli/relay_plugin_migrate.py:147-200,234,
update_cmd_maint.py:1203-1204). Both writes (the TOML file and the commented ``.env``) happen only
after the payload is built from the ``nemo_relay.observability`` dataclasses and validated by the
installed Relay SDK (``plugin.initialize`` at 0.21.4-0.21.5, ``plugin.validate_exact`` from 0.21.6,
OTEL explicitly off from 0.21.7: v2026.9.21:51-80,127-146; v0.21.6:125-141; v0.21.7:49-81,128-143;
v1.0.2:123-133); any import or validation failure leaves ``.env`` untouched
(v1.0.2:177-183). The SDK is a dependency of the release's own Python environment, not data of the
home, and the tool imports no plugin (home-layout.md, relay-convert-exporters: "A missing
independent contract for exact target serializer/validator means owe both writes together";
LEFT-TO-HERMES H08). So nothing is written; ``NOTICES`` reports every home whose conversion is due
and deferred (H08, ``home-layout-relay-convert``) and the blank-selector trap (H09).

Long jump (DESIGN.md rule 6): ``migrate_profile_relay_env`` exists at every target from 0.21.4
through 1.0.2 with the same eligibility parse (v1.0.2:152-176) and is still reached by every
``hermes update`` and by ``hermes migrate relay`` (v1.0.2:hermes_cli/subcommands/migrate.py:31).
The shape this pass leaves (active legacy lines, no selector, no TOML) is exactly its input.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.relay_exporters_memory import Memory, blank_selector, deferred_conversion
from hermes_upgrade.routines.relay_convert_exporters import VARIANTS

__all__ = ["BINDING", "NOTICES", "VARIANTS"]


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[None, Memory]]:
    # Validation precedes both writes (v1.0.2:hermes_cli/relay_plugin_migrate.py:177-197).
    yield None, Memory()


BINDING = Binding(open_work)
# H08 and H09 are owed together for an eligible home (home-layout.md, relay-convert-exporters: "owe
# both writes together"): the deferred conversion itself, and the blank-selector trap it would hit.
NOTICES = {
    "home-layout-relay-convert": NoticePredicate(applies=deferred_conversion),
    "home-layout-relay-selector": NoticePredicate(applies=blank_selector),
}
