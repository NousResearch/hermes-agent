"""plugin-receipts: nest PM-era flat catalog fields of installer records (0.21.6..1.0.2).

Classification and readers: routines/plugins_nest_catalog_record/since_0_21_6.py.
Output: `plugins/.install-metadata.json` only (rewritten whole, sorted, ASCII, trailing newline, mode
as `atomic_write_text` without preserve_mode leaves it: v0.21.6 hermes_cli/plugins_cmd_git.py:51-55,
lib.writers.jsonfiles.plugin_metadata). Plugin trees, `.hermes-catalog.json` sidecars, config and
other records are never touched.
Notice `other-stores-plugin-version` (O16) is deliberately non-firing: no universal pending-migration
marker for plugin-owned stores exists (LEFT-TO-HERMES-TRIAGE.md:1253; PASSES.md:1295 'H07 and O16
require affirmative pending evidence'; other-stores.md:329 Z:plugins/plugin_storage.py:27-47 supplies
no version ladder).
"""

from collections.abc import Iterator
from contextlib import contextmanager

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plugin_receipts_memory import Memory
from hermes_upgrade.routines import plugins_nest_catalog_record

VARIANTS = plugins_nest_catalog_record.VARIANTS


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[HomeView, Memory]]:
    yield member.home, Memory()


BINDING = Binding(open_work)


# Original: no stored marker proves a pending plugin-store migration (module docstring).
def _no_affirmative_pending_evidence(home: HomeView) -> bool:
    return False


NOTICES = {"other-stores-plugin-version": NoticePredicate(applies=_no_affirmative_pending_evidence)}
