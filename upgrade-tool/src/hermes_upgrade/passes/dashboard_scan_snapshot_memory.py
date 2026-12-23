"""Pass-local binding of the shared Achievements relocation to ``scan_snapshot.json``."""

from hermes_upgrade.passes.dashboard_state_memory import State, Work, opener
from hermes_upgrade.routines.achievements_relocate_snapshot import NAME

open_work = opener(NAME)

__all__ = ["State", "Work", "open_work"]
