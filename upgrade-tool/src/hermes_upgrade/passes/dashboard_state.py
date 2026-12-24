"""Dashboard first access: relocate ``state.json`` (one data file, one pass).

See ``dashboard_state_memory`` for the trigger, the mount gate and what is deliberately not done.
"""

from hermes_upgrade.passes.api import Binding
from hermes_upgrade.passes.dashboard_state_memory import opener, writes
from hermes_upgrade.routines.achievements_relocate_state import NAME
from hermes_upgrade.routines.achievements_relocate_state import VARIANTS as VARIANTS

__all__ = ["BINDING", "VARIANTS"]

BINDING = Binding(opener(NAME), writes=writes)
