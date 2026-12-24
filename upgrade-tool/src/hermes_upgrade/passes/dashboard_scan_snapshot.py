"""Dashboard first access: relocate ``scan_snapshot.json`` (one data file, one pass).

See ``dashboard_state_memory`` for the trigger, the mount gate and what is deliberately not done.
"""

from hermes_upgrade.passes.api import Binding
from hermes_upgrade.passes.dashboard_scan_snapshot_memory import open_work
from hermes_upgrade.passes.dashboard_state_memory import writes
from hermes_upgrade.routines.achievements_relocate_snapshot import VARIANTS as VARIANTS

__all__ = ["BINDING", "VARIANTS"]

BINDING = Binding(open_work, writes=writes)
