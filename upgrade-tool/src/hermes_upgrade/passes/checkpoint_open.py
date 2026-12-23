"""Checkpoint store open: archive legacy children, then (0.23.0+) refresh the store's excludes.

See ``checkpoint_open_memory`` for the trigger, the classification and what is not done.
"""

from hermes_upgrade.passes.api import Binding
from hermes_upgrade.passes.checkpoint_open_memory import invocation, members, open_work
from hermes_upgrade.routines.checkpoints_archive_legacy import VARIANTS as ARCHIVE
from hermes_upgrade.routines.checkpoints_refresh_excludes import VARIANTS as EXCLUDES

__all__ = ["BINDING", "VARIANTS"]

VARIANTS = ARCHIVE + EXCLUDES
BINDING = Binding(open_work, members=members, invocation=invocation)
